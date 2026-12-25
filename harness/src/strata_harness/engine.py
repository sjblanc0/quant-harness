"""The loop. Backtests, paper trading and live trading all run this same code."""

from __future__ import annotations

import copy
import logging
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .broker import Account, Activity, Broker
from .data import Market, StaleData
from .execution import Execution, Executor, Trade
from .model import Context, Model, NoNewModel, Targets
from .notify import Notice, silent
from .schedule import Schedule
from .store import Store

log = logging.getLogger("strata_harness")


class MidBar(ValueError):
    """The schedule asks for decisions while a bar is still forming."""


class LimitBreached(Exception):
    """The model asked for a portfolio outside its limits. Nothing is traded."""


@dataclass(frozen=True)
class Limits:
    """Hard bounds checked before every trade. A breach rejects the whole decision."""

    max_gross: float = 1.0  # sum of absolute weights
    max_weight: float | None = None  # any one symbol
    max_drawdown: float | None = None  # halt the deployment beyond this loss from its peak
    min_order: float = 1.0  # skip orders worth less than this

    def check(self, weights: pd.Series) -> None:
        gross = float(weights.abs().sum())
        if gross > self.max_gross + 1e-6:
            raise LimitBreached(f"gross exposure {gross:.2f} is over max_gross {self.max_gross}")
        if self.max_weight and (over := weights[weights.abs() > self.max_weight + 1e-6]).size:
            raise LimitBreached(f"over max_weight {self.max_weight}: {over.round(3).to_dict()}")


def clean_targets(targets: Targets, prices: pd.Series) -> pd.Series:
    """A finite weight for every symbol, or an error saying what is wrong."""
    named = list(targets.items())
    index = pd.Index([symbol for symbol, _ in named], dtype=object)
    raw = pd.Series([weight for _, weight in named], index=index, dtype=float)
    if unknown := sorted(set(raw.index) - set(prices.index)):
        raise ValueError(f"targets for symbols this deployment does not trade: {unknown}")
    if bad := list(raw.index[~np.isfinite(raw.to_numpy())]):
        raise ValueError(f"targets are not finite for {bad}")
    if unpriced := list(raw.index[(raw != 0) & ~np.isfinite(prices.reindex(raw.index))]):
        raise ValueError(f"no price for {unpriced}")
    return raw.reindex(prices.index).fillna(0.0)


def plan_orders(
    weights: pd.Series, prices: pd.Series, account: Account, broker: Broker, limits: Limits
) -> list[Trade]:
    """The trades that take the account to its target weights, sells first."""
    trades, whole = [], not broker.fractional
    whole_shorts = whole or not getattr(broker, "fractional_shorts", True)
    priced = zip(
        weights.index, weights.tolist(), prices.reindex(weights.index).tolist(), strict=True
    )
    for symbol, weight, price in priced:
        held = account.positions.get(symbol, 0.0)
        want = weight * account.equity / price if weight else 0.0
        if whole or (whole_shorts and want < 0):
            want = float(math.trunc(want))
        first, then = want - held, 0.0
        if not first or (want and abs(first * price) < limits.min_order):
            continue
        if not broker.can_flip and held * want < 0:
            first, then = -held, want  # close one side, and only then open the other
        shares = (whole_shorts if held < 0 or not held and want < 0 else whole, whole_shorts)
        trades.append(Trade(symbol, first, then, shares))
    return sorted(trades, key=lambda t: t.first > 0)


def _count(orders: int, refused: int) -> str:
    return f"{orders} orders" + (f", {refused} rejected" if refused else "")


class _Training:
    """One fit running in its own thread."""

    def __init__(self, model: Model, ctx: Context):
        self.ctx, self.fitted, self.problem = ctx, None, None
        self.thread = threading.Thread(target=self._run, args=(model,), daemon=True)
        self.thread.start()

    def _run(self, model: Model) -> None:
        try:
            self.fitted = model.fit(self.ctx)
            model.load(self.fitted)  # one that does not load must not replace one that does
        except Exception as problem:
            self.problem = problem


class Engine:
    """Runs one deployment's events against its market, broker and store."""

    def __init__(
        self,
        key: str,
        model: Model,
        market: Market,
        broker: Broker,
        store: Store,
        limits: Limits | None = None,
        grace: str = "10m",
        strict: bool = False,
        keep: int = 5,
        record: int = 0,
        execution: Execution | None = None,
        tell: Callable[[Notice], None] = silent,
    ):
        self.key, self.model, self.market = key, model, market
        self.broker, self.store, self.limits = broker, store, limits or Limits()
        self.grace = pd.Timedelta(grace)
        self.strict = strict  # raise model errors instead of recording them: for backtests
        self.keep = keep  # how many fitted models to hold on to
        self.record = record  # how many decisions to keep for a replay
        self._recording: Any = None
        self.fitted, self.version = None, None
        self._training: _Training | None = None
        self.tell = tell
        self.executor = Executor(self, execution or Execution())
        self.executor.style.check(broker, market.source.freq)

    @property
    def when(self) -> Schedule:
        """When decisions are due, according to the model in charge."""
        return self.model.schedule(self.fitted)

    # production -------------------------------------------------------------------------
    def resume(self, now: pd.Timestamp) -> None:
        """Pick up where the last process stopped, or begin."""
        last = next((e for e in self.store.rows("events", self.key) if e["kind"] == "fit"), None)
        if last and last["status"] == "started":  # cut off, and safe to do again
            self.store.set(self.key, "refit", True)
        for kind in self.store.mark_interrupted(self.key):
            self.notify("failed", f"{kind} interrupted", "the process stopped in the middle of it")
        if saved := self.store.get(self.key, "broker"):
            self.broker.restore(saved)
        self.executor.restore()
        if self.store.get(self.key, "cursor") is None:
            self.store.set(self.key, "cursor", now.isoformat())
        self._load_active()
        # Fail now, not at the first decision, if the schedule does not suit the bars.
        when, cal = self.when, self.market.cal
        if first := when.next(cal, now):
            for at in [first, *when.between(cal, first, first + pd.Timedelta("1D"))[:500]]:
                self._require_whole_bars(at)

    def run_due(self, clock: Callable[[], pd.Timestamp]) -> bool:
        """Do everything that has come due. False if something still waits for its data.

        Safe to call as often as you like.
        """
        now = clock()
        cursor = pd.Timestamp(self.store.get(self.key, "cursor"))
        working, simulated = self.executor, self.executor.simulated
        looked = False
        if not simulated:  # none of this may depend on whether new data can be had
            self.obey(now)
            idle = not self.events(cursor, now)  # else new targets replace what is open
            if idle and (working.flattening or not self.halted):
                working.pump(now)
                looked = True
        self._refresh(now, cursor)
        if simulated:
            self.obey(now)
        self._finish_training()
        if self.model.refit and not self._training:
            wanted = self.store.get(self.key, "refit")  # by hand, or after a crash
            if wanted or (self.version is None and self._may_retry(now)):
                self.store.set(self.key, "refit", None)
                self._train(now)
        due = self.events(cursor, now)
        if due:
            self.market.load_tables()  # they may have changed since the last bar
        last_fit = max((at for kind, at in due if kind == "fit"), default=None)
        while due or (simulated and working.next and working.next <= now):
            at = working.next if simulated else None
            if at and at <= now and (not due or at <= due[0][1]):
                self.sync(at)
                try:
                    self.market.require_fresh(at)  # did the orders fill until then?
                except StaleData:
                    if clock() - at <= self.grace:
                        return False
                working.pump(at)
                continue
            kind, at = due.pop(0)
            self.sync(at)  # the account must be as of the event, not as of now
            late = clock() - at > self.grace
            if kind == "fit" and at != last_fit:
                self._record(kind, at, "skipped", "a newer fit was also due")
            elif kind == "decide" and late:
                self._record(kind, at, "missed", f"more than {self.grace} late")
            else:
                try:
                    self.market.require_fresh(at)
                    if kind == "decide":
                        self._finish_training()
                        self._load_active()
                        self.model.ready(self._context(at, fitted=self.fitted))
                except StaleData as problem:
                    if not late:
                        if not simulated:
                            working.pump(clock())
                        return False  # still due: the next call tries again
                    self._record(kind, at, "failed", str(problem))
                else:
                    if kind == "fit":
                        self._train(at)
                    else:
                        self.step(kind, at)
            self.store.set(self.key, "cursor", at.isoformat())
        self.sync(now)
        if not looked:
            working.pump(now, act=not simulated)
        return True

    def obey(self, now: pd.Timestamp) -> None:
        """Do what was asked for by hand: cancel the open orders, or close all positions."""
        command = self.store.get(self.key, "command")
        if not command:
            return
        self._record(command, now, "started")
        self.broker_sync(now)
        waiting = self.executor.stop()
        detail = "open orders cancelled"
        if command == "flatten":
            bars = self.market.bars
            prices = {} if bars is None else bars.close.ffill().iloc[-1].dropna().to_dict()
            held = self.broker.account().positions
            trades = [Trade(s, -q) for s, q in held.items() if q and s not in waiting]
            sent, refused = self.executor.begin(
                f"{self._prefix(now)}-flatten", command, now, trades, prices
            )
            detail = _count(sent, refused)
        if waiting:
            detail += f"; still being cancelled: {', '.join(waiting)}, so try again"
        self.store.set(self.key, "command", None)
        self._record(command, now, "done", detail)
        self._save_broker()

    # Training runs beside trading. A decision waits up to ``grace`` for a new model, as it would
    # in a backtest, and after that goes ahead with the current one.
    def _train(self, at: pd.Timestamp) -> None:
        if self.store.status(self.key, "fit", at):
            return
        if self._training:
            self._record("fit", at, "skipped", "the previous fit is still running")
            return
        self._record("fit", at, "started")
        self._training = _Training(copy.copy(self.model), self._context(at, fitted=self.fitted))
        self._finish_training(wait=self.grace.total_seconds())

    def _finish_training(self, wait: float | None = 0.0) -> None:
        """Swap in the new model if it is ready. A failed fit leaves the current one in place."""
        job = self._training
        if job is None:
            return
        job.thread.join(wait)
        if job.thread.is_alive():
            return
        self._training, at = None, job.ctx.now
        try:
            if job.problem:
                raise job.problem
            new = self.store.save_fit(self.key, at, job.fitted, self.keep)
        except NoNewModel as why:
            self._record("fit", at, "done", str(why) or "no new model")
        except Exception as problem:
            log.error("%s: fit at %s failed", self.key, at, exc_info=problem)
            detail = f"{type(problem).__name__}: {problem}"
            self._record("fit", at, "failed", detail)
        else:
            self._record("fit", at, "done", "" if new else "no new model")
            self._load_active()

    def wait(self) -> None:
        """Let a fit that is still running finish."""
        self._finish_training(wait=None)

    def _may_retry(self, now: pd.Timestamp) -> bool:
        """Without any model yet, a failing first fit is tried again hourly."""
        last = next((e for e in self.store.rows("events", self.key) if e["kind"] == "fit"), None)
        return last is None or now - pd.Timestamp(last["at"]) > pd.Timedelta("1h")

    def _load_active(self) -> None:
        """Use the model the store says is in charge: a rollback may have changed it."""
        version = self.store.get(self.key, "active")
        if not version or version == self.version:
            return
        try:
            self.fitted = self.model.load(self.store.load_fit(self.key, version))
            self.version = version
        except Exception as problem:
            if self.version is None and not self.model.refit:
                raise
            # Stay with the current model. Without one, get another.
            log.error("%s: cannot use model %s", self.key, version, exc_info=problem)
            detail = f"{version}: {type(problem).__name__}: {problem}"
            self._record("load", pd.Timestamp.now("UTC"), "failed", detail)
            self.store.set(self.key, "active", self.version)
            if self.version is None:
                self.store.set(self.key, "refit", True)

    def _refresh(self, now: pd.Timestamp, cursor: pd.Timestamp) -> None:
        bars = self.market.bars
        if bars is None or bars.end[-1] < self.market.expected(now):
            self.market.load(min(cursor, now), now)

    # both -------------------------------------------------------------------------------
    def events(self, after: pd.Timestamp, until: pd.Timestamp) -> list[tuple[str, pd.Timestamp]]:
        """Scheduled events in (after, until], oldest first; a fit goes before a decision."""
        cal = self.market.cal
        found = [("decide", at) for at in self.when.between(cal, after, until)]
        if self.model.refit:
            found += [("fit", at) for at in self.model.refit.between(cal, after, until)]
        return sorted(found, key=lambda e: (e[1], e[0] == "decide"))

    def sync(self, now: pd.Timestamp) -> None:
        """Let the broker catch up, and halt if losses passed the limit."""
        peak = self.limits.max_drawdown and self.store.get(self.key, "peak")
        if self.limits.max_drawdown and not peak:
            peak = self.broker.account().equity
        activity = self.broker_sync(now)
        if self.limits.max_drawdown:
            for _, equity in activity.equity:
                peak = max(peak, equity)
                if equity < peak * (1 - self.limits.max_drawdown) and not self.halted:
                    self.halt(f"drawdown passed {self.limits.max_drawdown:.0%}")
            self.store.set(self.key, "peak", peak)
        if self.halted and not self.executor.flattening:
            self.executor.stop()
        self._save_broker()

    def broker_sync(self, now: pd.Timestamp) -> Activity:
        activity = self.broker.sync(self.market.bars, now)
        self.store.add_fills(self.key, activity.fills)
        self.store.add_equity(self.key, activity.equity)
        if not self.strict:
            self.store.set(self.key, "positions", activity.positions)
        return activity

    def step(self, kind: str, at: pd.Timestamp) -> None:
        """Run one event exactly once."""
        if self.store.status(self.key, kind, at):
            return
        self._record(kind, at, "started")
        try:
            status, detail = self._fit(at) if kind == "fit" else self._decide(at)
        except Exception as problem:
            if self.strict:
                raise
            log.exception("%s: %s at %s failed", self.key, kind, at)
            status = "rejected" if isinstance(problem, LimitBreached) else "failed"
            detail = f"{type(problem).__name__}: {problem}"
        self._record(kind, at, status, detail)
        self._keep_recording(at)

    def _keep_recording(self, at: pd.Timestamp) -> None:
        """Save what the decision saw. This comes last, so that it never delays an order."""
        saw, self._recording = self._recording, None
        if saw is None or self.strict or not self.record:
            return
        try:
            self.store.add_recording(self.key, at, saw.model, saw.weights, saw.pack(), self.record)
        except Exception:  # the decision stands without it
            log.exception("%s: cannot record what the decision at %s saw", self.key, at)

    def _context(self, at: pd.Timestamp, **extra) -> Context:
        view = self.market.view(at)
        symbols, tables = list(self.market.symbols), self.market.tables
        closes_at = self.market.cal.closes_at(at)
        return Context(at, symbols, closes_at=closes_at, _bars=view, _tables=tables, **extra)

    def _fit(self, at: pd.Timestamp) -> tuple[str, str]:
        try:
            self.fitted = self.model.load(self.model.fit(self._context(at, fitted=self.fitted)))
        except NoNewModel as why:
            return "done", str(why) or "no new model"
        return "done", ""

    def _require_whole_bars(self, at: pd.Timestamp) -> None:
        """A decision inside a bar could not know if earlier orders filled at that bar's open."""
        if self.market.forming(at):
            local, freq = at.tz_convert(self.market.cal.tz), self.market.source.freq
            raise MidBar(
                f"a decision at {local:%H:%M:%S} falls inside a {freq} bar: "
                "use shorter bars, or decide when a bar ends"
            )

    def _decide(self, at: pd.Timestamp) -> tuple[str, str]:
        self._require_whole_bars(at)
        if self.halted:
            return "halted", self.halted
        if self.model.refit and self.fitted is None:
            return "missed", "there is no fitted model yet"
        state = self.store.get(self.key, "model", {})
        ctx = self._context(at, fitted=self.fitted, account=self.broker.account(), state=state)
        try:
            targets = self.model.decide(ctx)
        finally:
            self._recording = ctx.recording
        if targets is None:
            self.store.set(self.key, "model", state)
            return "held", ctx.note
        prices = ctx.history("close").ffill().iloc[-1]
        weights = clean_targets(targets, prices)
        self.limits.check(weights)
        if self.halted:  # it may have been halted while the model was thinking
            return "halted", self.halted

        waiting = self.executor.stop()  # new targets replace whatever was still open
        account = self.broker.account()
        if foreign := sorted(set(account.positions) - set(prices.index)):
            raise LimitBreached(f"the account holds symbols this deployment does not: {foreign}")
        trades = plan_orders(weights, prices, account, self.broker, self.limits)
        trades = [t for t in trades if t.symbol not in waiting]
        self.store.set(self.key, "model", state)
        self.store.set(self.key, "targets", {s: w for s, w in weights.items() if w})
        prefix = self._prefix(at)
        _, refused = self.executor.begin(prefix, "decide", at, trades, prices.to_dict())
        self._save_broker()
        if self._training:
            log.info("%s: still training, so %s used the current model", self.key, at)
        detail = _count(len(trades), refused)
        if waiting:
            detail += f"; left out, still being cancelled: {', '.join(waiting)}"
        return "done", detail + (f"; {ctx.note}" if ctx.note else "")

    def _prefix(self, at: pd.Timestamp) -> str:
        return f"{self.key.replace('@', '-')}-{at:%Y%m%dT%H%M%S}"

    def _save_broker(self) -> None:
        if not self.strict:
            self.store.set(self.key, "broker", self.broker.save())

    def _record(self, kind: str, at: pd.Timestamp, status: str, detail: str = "") -> None:
        self.store.record(self.key, kind, at, status, detail)
        if status in ("failed", "rejected", "missed"):
            self.notify("failed", f"{kind} {status}", detail)

    def notify(self, kind: str, what: str, text: str = "") -> None:
        """Pass on that something happened. This never fails and never waits."""
        name, _, mode = self.key.partition("@")
        self.tell(Notice(kind, f"{name} ({mode}): {what}", text, name, mode))

    # halting ----------------------------------------------------------------------------
    @property
    def halted(self) -> str | None:
        return self.store.get(self.key, "halted")

    def halt(self, reason: str) -> None:
        self.store.set(self.key, "halted", reason)
        log.warning("%s halted: %s", self.key, reason)
        self.notify("halted", "halted", reason)
