"""The loop. Backtests, paper trading and live trading all run this same code."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from .broker import Account, Broker, Order, OrderRejected
from .data import Market, StaleData
from .model import Context, Model, Targets
from .store import Store

log = logging.getLogger("quant_harness")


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
    raw = pd.Series(targets, dtype=float)
    if unknown := sorted(set(raw.index) - set(prices.index)):
        raise ValueError(f"targets for symbols this deployment does not trade: {unknown}")
    if bad := [s for s, w in raw.items() if not math.isfinite(w)]:
        raise ValueError(f"targets are not finite for {bad}")
    if unpriced := [s for s, w in raw.items() if w and not math.isfinite(prices[s])]:
        raise ValueError(f"no price for {unpriced}")
    return raw.reindex(prices.index).fillna(0.0)


def plan_orders(
    weights: pd.Series, prices: pd.Series, account: Account, broker: Broker, limits: Limits
) -> list[tuple[str, float]]:
    """The trades that take the account to its target weights, sells first."""
    trades = []
    for symbol, weight in weights.items():
        held, price = account.positions.get(symbol, 0.0), prices[symbol]
        want = weight * account.equity / price if weight else 0.0
        if not broker.fractional:
            want = float(math.trunc(want))
        if not broker.can_flip and held * want < 0:
            want = 0.0  # close now; the next decision opens the other side
        change = want - held
        if change and (want == 0 or abs(change * price) >= limits.min_order):
            trades.append((symbol, change))
    return sorted(trades, key=lambda t: t[1] > 0)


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
    ):
        self.key, self.model, self.market = key, model, market
        self.broker, self.store, self.limits = broker, store, limits or Limits()
        self.grace = pd.Timedelta(grace)
        self.strict = strict  # raise model errors instead of recording them: for backtests
        self.fitted = None

    # production -------------------------------------------------------------------------
    def resume(self, now: pd.Timestamp) -> None:
        """Pick up where the last process stopped, or begin."""
        self.store.mark_interrupted(self.key)
        if saved := self.store.get(self.key, "broker"):
            self.broker.restore(saved)
        if self.store.get(self.key, "cursor") is None:
            self.store.set(self.key, "cursor", now.isoformat())
        if fit := self.store.last_fit(self.key):
            self.fitted = fit[1]
        # Fail now, not at the first decision, if the schedule does not suit the bars.
        when, cal = self.model.when, self.market.cal
        if first := when.next(cal, now):
            for at in [first, *when.between(cal, first, first + pd.Timedelta("1D"))[:500]]:
                self._require_whole_bars(at)

    def run_due(self, clock: Callable[[], pd.Timestamp]) -> bool:
        """Do everything that has come due. False if something still waits for its data.

        Safe to call as often as you like.
        """
        now = clock()
        cursor = pd.Timestamp(self.store.get(self.key, "cursor"))
        self._refresh(now, cursor)
        if self.model.refit and self.store.last_fit_time(self.key) is None:
            self.step("fit", now)
        due = self.events(cursor, now)
        last_fit = max((at for kind, at in due if kind == "fit"), default=None)
        for kind, at in due:
            self.sync(at)  # the account must be as of the event, not as of now
            late = clock() - at > self.grace
            if kind == "fit" and at != last_fit:
                self.store.record(self.key, kind, at, "skipped", "a newer fit was also due")
            elif kind == "decide" and late:
                self.store.record(self.key, kind, at, "missed", f"more than {self.grace} late")
            else:
                try:
                    self.market.require_fresh(at)
                except StaleData as problem:
                    if not late:
                        return False  # still due: the next call tries again
                    self.store.record(self.key, kind, at, "failed", str(problem))
                else:
                    self.step(kind, at)
            self.store.set(self.key, "cursor", at.isoformat())
        self.sync(now)
        return True

    def _refresh(self, now: pd.Timestamp, cursor: pd.Timestamp) -> None:
        bars = self.market.bars
        if bars is None or bars.end[-1] < self.market.expected(now):
            self.market.load(min(cursor, now), now)

    # both -------------------------------------------------------------------------------
    def events(self, after: pd.Timestamp, until: pd.Timestamp) -> list[tuple[str, pd.Timestamp]]:
        """Scheduled events in (after, until], oldest first; a fit goes before a decision."""
        cal = self.market.cal
        found = [("decide", at) for at in self.model.when.between(cal, after, until)]
        if self.model.refit:
            found += [("fit", at) for at in self.model.refit.between(cal, after, until)]
        return sorted(found, key=lambda e: (e[1], e[0] == "decide"))

    def sync(self, now: pd.Timestamp) -> None:
        """Let the broker catch up, and halt if losses passed the limit."""
        peak = self.limits.max_drawdown and self.store.get(self.key, "peak")
        if self.limits.max_drawdown and not peak:
            peak = self.broker.account().equity
        activity = self.broker.sync(self.market.bars, now)
        self.store.add_fills(self.key, activity.fills)
        self.store.add_equity(self.key, activity.equity)
        if not self.strict:
            self.store.set(self.key, "positions", activity.positions)
        if self.limits.max_drawdown:
            for _, equity in activity.equity:
                peak = max(peak, equity)
                if equity < peak * (1 - self.limits.max_drawdown) and not self.halted:
                    self.halt(f"drawdown passed {self.limits.max_drawdown:.0%}")
            self.store.set(self.key, "peak", peak)
        if self.halted:
            self.broker.cancel()
        self._save_broker()

    def step(self, kind: str, at: pd.Timestamp) -> None:
        """Run one event exactly once."""
        if self.store.status(self.key, kind, at):
            return
        self.store.record(self.key, kind, at, "started")
        try:
            status, detail = self._fit(at) if kind == "fit" else self._decide(at)
        except Exception as problem:
            if self.strict:
                raise
            log.exception("%s: %s at %s failed", self.key, kind, at)
            status = "rejected" if isinstance(problem, LimitBreached) else "failed"
            detail = f"{type(problem).__name__}: {problem}"
        self.store.record(self.key, kind, at, status, detail)

    def _context(self, at: pd.Timestamp, **extra) -> Context:
        view = self.market.view(at)
        symbols, tables = list(self.market.symbols), self.market.tables
        closes_at = self.market.cal.closes_at(at)
        return Context(at, symbols, closes_at=closes_at, _bars=view, _tables=tables, **extra)

    def _fit(self, at: pd.Timestamp) -> tuple[str, str]:
        fitted = self.model.fit(self._context(at))
        self.store.save_fit(self.key, at, fitted)
        self.fitted = fitted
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
        state = self.store.get(self.key, "model", {})
        ctx = self._context(at, fitted=self.fitted, account=self.broker.account(), state=state)
        targets = self.model.decide(ctx)
        if targets is None:
            self.store.set(self.key, "model", state)
            return "held", ""
        prices = ctx.history("close").ffill().iloc[-1]
        weights = clean_targets(targets, prices)
        self.limits.check(weights)
        if self.halted:  # it may have been halted while the model was thinking
            return "halted", self.halted

        self.broker.cancel()  # new targets replace whatever was still open
        account = self.broker.account()
        if foreign := sorted(set(account.positions) - set(prices.index)):
            raise LimitBreached(f"the account holds symbols this deployment does not: {foreign}")
        prefix = f"{self.key.replace('@', '-')}-{at:%Y%m%dT%H%M%S}"
        trades = plan_orders(weights, prices, account, self.broker, self.limits)
        refused = 0
        for symbol, qty in trades:
            order = Order(f"{prefix}-{symbol}", at, symbol, qty, float(prices[symbol]))
            try:
                self.broker.submit(order)
                self.store.add_order(self.key, order, "submitted")
            except OrderRejected as problem:
                refused += 1
                self.store.add_order(self.key, order, "rejected", str(problem))
        self.store.set(self.key, "model", state)
        self.store.set(self.key, "targets", {s: w for s, w in weights.items() if w})
        self._save_broker()
        detail = f"{len(trades)} orders" + (f", {refused} rejected" if refused else "")
        return "done", detail

    def _save_broker(self) -> None:
        if not self.strict:
            self.store.set(self.key, "broker", self.broker.save())

    # halting ----------------------------------------------------------------------------
    @property
    def halted(self) -> str | None:
        return self.store.get(self.key, "halted")

    def halt(self, reason: str) -> None:
        self.store.set(self.key, "halted", reason)
        log.warning("%s halted: %s", self.key, reason)
