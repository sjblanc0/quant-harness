"""Replaying history through the engine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .broker import Costs, SimBroker
from .data import Market
from .engine import Engine, Limits
from .execution import Execution
from .model import Model
from .report import daily_returns, metrics
from .store import Ledger

KEY = "backtest"


@dataclass(frozen=True)
class Result:
    equity: pd.Series  # after every bar
    returns: pd.Series  # per session, net of costs
    metrics: dict
    fills: int
    halted: str | None = None
    stressed: dict[float, pd.Series] = field(default_factory=dict)  # returns at k times the costs
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)  # time, symbol, qty, price, cost
    weights: pd.DataFrame = field(default_factory=pd.DataFrame)  # targets: time, symbol, weight
    events: pd.DataFrame = field(default_factory=pd.DataFrame)  # time, kind, status, detail
    calendar: str = "XNYS"
    per_year: int = 252  # sessions

    @property
    def turnover(self) -> float | None:
        """Dollars traded in a year, both ways, for each dollar of equity."""
        if self.trades.empty or not len(self.returns):
            return 0.0 if len(self.returns) else None
        traded = float((self.trades["qty"] * self.trades["price"]).abs().sum())
        return traded / float(self.equity.mean()) / (len(self.returns) / self.per_year)


def backtest(
    model: Model,
    market: Market,
    start: str,
    end: str,
    cash: float = 100_000.0,
    costs: Costs | None = None,
    limits: Limits | None = None,
    fractional: bool = True,
    stress: tuple[float, ...] = (2.0,),
    progress: Callable[[float], None] | None = None,
    warm_up: str | None = None,
    execution: Execution | None = None,
) -> Result:
    """Run the model's own schedule over history, refits included.

    Each entry of ``stress`` repeats the trading at that multiple of the costs. Fits are
    reused, which is sound because a fit never sees the portfolio.

    ``warm_up`` is a time before ``start``, such as "250D", in which the first model already
    decides, so that it has something to remember. Nothing of it counts.
    """
    cal = market.cal
    sessions = cal.between(*(pd.Timestamp(t, tz=cal.tz) for t in (start, end)))
    if sessions.empty:
        raise ValueError(f"no {cal.name} sessions between {start} and {end}")
    begin = sessions.index[0].tz_localize(cal.tz).tz_convert("UTC")
    finish = sessions["close"].iloc[-1]
    earlier = begin - pd.Timedelta(warm_up) if warm_up else begin
    market.load(earlier, finish)
    model.prepare(earlier, finish)
    costs, fits = costs or Costs(), {}
    scales = (1.0, *stress)

    def run(scale: float, done: int) -> tuple[Ledger, Engine]:
        store = Ledger()
        broker = SimBroker(market.symbols, cash, begin, costs.scaled(scale), fractional, cal)
        engine = _Replay(
            KEY, model, market, broker, store, limits, strict=True, execution=execution
        )
        engine.fits = fits
        store.add_equity(KEY, [(begin, cash)])
        if model.refit:
            engine.step("fit", begin)
        if warm_up:
            state = _remember(
                model, market, engine.fitted, earlier, begin, cash, costs, limits, execution
            )
            store.set(KEY, "model", state)

        def tell(share: float) -> None:
            if progress:
                progress((done + share) / len(scales))

        engine.replay(sessions["close"], begin, tell)
        return store, engine

    store, engine = run(1.0, 0)
    equity = store.equity(KEY)
    returns = daily_returns(equity, cal)
    stressed = {k: daily_returns(run(k, i)[0].equity(KEY), cal) for i, k in enumerate(stress, 1)}
    return Result(
        equity, returns, metrics(returns, cal.per_year), len(store.fills), engine.halted, stressed,
        *_tables(store), calendar=cal.name, per_year=cal.per_year,
    )  # fmt: skip


def remember(
    model: Model, market: Market, fitted: Any, now: pd.Timestamp, warm_up: str, **settings
) -> dict:
    """What a model would remember now if it had run for the time of ``warm_up``."""
    earlier = now - pd.Timedelta(warm_up)
    market.load(earlier, now)
    model.prepare(earlier, now)
    return _remember(model, market, fitted, earlier, now, **settings)


def _remember(model, market, fitted, start, end, cash, costs, limits, execution=None) -> dict:
    """Let a model decide from ``start`` to ``end`` with a portfolio of its own."""
    store = Ledger()
    broker = SimBroker(market.symbols, cash, start, costs, cal=market.cal)
    engine = _Replay(KEY, model, market, broker, store, limits, strict=True, execution=execution)
    engine.fitted, engine.refits = fitted, False
    closes = market.cal.between(start, end)["close"]
    engine.replay(closes[(closes > start) & (closes < end)], start)
    engine.replay(pd.Series([end]), max(start, closes[closes < end].max()))
    return store.get(KEY, "model", {})


def _tables(store: Ledger) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trades = pd.DataFrame(
        [(f.at, f.symbol, f.qty, f.price, f.cost) for f in store.fills],
        columns=["time", "symbol", "qty", "price", "cost"],
    )
    weights = pd.DataFrame({
        "time": [at for at, targets in store.targets for _ in targets],
        "symbol": [symbol for _, targets in store.targets for symbol in targets],
        "weight": [weight for _, targets in store.targets for weight in targets.values()],
    })  # fmt: skip
    for table in (trades, weights):  # without any rows, pandas could not tell
        table["time"] = pd.to_datetime(table["time"], utc=True)
    events = pd.DataFrame(store.events, columns=["time", "kind", "status", "detail"])
    return trades, weights, events


class _Replay(Engine):
    """An engine that remembers fits between runs of the same history."""

    fits: dict
    refits = True

    def replay(
        self, closes: pd.Series, after: pd.Timestamp, tell: Callable[[float], None] | None = None
    ) -> None:
        """Do everything that is due until the last of ``closes``."""
        for i, until in enumerate(closes):
            due = self.events(after, until)
            while True:
                planned = self.executor.next
                if planned and planned <= until and (not due or planned <= due[0][1]):
                    self.sync(planned)
                    self.executor.pump(planned)
                    continue
                if not due:
                    break
                kind, at = due.pop(0)
                self.sync(at)
                self.step(kind, at)
                if kind == "fit":  # the new model may have its own schedule
                    due = [e for e in due if e[1] == at] + self.events(at, until)
            after = until
            if tell:
                tell(i / len(closes))
        self.sync(after)

    def events(self, after, until):
        found = super().events(after, until)
        return found if self.refits else [e for e in found if e[0] != "fit"]

    def _fit(self, at):
        if at in self.fits:
            self.fitted, detail = self.fits[at]
            return "done", detail
        status, detail = super()._fit(at)
        self.fits[at] = self.fitted, detail
        return status, detail
