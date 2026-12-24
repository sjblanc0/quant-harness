"""Replaying history through the engine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from .broker import Costs, SimBroker
from .data import Market
from .engine import Engine, Limits
from .model import Model
from .report import daily_returns, metrics
from .store import Store


@dataclass(frozen=True)
class Result:
    equity: pd.Series  # after every bar
    returns: pd.Series  # per session, net of costs
    metrics: dict
    fills: int
    halted: str | None = None
    stressed: dict[float, pd.Series] = field(default_factory=dict)  # returns at k times the costs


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
) -> Result:
    """Run the model's own schedule over history, refits included.

    Each entry of ``stress`` repeats the trading at that multiple of the costs. Fits are
    reused, which is sound because a fit never sees the portfolio.
    """
    cal = market.cal
    sessions = cal.between(*(pd.Timestamp(t, tz=cal.tz) for t in (start, end)))
    if sessions.empty:
        raise ValueError(f"no {cal.name} sessions between {start} and {end}")
    begin = sessions.index[0].tz_localize(cal.tz).tz_convert("UTC")
    finish = sessions["close"].iloc[-1]
    market.load(begin, finish)
    model.prepare(begin, finish)
    costs, fits = costs or Costs(), {}
    scales = (1.0, *stress)

    def run(scale: float, done: int) -> tuple[Store, Engine]:
        store = Store()
        broker = SimBroker(market.symbols, cash, begin, costs.scaled(scale), fractional)
        engine = _Replay("backtest", model, market, broker, store, limits, strict=True)
        engine.fits = fits
        store.add_equity("backtest", [(begin, cash)])
        if model.refit:
            engine.step("fit", begin)
        days = [*sessions["close"].iloc[:-1], finish]
        after = begin
        for i, until in enumerate(days):
            due = engine.events(after, until)
            while due:
                kind, at = due.pop(0)
                engine.sync(at)
                engine.step(kind, at)
                if kind == "fit":  # the new model may have its own schedule
                    due = [e for e in due if e[1] == at] + engine.events(at, until)
            after = until
            if progress:
                progress((done + i / len(days)) / len(scales))
        engine.sync(finish)
        return store, engine

    store, engine = run(1.0, 0)
    equity = store.equity("backtest")
    returns = daily_returns(equity, cal)
    fills = store.db.execute("SELECT count(*) FROM fills").fetchone()[0]
    stressed = {
        k: daily_returns(run(k, i)[0].equity("backtest"), cal) for i, k in enumerate(stress, 1)
    }
    return Result(equity, returns, metrics(returns, cal.per_year), fills, engine.halted, stressed)


class _Replay(Engine):
    """An engine that remembers fits between runs of the same history."""

    fits: dict

    def _fit(self, at):
        if at in self.fits:
            self.fitted = self.fits[at]
            return "done", ""
        result = super()._fit(at)
        self.fits[at] = self.fitted
        return result
