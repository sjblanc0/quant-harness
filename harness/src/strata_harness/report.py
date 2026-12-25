"""Numbers people compare models with."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schedule import Calendar


def daily_returns(equity: pd.Series, cal: Calendar) -> pd.Series:
    """Session returns from equity readings taken at any times."""
    if equity.empty:
        return pd.Series(dtype=float)
    # A session that closes at midnight belongs to the day that just ended.
    dates = (equity.index - pd.Timedelta("1ns")).tz_convert(cal.tz).tz_localize(None).normalize()
    last = equity.groupby(dates).last()
    before = last.shift().fillna(equity.iloc[0])
    returns = last / before - 1
    opening_only = len(equity[dates == dates[0]]) == 1 and len(last) > 1
    return returns.iloc[1:] if opening_only else returns


def metrics(returns: pd.Series, per_year: int = 252) -> dict[str, float | None]:
    """Headline statistics of session returns. None where there is too little to say."""
    r = returns.to_numpy(dtype=float)
    names = "total_return cagr sharpe volatility max_drawdown hit_rate worst_day"
    if not r.size:
        return {"days": 0, **dict.fromkeys(names.split())}
    growth = np.cumprod(1 + r)
    peak = np.maximum(np.maximum.accumulate(growth), 1.0)
    std = float(r.std(ddof=1)) if r.size > 1 else 0.0
    traded = r[r != 0]
    return {
        "days": int(r.size),
        "total_return": float(growth[-1] - 1),
        "cagr": float(growth[-1] ** (per_year / r.size) - 1) if growth[-1] > 0 else -1.0,
        "sharpe": float(r.mean() / std * np.sqrt(per_year)) if std > 1e-12 else None,
        "volatility": float(std * np.sqrt(per_year)) if r.size > 1 else None,
        "max_drawdown": float((growth / peak - 1).min()),
        "hit_rate": float((traded > 0).mean()) if traded.size else None,
        "worst_day": float(r.min()),
    }


PERIODS = {
    "year": lambda d: d.strftime("%Y"),
    "quarter": lambda d: d.to_period("Q").astype(str),
    "month": lambda d: d.strftime("%Y-%m"),
    "week": lambda d: d.strftime("%G-W%V"),
}


def breakdown(returns: pd.Series, by: str, per_year: int = 252) -> list[dict]:
    """The same statistics for every year, quarter, month or week."""
    if returns.empty:
        return []
    groups = returns.groupby(np.asarray(PERIODS[by](returns.index)))
    return [{"period": period, **metrics(r, per_year)} for period, r in groups]


def shortfall(orders: list[dict]) -> float | None:
    """How much worse orders filled than at the prices of their decisions, in basis points.

    Adds ``shortfall`` to each order, and returns the average, weighted by value.
    """
    lost = traded = 0.0
    for o in orders:
        o["shortfall"] = None
        if o["filled"] and o["filled_price"] and o["price"]:
            value = o["filled"] * o["price"]
            loss = o["filled"] * o["filled_price"] - value
            o["shortfall"] = loss / abs(value) * 1e4
            lost, traded = lost + loss, traded + abs(value)
    return lost / traded * 1e4 if traded else None
