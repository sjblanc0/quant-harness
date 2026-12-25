"""Turning orders into positions: the broker interface and the simulated broker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .data import Bars
    from .schedule import Calendar


@dataclass(frozen=True)
class Order:
    """One order. ``qty`` is signed; ``id`` is never used for another order."""

    id: str
    at: pd.Timestamp
    symbol: str
    qty: float
    price: float  # the price at the decision
    kind: str = "market"  # or "limit", or "open" or "close" for an auction
    limit: float | None = None  # the worst price that a limit order accepts


@dataclass(frozen=True)
class Fill:
    id: str
    at: pd.Timestamp
    symbol: str
    qty: float
    price: float
    cost: float = 0.0


@dataclass(frozen=True)
class OrderState:
    """What has become of an order."""

    open: bool  # it may still fill
    filled: float  # signed shares so far
    price: float | None = None  # their average price
    detail: str = ""


@dataclass(frozen=True)
class Account:
    cash: float
    equity: float
    positions: dict[str, float] = field(default_factory=dict)  # signed shares, no zeros

    def weights(self, prices: pd.Series) -> pd.Series:
        held = pd.Series(self.positions, dtype=float).reindex(prices.index).fillna(0.0)
        return (held * prices).fillna(0.0) / self.equity


@dataclass(frozen=True)
class Activity:
    """What happened at the broker since the last sync."""

    fills: list[Fill] = field(default_factory=list)
    equity: list[tuple[pd.Timestamp, float]] = field(default_factory=list)
    positions: dict[str, float] = field(default_factory=dict)  # as of now


class OrderRejected(Exception):
    """The broker refused one order. The others still go through."""


class Broker(Protocol):
    """Implement this to trade somewhere new. See ``alpaca.py`` for a complete example.

    These are optional, and allow more styles of execution:

    - ``kinds``: the kinds of `Order` it takes. Only "market" if missing.
    - ``orders(ids, since)``: an `OrderState` for each of these orders, sent since that time.
      Without it, orders are sent and forgotten.
    - ``hold(kind, at, cal)``: the first time from ``at`` on when it takes "open" or "close" orders.
    - ``fractional_shorts``: False if only long positions can be split.
    """

    id: str | None  # the account; two deployments may not share one
    live: bool  # True if real money moves
    fractional: bool  # True if shares can be split
    can_flip: bool  # True if one order may take a position from long to short

    def account(self) -> Account: ...

    def sync(self, bars: Bars, now: pd.Timestamp) -> Activity:
        """Catch up to ``now`` and report new fills and equity readings."""
        ...

    def submit(self, order: Order) -> None:
        """Send one order. Sending the same ``order.id`` twice must not trade twice."""
        ...

    def cancel(self) -> None:
        """Cancel every open order."""
        ...

    def save(self) -> dict:
        """JSON-able state to hand to ``restore`` after a restart."""
        ...

    def restore(self, state: dict) -> None: ...


@dataclass(frozen=True)
class Costs:
    """Trading costs for simulated fills."""

    bps: float = 5.0  # commission, spread and slippage, per dollar traded
    borrow: float = 0.01  # yearly rate on short positions

    def scaled(self, k: float) -> Costs:
        return Costs(self.bps * k, self.borrow * k)


class SimBroker:
    """Fills orders at the open of the next bar. Backtests and paper trading share it."""

    id = None
    live = False
    can_flip = True
    simulated = True
    kinds = ("market", "limit", "open", "close")

    def __init__(
        self,
        symbols: list[str],
        cash: float,
        start: pd.Timestamp,
        costs: Costs | None = None,
        fractional: bool = True,
        cal: Calendar | None = None,
    ):
        self.symbols, self.costs, self.fractional = list(symbols), costs or Costs(), fractional
        self._column = {symbol: i for i, symbol in enumerate(self.symbols)}
        self.cal = cal  # to tell which bars have an auction
        self.cash = float(cash)
        self.time = start  # everything up to here is settled
        self.qty = np.zeros(len(self.symbols))
        self.price = np.full(len(self.symbols), np.nan)
        self.pending: dict[str, Order] = {}
        self.done: dict[str, tuple[float, float]] = {}  # filled since the last cancel
        self._bars: Bars | None = None

    @property
    def equity(self) -> float:
        held = self.qty != 0
        return self.cash + float(self.qty[held] @ self.price[held])

    def account(self) -> Account:
        held = {s: float(q) for s, q in zip(self.symbols, self.qty, strict=True) if q}
        return Account(self.cash, self.equity, held)

    def submit(self, order: Order) -> None:
        self.pending[order.symbol] = order

    def cancel(self) -> None:
        self.pending.clear()
        self.done.clear()

    def orders(self, ids: list[str], since: pd.Timestamp) -> dict[str, OrderState]:
        waiting = {order.id for order in self.pending.values()}
        return {id: OrderState(id in waiting, *self.done.get(id, (0.0, None))) for id in ids}

    def sync(self, bars: Bars, now: pd.Timestamp) -> Activity:
        if bars is not self._bars:
            self._rebase(bars)
            self._bars = bars
        new = bars.between(self.time, now)
        fills, marks = [], []
        opens, closes = new.open.to_numpy(), new.close.to_numpy()
        highs, lows = new.high.to_numpy(), new.low.to_numpy()
        for i, end in enumerate(new.end):
            shorts = float(np.minimum(self.qty * np.nan_to_num(self.price), 0.0).sum())
            years = (end - self.time) / pd.Timedelta("365D")
            self.cash += shorts * self.costs.borrow * years
            if self.pending:
                fills += self._fill(new.start[i], end, opens[i], highs[i], lows[i], closes[i])
            seen = np.isfinite(closes[i])
            self.price[seen] = closes[i][seen]
            self.time = end
            marks.append((end, self.equity))
        return Activity(fills, marks, self.account().positions)

    def _fill(self, start, end, opens, highs, lows, closes) -> list[Fill]:
        fills = []
        for symbol, order in list(self.pending.items()):
            j = self._column[symbol]
            price, at = float(opens[j]), start
            if start < order.at or not np.isfinite(price):
                continue  # the order waits for the symbol's next bar
            if order.kind == "limit":
                buys, limit = order.qty > 0, order.limit
                if not (price <= limit if buys else price >= limit):
                    # Prices that only touched the limit may not have reached this order.
                    if not (lows[j] < limit if buys else highs[j] > limit):
                        continue
                    price = limit
            elif order.kind == "open" and self.cal.hours_at(start)[0] != start:
                continue
            elif order.kind == "close":
                if self.cal.hours_at(start)[1] != end or not np.isfinite(closes[j]):
                    continue
                price, at = float(closes[j]), end
            cost = abs(order.qty) * price * self.costs.bps / 1e4
            self.cash -= order.qty * price + cost
            self.qty[j] += order.qty
            if abs(self.qty[j]) < 1e-9:
                self.qty[j] = 0.0
            self.price[j] = price
            fills.append(Fill(order.id, at, symbol, order.qty, price, cost))
            self.done[order.id] = order.qty, price
            del self.pending[symbol]
        return fills

    def _rebase(self, bars: Bars) -> None:
        """Adjusted history is rewritten after a split or dividend: rescale shares to match."""
        if self.time not in bars.end:
            return
        now = bars.close.loc[self.time].to_numpy()
        fix = np.isfinite(now) & np.isfinite(self.price) & (now > 0)
        ratio = np.where(fix, self.price / np.where(fix, now, 1.0), 1.0)
        self.qty = self.qty * ratio
        self.price = np.where(fix, now, self.price)

    def save(self) -> dict:
        return {
            "cash": self.cash,
            "time": self.time.isoformat(),
            "qty": dict(zip(self.symbols, self.qty.tolist(), strict=True)),
            "price": {
                s: p for s, p in zip(self.symbols, self.price.tolist(), strict=True) if p == p
            },
            "pending": [
                [o.id, o.at.isoformat(), o.symbol, o.qty, o.price, o.kind, o.limit]
                for o in self.pending.values()
            ],
            "done": self.done,
        }

    def restore(self, state: dict) -> None:
        dropped = [s for s, q in state["qty"].items() if q and s not in self.symbols]
        if dropped:
            raise ValueError(f"still holding {dropped}; keep them in symbols until they are sold")
        self.cash, self.time = state["cash"], pd.Timestamp(state["time"])
        self.qty = np.array([state["qty"].get(s, 0.0) for s in self.symbols])
        self.price = np.array([state["price"].get(s, np.nan) for s in self.symbols])
        self.pending = {
            s: Order(i, pd.Timestamp(at), s, q, p, *kind)
            for i, at, s, q, p, *kind in state["pending"]
            if s in self.symbols
        }
        self.done = {id: tuple(filled) for id, filled in state.get("done", {}).items()}
