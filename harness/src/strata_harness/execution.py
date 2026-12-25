"""How trades reach the market: at once, with a limit, in an auction, or in slices.

A decision says how many shares to trade. The `Executor` turns that into orders and works them
until they are filled or their time is up. It acts only at times that follow from the decision, the
settings and the calendar, so a backtest does what paper and live trading do.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import pandas as pd

from .broker import Order, OrderRejected
from .errors import ConfigError
from .schedule import Calendar

if TYPE_CHECKING:
    from .engine import Engine

log = logging.getLogger("strata_harness")
OPTIONS = {  # by style: the settings that it takes
    "market": (),
    "limit": ("offset", "wait", "then"),
    "open": (),
    "close": (),
    "slices": ("over", "every", "max_share"),
}
SETTLE = pd.Timedelta("15m")  # until the results of a closing auction must be known
NONE = 1e-9  # shares


@dataclass(frozen=True)
class Execution:
    """The settings of ``[execution]``."""

    use: str = "market"
    offset: float = 10.0  # limit: how much worse than the decision's price, in basis points
    wait: str = "30m"  # limit: trading time until giving up, or "session"
    then: str = "cancel"  # limit: what to do with the rest, "cancel" or "market"
    over: str = "1h"  # slices: trading time from the first to the end of the last
    every: str = "5m"  # slices: time between two
    max_share: float | None = None  # slices: at most this share of the volume

    @classmethod
    def read(cls, options: dict) -> Execution:
        use = options.get("use", "market")
        if use not in OPTIONS:
            raise ConfigError(f"[execution] use must be one of {', '.join(OPTIONS)}")
        if extra := sorted(set(options) - {"use", *OPTIONS[use]}):
            takes = ", ".join(OPTIONS[use]) or "no settings"
            raise ConfigError(f"[execution] {extra} do not go with {use!r}, which takes {takes}")
        self = cls(**options)
        for name in ("wait", "over", "every"):
            if name == "wait" and self.wait == "session":
                continue
            try:
                fine = pd.Timedelta(getattr(self, name)) > pd.Timedelta(0)
            except (ValueError, TypeError):
                fine = False
            if not fine:
                raise ConfigError(f'[execution] {name} must be a time such as "30m"')
        if self.then not in ("cancel", "market"):
            raise ConfigError('[execution] then must be "cancel" or "market"')
        if type(self.offset) not in (int, float) or not abs(self.offset) < 10_000:
            raise ConfigError("[execution] offset must be a number of basis points")
        share = self.max_share
        if share is not None and not (type(share) in (int, float) and 0 < share <= 1):
            raise ConfigError("[execution] max_share must be above 0 and at most 1")
        if pd.Timedelta(self.every) > pd.Timedelta(self.over):
            raise ConfigError("[execution] every must not be longer than over")
        return self

    @property
    def kinds(self) -> set[str]:
        """The kinds of order that it needs."""
        if self.use == "limit":
            return {"limit", "market"} if self.then == "market" else {"limit"}
        return {"open": {"open", "market"}, "close": {"close"}}.get(self.use, {"market"})

    def check(self, broker: Any, freq: str) -> None:
        """Refuse a style that this broker, or a simulation with these bars, cannot do."""
        if self.use != "market" and not hasattr(broker, "orders"):
            raise ConfigError(f"[execution] {self.use!r}: the broker does not report on its orders")
        if missing := sorted(self.kinds - set(getattr(broker, "kinds", ("market",)))):
            raise ConfigError(
                f"[execution] {self.use!r}: the broker does not take {', '.join(missing)} orders"
                " with these settings"
            )
        step = None
        if self.use == "slices":
            step = "every", self.every
        elif self.use == "limit" and self.wait != "session":
            step = "wait", self.wait
        if step is None or not (getattr(broker, "simulated", False) or self.max_share):
            return
        name, length = step
        if freq == "1D" or pd.Timedelta(length) % pd.Timedelta(freq):
            raise ConfigError(
                f"[execution] {name} = {length!r} cannot be simulated or measured with {freq} bars"
                f" in [data]: use shorter bars that divide it"
            )

    def times(self, at: pd.Timestamp, cal: Calendar, broker: Any) -> dict[str, Any]:
        """When to send the first orders, and when to give up on what is still open."""
        hold = getattr(broker, "hold", None)
        send = hold(self.use, at, cal) if hold and self.use in ("open", "close") else at
        if self.use == "market":
            return {"start": send, "end": None}
        if self.use == "open":
            return {"start": send, "end": _session(cal, send, "open")[1]}
        opened, closed = _session(cal, send, "close")
        if self.use == "close":
            return {"start": send, "end": closed + SETTLE}
        begin = max(at, opened)
        length = self.over if self.use == "slices" else self.wait
        end = closed if length == "session" else min(begin + pd.Timedelta(length), closed)
        # The clock of a limit order starts with the session, but it can be sent before.
        return {"start": begin if self.use == "slices" else at, "begin": begin, "end": end}


def _session(cal: Calendar, at: pd.Timestamp, until: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The first session with its close after ``at``, or with its open not before it."""
    hours = cal._hours
    i = hours[until].searchsorted(at, side="right" if until == "close" else "left")
    return hours["open"].iat[i], hours["close"].iat[i]


class Trade(NamedTuple):
    """What to do in one symbol. ``then`` opens the other side, once ``first`` has closed one."""

    symbol: str
    first: float
    then: float = 0.0
    whole: tuple[bool, bool] = (False, False)  # whether each of them takes whole shares only


class Executor:
    """Works the orders of the latest decision.

    Everything it knows is in ``work``, which is saved before any order is sent. Order ids follow
    from the decision, so sending one again after a crash does not trade twice.
    """

    def __init__(self, engine: Engine, style: Execution):
        self.engine, self.style = engine, style
        self.work: dict | None = None

    @property
    def broker(self) -> Any:
        return self.engine.broker

    @property
    def tracks(self) -> bool:
        return hasattr(self.broker, "orders")

    @property
    def simulated(self) -> bool:
        return getattr(self.broker, "simulated", False)

    @property
    def next(self) -> pd.Timestamp | None:
        """When there is something to do, other than to look at the open orders."""
        return _time(self.work and self.work["next"])

    @property
    def flattening(self) -> bool:
        return bool(self.work) and self.work["kind"] == "flatten"

    def watching(self, now: pd.Timestamp) -> bool:
        """Whether an answer of the broker may come soon that needs a reaction."""
        if not self.work or self.simulated:
            return False
        opened, _ = _session(self.engine.market.cal, now, "close")
        orders = [leg["order"] for leg in self.work["legs"].values() if leg["order"]]
        return bool(orders) and (now >= opened or not all(o["sent"] for o in orders))

    def restore(self) -> None:
        w = self.work = self.engine.store.get(self.engine.key, "work")
        orders = [leg["order"] for leg in w["legs"].values()] if w else []
        if cut_off := [o["at"] for o in orders if o and not o["sent"]]:
            w["next"] = min(cut_off)  # the process stopped while it was sending them

    def _save(self) -> None:
        if not self.engine.strict:
            self.engine.store.set(self.engine.key, "work", self.work)

    # one decision ---------------------------------------------------------------------------
    def begin(
        self, id: str, kind: str, at: pd.Timestamp, trades: list[Trade], prices: dict[str, float]
    ) -> tuple[int, int]:
        """Start on a decision's trades: how many orders were sent now, and how many refused."""
        style = self.style if kind == "decide" else Execution()
        if not self.tracks or (self.engine.strict and style.use == "market"):
            return self._send_and_forget(id, at, trades, prices)
        cal = self.engine.market.cal if style.use != "market" else None
        times = {k: v and v.isoformat() for k, v in style.times(at, cal, self.broker).items()}
        self.work = {
            "id": id, "kind": kind, "at": at.isoformat(), "style": asdict(style), "late": False,
            "next": None, **times,
            "legs": {
                t.symbol: {
                    "price": prices.get(t.symbol) or 0.0,
                    "todo": [q for q in (t.first, t.then) if q], "whole": list(t.whole),
                    "leg": 0, "filled": 0.0, "before": 0.0,  # in this leg, and in those before
                    "tried": [], "sent": 0, "order": None, "refused": False,
                }
                for t in trades
            },
        }  # fmt: skip
        return self.pump(at)

    def _send_and_forget(self, id, at, trades, prices) -> tuple[int, int]:
        engine, refused = self.engine, 0
        for trade in trades:
            symbol = trade.symbol
            order = Order(f"{id}-{symbol}", at, symbol, trade.first, prices.get(symbol) or 0.0)
            try:
                self.broker.submit(order)
                engine.store.add_order(engine.key, order, "submitted")
            except OrderRejected as problem:
                refused += 1
                engine.store.add_order(engine.key, order, "rejected", str(problem))
        if refused:
            self._tell_refused(refused)
        return len(trades), refused

    def _tell_refused(self, count: int) -> None:
        name = self.engine.key.partition("@")[0]
        self.engine.notify("orders", f"{count} orders rejected", f"see: strata orders {name}")

    def pump(self, now: pd.Timestamp, act: bool = True) -> tuple[int, int]:
        """Look at the open orders and send what is due. Safe to call at any time.

        ``act=False`` only looks: a simulated broker acts at the planned times and no others.
        """
        w = self.work
        if w is None:
            return 0, 0
        self._look()
        sent = refused = 0
        if act:
            end = _time(w["end"])
            if end is not None and now >= end and not w["late"]:
                if self._open():
                    self.broker.cancel()
                    self._look()
                w["late"] = True
            sent, refused = self._send(now)
            if refused:
                self._tell_refused(refused)
            w["next"] = self._next(now)
        legs = w["legs"].values()
        idle = act and not w["next"] and not any(leg["order"] for leg in legs)
        if idle or not any(_alive(leg) for leg in legs):
            self._finish()
        self._save()
        return sent, refused

    def stop(self) -> list[str]:
        """Cancel what is open. Returns the symbols where the broker has not confirmed that."""
        if self.work:
            self._look()
        self.broker.cancel()
        if not self.work:
            return []
        self._look()
        deadline = time.monotonic() + 10
        while self._open() and time.monotonic() < deadline:
            time.sleep(0.5)
            self._look()
        still = self._open()
        self._finish()
        self._save()
        return still

    # the parts ------------------------------------------------------------------------------
    def _open(self) -> list[str]:
        """Symbols with an order at the broker."""
        legs = self.work["legs"].items()
        return [s for s, leg in legs if leg["order"] and leg["order"]["sent"]]

    def _look(self) -> None:
        """Take in what the broker says about the orders it has."""
        w, engine = self.work, self.engine
        waiting = {
            leg["order"]["id"]: leg
            for leg in w["legs"].values()
            if leg["order"] and leg["order"]["sent"]
        }
        if not waiting:
            return
        states = self.broker.orders(list(waiting), _time(w["at"]))
        for id, leg in waiting.items():
            state = states.get(id)
            if state is None:
                continue  # nothing is known: it may still be open
            order = leg["order"]
            if (state.open, state.filled) != (order["open"], order["filled"]):
                order["open"], order["filled"] = state.open, state.filled
                status = _status(state, order["qty"])
                engine.store.update_order(id, status, state.filled, state.price, state.detail)
            if state.open:
                continue
            leg["order"] = None
            leg["filled"] += state.filled
            if abs(leg["todo"][leg["leg"]] - leg["filled"]) < NONE:
                leg["before"] += abs(leg["filled"])
                leg["leg"], leg["filled"], leg["tried"] = leg["leg"] + 1, 0.0, []

    def _send(self, now: pd.Timestamp) -> tuple[int, int]:
        """Send the orders that are due, after writing down that they will be sent."""
        w, engine = self.work, self.engine
        volume = self._volume(now)
        for symbol, leg in w["legs"].items():
            if leg["order"] or not _alive(leg):
                continue
            if found := self._due(symbol, leg, now, volume):
                kind, qty = found
                leg["sent"] += 1
                leg["tried"].append(kind)
                again = f".{leg['sent']}" if leg["sent"] > 1 else ""
                limit = None
                if kind == "limit":
                    worse = w["style"]["offset"] / 1e4 * (1 if qty > 0 else -1)
                    limit = leg["price"] * (1 + worse)
                leg["order"] = {
                    "id": f"{w['id']}-{symbol}{again}", "at": now.isoformat(), "kind": kind,
                    "qty": qty, "limit": limit, "sent": False, "open": True, "filled": 0.0,
                }  # fmt: skip
        batch = [(s, g) for s, g in w["legs"].items() if g["order"] and not g["order"]["sent"]]
        if not batch:
            return 0, 0
        self._save()
        sent = refused = 0
        for symbol, leg in batch:
            o = leg["order"]
            at = pd.Timestamp(o["at"])
            if now - at > engine.grace:  # cut off long ago: too late now
                leg["order"], leg["refused"] = None, True
                continue
            order = Order(o["id"], at, symbol, o["qty"], leg["price"], o["kind"], o["limit"])
            try:
                self.broker.submit(order)
            except OrderRejected as problem:
                refused += 1
                leg["order"], leg["refused"] = None, True
                engine.store.add_order(engine.key, order, "rejected", str(problem))
            except Exception:
                if engine.strict:
                    raise
                log.exception("%s: cannot send orders now: will retry", engine.key)
                break
            else:
                o["sent"] = True
                engine.store.add_order(engine.key, order, "submitted")
            sent += 1
        engine._save_broker()
        self._save()
        return sent, refused

    def _due(self, symbol: str, leg: dict, now: pd.Timestamp, volume) -> tuple[str, float] | None:
        """The kind and size of the order to send now for one symbol."""
        w = self.work
        style, second = w["style"], leg["leg"] > 0
        use, rest = style["use"], leg["todo"][leg["leg"]] - leg["filled"]
        kind = use
        if w["late"]:
            kind = "market" if use == "limit" and style["then"] == "market" else None
        elif now < _time(w["start"]):
            kind = None
        elif use == "slices":
            return self._slice(symbol, leg, rest, now, volume)
        elif second and use in ("open", "close"):  # one auction does not do both
            kind = "market" if use == "open" else None
        if kind is None or kind in leg["tried"]:
            return None
        return kind, rest

    def _slice(self, symbol, leg, rest, now, volume) -> tuple[str, float] | None:
        style, (count, number) = self.work["style"], self._slices(now)
        total = leg["before"] + sum(abs(q) for q in leg["todo"][leg["leg"] :])
        size = total * min(number / count, 1.0) - leg["before"] - abs(leg["filled"])
        if volume is not None:
            size = min(size, style["max_share"] * volume.get(symbol, 0.0))
        size = min(size, abs(rest))
        if leg["whole"][leg["leg"]]:
            size = float(math.floor(size + NONE))
        small = size * leg["price"] < self.engine.limits.min_order and number < count
        return None if size < NONE or small else ("market", math.copysign(size, rest))

    def _slices(self, now: pd.Timestamp) -> tuple[int, int]:
        """How many slices there are, and the number of the one that is due."""
        w = self.work
        start, end = _time(w["start"]), _time(w["end"])
        every = pd.Timedelta(w["style"]["every"])
        return math.ceil((end - start) / every), (now - start) // every + 1

    def _volume(self, now: pd.Timestamp) -> dict[str, float] | None:
        """Shares traded in the latest bars, as many of them as make up a slice."""
        style = self.work["style"]
        if style["max_share"] is None or self.work["late"]:
            return None
        end = self.engine.market.bars.end
        last = end[end.searchsorted(now, side="right") - 1]
        bars = self.engine.market.bars.between(last - pd.Timedelta(style["every"]), last)
        return bars.volume.sum().to_dict()

    def _next(self, now: pd.Timestamp) -> str | None:
        w = self.work
        start, end = _time(w["start"]), _time(w["end"])
        times = [] if w["late"] else [t for t in (start, end) if t is not None]
        if w["style"]["use"] == "slices" and start <= now < end:
            times.append(start + self._slices(now)[1] * pd.Timedelta(w["style"]["every"]))
        later = [t for t in times if t > now]
        return min(later).isoformat() if later else None

    def _finish(self) -> None:
        """Say what was not filled next to the decision, and forget about it."""
        w, self.work = self.work, None
        short = [s for s, leg in w["legs"].items() if leg["leg"] < len(leg["todo"])]
        if short:
            names = ", ".join(short[:5]) + (", ..." if len(short) > 5 else "")
            said = f"{len(short)} not completely filled: {names}"
            self.engine.store.amend(self.engine.key, w["kind"], _time(w["at"]), said)
            self.engine.notify("orders", f"{len(short)} trades not completely filled", names)


def _alive(leg: dict) -> bool:
    return leg["leg"] < len(leg["todo"]) and not leg["refused"]


def _status(state: Any, qty: float) -> str:
    if abs(qty - state.filled) < NONE:
        return "filled"
    if state.filled:
        return "partly filled"
    return "submitted" if state.open else "not filled"


def _time(text: str | None) -> pd.Timestamp | None:
    return pd.Timestamp(text) if text else None
