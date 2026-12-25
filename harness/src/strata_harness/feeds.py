"""Feeds: where a Strata model's inputs come from.

A model names its pipes, and a deployment connects one feed to each. ``Pipes`` checks that they fit,
fetches what decisions need, and hands the model its inputs as they were known at a given moment.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd

from .data import bar_times
from .schedule import Calendar

IRREGULAR = "irregular"
SLACK = 5  # extra sessions, so that a symbol with gaps still has enough bars
# Pipes that take no feed: the harness itself knows what is held, and what time it is.
PORTFOLIO, CLOCK = "portfolio", "clock"
LOOKBACK = pd.Timedelta("730D")  # how old an irregular value may be if its pipe has no max_age
REPORT = pd.Timedelta("120D")  # room for each earlier one, if its pipe does not say how much
TIMES = ("time", "known_at")  # fields that every irregular feed has, as days since 1970
DAY = pd.Timedelta("1D").value
# The harness's own columns, next to those of a pipe's fields, which cannot have such names.
TIME, SYMBOL, KNOWN, COLUMN = "(time)", "(symbol)", "(known at)", "(column)"


class FeedError(ValueError):
    """A feed does not fit its pipe, or returned something it should not."""


class Feed(Protocol):
    """Where the values of a pipe come from. Write a class of this shape; there is no need to
    inherit from it.
    """

    freq: str  # "1D", a bar length such as "1m", or "irregular"
    fields: tuple[str, ...]  # what it can deliver
    # per: "symbol" (the default), or "market" for one series without a symbol column

    def fetch(self, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Rows of time, symbol, the fields, and known_at.

        ``time`` is what a row describes: the start of a bar, the date of a session, or for an
        irregular feed any moment. ``known_at`` is when it could first have been used; a feed with
        regular bars may leave it out if that is when the bar ends.
        """
        ...


@dataclass(frozen=True)
class Held:
    """The portfolio at the time of a decision, for models that ask."""

    weights: Mapping[str, float] = field(default_factory=dict)  # as fractions of equity
    equity: float = math.nan
    cash: float = math.nan


@dataclass(frozen=True)
class Connection:
    """A feed, and its own names for the pipe's fields where they differ."""

    feed: Feed
    names: Mapping[str, str] = field(default_factory=dict)


class Pipes:
    """All inputs of one model. ``model`` is what ``strata.Model.describe()`` says, as a dict."""

    def __init__(self, model: dict, feeds: Mapping[str, Connection], cal: Calendar):
        every, plans = model["recipe"]["pipes"], model["plan"]["pipes"]
        pipes = {name: pipe for name, pipe in every.items() if pipe.get("from", "feed") == "feed"}
        self._own = {name: every[name] for name in sorted(every.keys() - pipes)}
        self._universe, self._cal = model["universe"], cal
        problems = [f"[feeds.{name}]: the model has no such pipe" for name in feeds.keys() - pipes]
        for name, pipe in pipes.items():
            layers = ", ".join(plans[name]["feeds"])
            if name not in feeds:
                problems.append(f"pipe {name!r} has no feed; it is needed by {layers}")
                continue
            found = misfits(pipe, feeds[name])
            problems += [f"pipe {name!r}: {why}; it is needed by {layers}" for why in found]
        if problems:
            raise FeedError("\n".join(sorted(problems)))
        self._pipes = {
            name: (_Irregular if pipe["every"] == IRREGULAR else _Regular)(
                name, pipe, plans[name], feeds[name], model["universe"], cal
            )
            for name, pipe in pipes.items()
        }

    loaded = False

    @property
    def needs_portfolio(self) -> bool:
        return any(pipe["from"] == PORTFOLIO for pipe in self._own.values())

    def load(self, start: pd.Timestamp, end: pd.Timestamp) -> None:
        """Fetch everything that decisions in [start, end] look at."""
        for pipe in self._pipes.values():
            pipe.load(start, end)
        self.loaded = True

    def refresh(self, now: pd.Timestamp) -> None:
        """Bring the inputs up to ``now``, fetching no more than today's bars if possible."""
        for pipe in self._pipes.values():
            pipe.refresh(now)
        self.loaded = True

    def view(self, now: pd.Timestamp, held: Held | None = None) -> dict[str, dict[str, np.ndarray]]:
        """What was known at ``now``, in the form ``strata.Model.run`` takes.

        The newest row of a regular pipe is always the newest bar that has ended. If its values
        have not arrived they are missing; an older bar never takes their place.

        ``held`` is the portfolio. Without it the weights are zero.
        """
        view = {name: pipe.view(now) for name, pipe in self._pipes.items()}
        for name, pipe in self._own.items():
            if pipe["from"] == CLOCK:
                row = _clock(now, self._cal)
            else:
                held = held or Held()
                weights = [held.weights.get(symbol, 0.0) for symbol in self._universe]
                row = {"weight": weights, "equity": [held.equity], "cash": [held.cash]}
            view[name] = {field: np.array([row[field]], dtype=float) for field in pipe["fields"]}
        return view


def _clock(now: pd.Timestamp, cal: Calendar) -> dict[str, list[float]]:
    """The date at the exchange, and the session in progress or the latest one."""
    opens = cal._hours["open"]
    session = opens.searchsorted(now, side="right") - 1
    local = now.tz_convert(cal.tz)
    return {
        "sessions": [session],  # counted as "every 5 sessions" does
        "minutes": [(now - opens.iat[session]) / pd.Timedelta("1min")],
        "weekday": [local.weekday()],
        "day": [local.day],
        "month": [local.month],
        "year": [local.year],
        "days": [now.value / DAY],
    }


def misfits(pipe: dict, connection: Connection) -> list[str]:
    """What keeps a feed from serving a pipe."""
    feed, names = connection.feed, connection.names
    if lacks := [a for a in ("freq", "fields", "fetch") if not hasattr(feed, a)]:
        return [f"its feed {type(feed).__name__} has no {', '.join(lacks)}"]
    if isinstance(feed.fields, str):
        return [f"its feed's fields should be a list or tuple of names, not {feed.fields!r}"]
    try:
        step = _step(feed.freq)
    except ValueError:
        return [f"its feed's freq is {feed.freq!r}: use a bar length, 1D or irregular"]
    found = []
    if extra := sorted(set(names) - set(pipe["fields"])):
        found.append(f"it has no fields {extra} to rename")
    there = {*feed.fields, *(TIMES if feed.freq == IRREGULAR else ())}
    if missing := sorted({names.get(f, f) for f in pipe["fields"]} - there):
        found.append(f"its feed has no {missing}, only {sorted(feed.fields)}")
    if (per := getattr(feed, "per", "symbol")) != pipe["per"]:
        found.append(f"it is per {pipe['per']}, but its feed is per {per}")
    if step != _step(pipe["every"]):
        found.append(f"it needs data every {pipe['every']}, but its feed has {feed.freq}")
    return found


def _step(freq: str) -> pd.Timedelta | None:
    return None if freq == IRREGULAR else pd.Timedelta(freq)


class _Pipe:
    def __init__(self, name, pipe, plan, connection, universe, cal):
        self.name, self.plan, self.cal = name, plan, cal
        self.fields, self.every, self.max_age = pipe["fields"], pipe["every"], pipe.get("max_age")
        self.history = pipe.get("history")
        self.connection, self.symbols = connection, list(universe)
        self.market = pipe["per"] == "market"
        self.columns = pd.Index([""] if self.market else self.symbols)

    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """The feed's rows, checked: TIME, KNOWN, SYMBOL and the pipe's own field names."""
        names = {f: self.connection.names.get(f, f) for f in self.fields}
        who = f"the feed of pipe {self.name!r}"
        return fetch_rows(self.connection.feed, self.symbols, start, end, names, who)


def fetch_rows(
    feed: Feed,
    symbols: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    names: Mapping[str, str],
    who: str,
    some: bool = False,
) -> pd.DataFrame:
    """A feed's rows, checked: TIME, KNOWN, SYMBOL and the fields. ``names`` maps the names of
    the fields that are wanted to the feed's. ``some`` accepts that a field is not there."""
    rows = feed.fetch(symbols, start, end)
    if not isinstance(rows, pd.DataFrame):
        raise FeedError(f"{who} returned {type(rows).__name__}, not a DataFrame")
    market, irregular = getattr(feed, "per", "symbol") == "market", feed.freq == IRREGULAR
    needed = {"time", *(() if some else names.values())} | (set() if market else {"symbol"})
    if missing := sorted(needed - set(rows.columns)):
        raise FeedError(f"{who} returned no {missing}")
    out = pd.DataFrame({TIME: pd.to_datetime(rows["time"])})
    out[SYMBOL] = "" if market else rows["symbol"]
    if known := "known_at" in rows:
        out[KNOWN] = pd.to_datetime(rows["known_at"])
        if out[KNOWN].dt.tz is None or out[KNOWN].isna().any():
            raise FeedError(f"{who}: known_at needs a time with a timezone")
    elif irregular:
        raise FeedError(
            f"{who} is irregular, so it has to say when each value became known (known_at)"
        )
    for ours, theirs in names.items():
        if irregular and theirs in TIMES:
            out[ours] = _ns(_utc(pd.DatetimeIndex(rows[theirs]))) / DAY
        elif theirs in rows:
            out[ours] = rows[theirs].astype(float)
    out = out[out[SYMBOL].isin([""] if market else symbols)].reset_index(drop=True)
    if known:
        out[KNOWN] = out[KNOWN].dt.tz_convert("UTC").dt.as_unit("ns")
    return out


def look_back(pipe: dict, bars: int) -> pd.Timedelta:
    """How long before a decision the oldest value that an irregular pipe gives it may be."""
    age = pd.Timedelta(pipe.get("max_age") or LOOKBACK)
    if bars == 1:
        return age
    return max(age, pd.Timedelta(pipe.get("history") or max(LOOKBACK, bars * REPORT)))


class _Regular(_Pipe):
    """Values on the exchange's own bars: one row for every bar, whether or not anything came."""

    def __init__(self, *args):
        super().__init__(*args)
        self.step = pd.Timedelta(self.every)
        hours = self.cal._hours
        length = 1
        if self.every != "1D":
            length = max(1, (hours["close"] - hours["open"]).median() // self.step)
        # A single bar is only ever the newest one. Anything longer may have gaps to look past.
        self.newest_only = self.plan["bars"] == 1 and self.plan.get("sessions") is None
        self.past = (self.plan.get("sessions") or 0) + math.ceil(self.plan["bars"] / length) + SLACK
        self.starts = self.ends = self.session = None

    def _grid(self, start: pd.Timestamp, end: pd.Timestamp):
        """Start, end and session number of every bar that ended by ``end``, from well before
        the ones a decision at ``start`` looks at."""
        hours = self.cal._hours
        first = hours["open"].searchsorted(start, side="right") - 1
        last = hours["open"].searchsorted(end, side="right")
        first = max(0, first - self.past - 1)  # at the open, the newest bar is yesterday's
        starts, ends, session = [], [], []
        for number in range(first, last):
            opened, closed = hours["open"].iat[number], hours["close"].iat[number]
            if self.every == "1D":
                begin = pd.DatetimeIndex([opened])
            else:
                begin = pd.date_range(opened, closed, freq=self.step, inclusive="left")
            finish = begin[1:].append(pd.DatetimeIndex([closed]))
            starts.append(_ns(begin))
            ends.append(_ns(finish))
            session.append(np.full(len(begin), number, dtype=np.int64))
        starts, ends, session = (np.concatenate(x) for x in (starts, ends, session))
        done = ends <= end.value
        return starts[done], ends[done], session[done]

    def _first(self, ends: np.ndarray, session: np.ndarray, now: pd.Timestamp) -> int:
        """The oldest row that a decision at ``now`` is given."""
        newest = ends.searchsorted(now.value, side="right") - 1
        if newest < 0:
            raise FeedError(f"pipe {self.name!r}: nothing was loaded for {now}")
        if self.newest_only:
            return newest
        return int(session.searchsorted(session[newest] - self.past))

    def load(self, start, end):
        starts, ends, session = self._grid(start, end)
        first = self._first(ends, session, start)
        self.starts, self.ends, self.session = starts[first:], ends[first:], session[first:]
        shape = len(self.ends), len(self.columns)
        self.values = {f: np.full(shape, np.nan) for f in self.fields}
        self.known = np.zeros(shape, dtype=np.int64)
        self._fill(end)
        self._require_history(start)

    def refresh(self, now):
        """History is fetched again each session, because a split changes all of it."""
        if self.newest_only or self.ends is None:
            return self.load(now, now)
        starts, ends, session = self._grid(now, now)
        first = self._first(ends, session, now)
        if session[-1] != self.session[-1] or ends[first] < self.ends[0]:
            return self.load(now, now)
        new = ends > self.ends[-1]
        self.starts, self.ends, self.session = (
            np.append(old, more[new])
            for old, more in ((self.starts, starts), (self.ends, ends), (self.session, session))
        )
        blank = np.full((int(new.sum()), len(self.columns)), np.nan)
        self.values = {f: np.vstack([v, blank]) for f, v in self.values.items()}
        self.known = np.vstack([self.known, np.zeros(blank.shape, dtype=np.int64)])
        self._fill(now, int(self.session.searchsorted(self.session[-1])))

    def _fill(self, end: pd.Timestamp, first: int = 0) -> None:
        """Fetch the bars from row ``first`` on, and replace what was there."""
        rows = self.fetch(pd.Timestamp(self.starts[first], tz="UTC"), end)
        _, ended, keep = bar_times(pd.DatetimeIndex(rows[TIME]), self.every, self.cal)
        rows, ended = rows[keep], _ns(ended)
        inside = (ended >= self.ends[first]) & (ended <= self.ends[-1])
        rows, ended = rows[inside], ended[inside]
        at = self.ends.searchsorted(ended)
        if len(at) and (self.ends[at] != ended).any():
            odd = rows[TIME][self.ends[at] != ended].iloc[0]
            raise FeedError(
                f"the feed of pipe {self.name!r} has a row at {odd}, "
                f"where no {self.every} bar of the session starts"
            )
        column = self.columns.get_indexer(rows[SYMBOL])
        cells = at * len(self.columns) + column
        if len(np.unique(cells)) < len(cells):
            raise FeedError(f"the feed of pipe {self.name!r} has two rows for the same bar")
        # Nobody can know a bar before it has ended.
        known = _ns(pd.DatetimeIndex(rows[KNOWN])) if KNOWN in rows else ended
        self.known[first:] = 0
        self.known.flat[cells] = np.maximum(known, ended)
        for name, table in self.values.items():
            table[first:] = np.nan
            table.flat[cells] = rows[name].to_numpy()
        self.late = (self.known > self.ends[:, None]).any(axis=1)

    def _require_history(self, start: pd.Timestamp) -> None:
        if self.newest_only:
            return
        before = self.ends <= start.value
        there = before & ~np.isnan(next(iter(self.values.values()))).all(axis=1)
        # The newest bar may still be on its way.
        have, need = int(there.sum()), self.plan["bars"] - 1
        sessions = len(np.unique(self.session[there & (self.session < self.session[before][-1])]))
        if have < need or sessions < (self.plan.get("sessions") or 0):
            wants = f"{self.plan['bars']} bars"
            if self.plan.get("sessions"):
                wants += f" and {self.plan['sessions']} finished sessions"
            raise FeedError(
                f"pipe {self.name!r} needs {wants} before {start}; "
                f"its feed has {have} bars in {sessions} finished sessions"
            )

    def view(self, now):
        last = int(self.ends.searchsorted(now.value, side="right"))
        rows = slice(self._first(self.ends, self.session, now), last)
        out = {name: table[rows] for name, table in self.values.items()}
        if self.late[rows].any():
            hidden = self.known[rows] > now.value
            out = {name: np.where(hidden, np.nan, table) for name, table in out.items()}
        return {**out, "session": self.session[rows]}


class _Irregular(_Pipe):
    """Values that arrive when they arrive. A decision gets the newest ones that were known."""

    def load(self, start, end):
        self.age = pd.Timedelta(self.max_age) if self.max_age else LOOKBACK
        back = look_back({"max_age": self.max_age, "history": self.history}, self.plan["bars"])
        rows = self.fetch(start - back, end).dropna(subset=self.fields)
        rows[TIME] = _utc(pd.DatetimeIndex(rows[TIME]))
        rows[COLUMN] = self.columns.get_indexer(rows[SYMBOL])
        # By symbol, what describes the latest moment is last, and of corrections the last one.
        rows = rows.sort_values([COLUMN, TIME, KNOWN], kind="stable")
        self.time, self.known = (_ns(pd.DatetimeIndex(rows[c])) for c in (TIME, KNOWN))
        self.column, self.table = rows[COLUMN].to_numpy(), rows[self.fields].to_numpy()

    def refresh(self, now):
        self.load(now, now)

    def view(self, now):
        """One row for each value back, the newest last. A symbol whose newest value is older than
        ``max_age`` has none."""
        bars = self.plan["bars"]
        out = np.full((bars, len(self.columns), len(self.fields)), np.nan)
        at = np.flatnonzero(self.known <= now.value)
        column, time = self.column[at], self.time[at]
        # A correction takes the place of what it corrects.
        last = np.append((column[1:] != column[:-1]) | (time[1:] != time[:-1]), True)[: len(at)]
        at, column, time = at[last], column[last], time[last]
        ends = column.searchsorted(column, side="right")
        back = ends - np.arange(len(at))  # 1 for the newest of its symbol
        fresh = time[ends - 1] >= (now - self.age).value
        keep = fresh & (back <= bars)
        out[bars - back[keep], column[keep]] = self.table[at[keep]]
        return {name: out[:, :, i].copy() for i, name in enumerate(self.fields)}


def _utc(times: pd.DatetimeIndex) -> pd.DatetimeIndex:
    times = times.tz_localize("UTC") if times.tz is None else times.tz_convert("UTC")
    return times.as_unit("ns")


def _ns(times: pd.DatetimeIndex) -> np.ndarray:
    return times.as_unit("ns").asi8
