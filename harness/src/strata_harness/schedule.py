"""When things happen: exchange sessions, and schedules defined relative to them.

    daily(at="close+5m")                     five minutes after every close, half days included
    daily(at="09:45", every=5)               every fifth session, exchange time
    weekly(at="open-30m", on="last")         before the open of each week's last session
    monthly(at="close+5m", on="first")       after the first close of each month
    intraday("5m", start="open+30m", end="close-10m")

Schedules combine with ``|``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, lru_cache

import exchange_calendars
import pandas as pd

# Session counts start here, so `every=5` lands on the same days in any backtest or restart.
EPOCH = "1990-01-01"
_AT = re.compile(r"^(open|close)(?:\s*([+-])\s*(\w+))?$")
_CLOCK = re.compile(r"^\d{1,2}:\d{2}$")


class Calendar:
    """Exchange sessions. A session is a tz-naive midnight date; its open and close are UTC."""

    def __init__(self, name: str = "XNYS"):
        self.name = name
        self._cal = exchange_calendars.get_calendar(name, start=EPOCH)
        self.tz = self._cal.tz

    @cached_property
    def _hours(self) -> pd.DataFrame:
        return self._cal.schedule[["open", "close"]]

    @cached_property
    def _by_session(self) -> dict[pd.Timestamp, tuple[pd.Timestamp, pd.Timestamp]]:
        """The same to look up: a long backtest asks for these a hundred thousand times."""
        hours = self._hours
        return dict(zip(hours.index, zip(hours["open"], hours["close"], strict=True), strict=True))

    @cached_property
    def per_year(self) -> int:
        """Sessions in a typical year: 252 for US stocks, 365 for a market that never closes."""
        return round(len(self._hours.loc["2010":"2019"]) / 10)

    def between(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Sessions touching the local dates of [start, end], with their open and close."""
        lo, hi = (pd.Timestamp(t).tz_convert(self.tz).tz_localize(None) for t in (start, end))
        return self._hours.loc[lo.normalize() : hi.normalize()]

    def hours(self, session: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
        return self._by_session[session]

    def closes_at(self, time: pd.Timestamp) -> pd.Timestamp:
        """End of the session in progress, or of the latest one. Knows about half days."""
        i = self._hours["open"].searchsorted(time, side="right") - 1
        return self._hours["close"].iat[max(i, 0)]

    def hours_at(self, time: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
        """The session in progress, or the latest one."""
        i = max(self._hours["open"].searchsorted(time, side="right") - 1, 0)
        return self._hours["open"].iat[i], self._hours["close"].iat[i]

    def index_of(self, time: pd.Timestamp) -> int:
        """The number of the session in progress, or of the latest one."""
        return int(self._hours["open"].searchsorted(time, side="right")) - 1

    def closes_before(self, time: pd.Timestamp) -> pd.Timestamp:
        """The latest close up to this time."""
        i = self._hours["close"].searchsorted(time, side="right") - 1
        return self._hours["close"].iat[max(i, 0)]

    def number(self, session: pd.Timestamp) -> int:
        return int(self._hours.index.get_loc(session))

    def in_period(self, session: pd.Timestamp, freq: str) -> pd.DatetimeIndex:
        """All sessions in the same week ("W") or month ("M")."""
        period = session.to_period(freq)
        return self._hours.loc[period.start_time : period.end_time].index

    def resolve(self, at: str, session: pd.Timestamp) -> pd.Timestamp:
        """Turn "close-10m" or "09:45" into a UTC time on a session."""
        at = at.strip()
        if match := _AT.match(at):
            anchor, sign, offset = match.groups()
            time = self.hours(session)[anchor == "close"]
            if offset:
                delta = pd.Timedelta(offset)
                time = time + delta if sign == "+" else time - delta
            return time
        if _CLOCK.match(at):
            return pd.Timestamp(f"{session.date()} {at}", tz=self.tz).tz_convert("UTC")
        raise ValueError(f"cannot read time {at!r}; use 'open', 'close-10m' or '09:45'")


@lru_cache
def calendar(name: str) -> Calendar:
    return Calendar(name)


@dataclass(frozen=True)
class Schedule:
    """A rule giving the times in one session. Write your own with ``Schedule(fn, "label")``."""

    times: Callable[[Calendar, pd.Timestamp], list[pd.Timestamp]]
    label: str = "custom"

    def between(
        self, cal: Calendar, after: pd.Timestamp, until: pd.Timestamp
    ) -> list[pd.Timestamp]:
        """Scheduled times in (after, until]."""
        day = pd.Timedelta("1D")  # an offset can push a time past its own session's date
        found = {t for s in cal.between(after - day, until + day).index for t in self.times(cal, s)}
        return sorted(t for t in found if after < t <= until)

    def next(self, cal: Calendar, after: pd.Timestamp) -> pd.Timestamp | None:
        for days in (4, 40, 400):
            if times := self.between(cal, after, after + pd.Timedelta(days=days)):
                return times[0]
        return None

    def __or__(self, other: Schedule) -> Schedule:
        return Schedule(
            lambda cal, s: self.times(cal, s) + other.times(cal, s), f"{self.label} | {other.label}"
        )


def daily(at: str = "close+5m", every: int = 1) -> Schedule:
    label = f"daily at {at}" if every == 1 else f"every {every} sessions at {at}"
    return Schedule(
        lambda cal, s: [cal.resolve(at, s)] if cal.number(s) % every == 0 else [], label
    )


def _periodic(freq: str, name: str, at: str, on: str) -> Schedule:
    if on not in ("first", "last"):
        raise ValueError("on must be 'first' or 'last'")
    pick = 0 if on == "first" else -1
    return Schedule(
        lambda cal, s: [cal.resolve(at, s)] if cal.in_period(s, freq)[pick] == s else [],
        f"{name} on the {on} session at {at}",
    )


def weekly(at: str = "close+5m", on: str = "last") -> Schedule:
    return _periodic("W", "weekly", at, on)


def monthly(at: str = "close+5m", on: str = "last") -> Schedule:
    return _periodic("M", "monthly", at, on)


def refit_schedule(text: str, cal: Calendar) -> Schedule:
    """ "daily at close+2h", "every 5 sessions at close+2h", or "weekly at close+2h" and "monthly
    at close+2h", which mean the last session of each."""
    found = re.fullmatch(r"(daily|weekly|monthly|every (\d+) sessions) at (.+)", text.strip())
    if not found or found[2] == "0":
        raise ValueError(
            f"when = {text!r}: use daily, weekly, monthly or every 5 sessions, "
            'and a time, such as "monthly at close+2h"'
        )
    how, count, at = found.groups()
    cal.resolve(at, cal._hours.index[-1])  # is it a time at all?
    if count:
        return daily(at, int(count))
    return {"daily": daily, "weekly": weekly, "monthly": monthly}[how](at)


def intraday(every: str, start: str = "open", end: str = "close") -> Schedule:
    step = pd.Timedelta(every)
    if step <= pd.Timedelta(0):
        raise ValueError("every must be positive")

    def times(cal: Calendar, session: pd.Timestamp) -> list[pd.Timestamp]:
        return list(
            pd.date_range(cal.resolve(start, session), cal.resolve(end, session), freq=step)
        )

    return Schedule(times, f"every {every} from {start} to {end}")
