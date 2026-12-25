"""Collecting what the feeds deliver, at the pace of each, whatever the models do with it.

It runs beside trading and apart from it. A feed that several deployments use is asked once.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .archive import IRREGULAR, Archive, Dataset
from .config import ConfigError, Deployment, Workspace
from .data import bar_times
from .feeds import KNOWN, SYMBOL, TIME, fetch_rows, look_back
from .schedule import Calendar

log = logging.getLogger("strata_harness")
SETTLE = pd.Timedelta("30min")  # after a close, for the last bars to arrive
OVERLAP = 5  # sessions that are fetched again, to see what has changed since
ROWS = 2_000_000  # about how many to hold in memory at once
RETRY = pd.Timedelta("10min")


@dataclass
class Wanted:
    """One feed, and what all deployments together need of it."""

    about: dict
    feed: Any
    cal: Calendar
    symbols: list[str] = field(default_factory=list)
    back: pd.Timedelta = pd.Timedelta(0)  # how far an irregular one is looked back on
    users: list[str] = field(default_factory=list)


def wanted(deployments: list[Deployment], archive: Archive) -> dict[str, Wanted]:
    """What to collect, by the name of its dataset."""
    found: dict[str, Wanted] = {}
    for d in deployments:
        try:
            sources = d.sources()
        except ConfigError as problem:  # the deployment itself says so where it matters
            log.warning("%s: its data is not collected: %s", d.name, problem)
            continue
        for source in sources:
            name = archive.dataset(source.about).id
            w = found.setdefault(name, Wanted(source.about, source.feed, d.cal))
            w.symbols = sorted({*w.symbols, *source.symbols})
            if source.pipe["every"] == IRREGULAR:
                w.back = max(w.back, look_back(source.pipe, source.plan["bars"]))
            if d.name not in w.users:
                w.users.append(d.name)
    return found


class Collector:
    """Keeps the archive of a workspace up to date."""

    def __init__(self, ws: Workspace, deployments: list[Deployment]):
        options = ws.storage()
        self.archive, self.every = ws.archive(), options["every"]
        self.deployments, self.wanted = deployments, {}
        self._read_at: pd.Timestamp | None = None
        self._retry: dict[str, pd.Timestamp] = {}

    def run_due(self, now: pd.Timestamp) -> None:
        """Collect what is due. Trouble with one feed never keeps another from being collected."""
        if self._read_at is None or now - self._read_at >= pd.Timedelta("1h"):
            # A new version of a model may need other data.
            self.wanted, self._read_at = wanted(self.deployments, self.archive), now
        for name, w in self.wanted.items():
            data = self.archive.dataset(w.about)
            if now < self._retry.get(name, now) or not self._is_due(w, data, now):
                continue
            try:
                collect(w, data, now)
            except Exception as problem:
                log.warning("%s: cannot collect its data: %s", name, problem)
                self._retry[name] = now + RETRY
                data.note(problem=f"{type(problem).__name__}: {problem}")

    def _is_due(self, w: Wanted, data: Dataset, now: pd.Timestamp) -> bool:
        until = data.about.get("until")
        if until is None:
            return True
        if self.every != "session":
            return now - pd.Timestamp(until) >= pd.Timedelta(self.every)
        return pd.Timestamp(until) < w.cal.closes_before(now - SETTLE)


def collect(w: Wanted, data: Dataset, now: pd.Timestamp, since: pd.Timestamp | None = None) -> int:
    """Bring a dataset up to ``now``, and return how many rows were new or different.

    ``since`` fetches everything from then on, as far back as the feed can and the space allows.
    """
    until = data.about.get("until")
    if w.about["freq"] == IRREGULAR:
        start = now - w.back if since is None else since
        count = len(data.add(_rows(w, w.symbols, start, now, now)))
        data.archive.make_room()
    else:
        sessions = _sessions(w.cal, since or pd.Timestamp(until or now), now)
        if since is None:
            first = w.cal.index_of(sessions["open"].iloc[0])
            sessions = w.cal._hours.iloc[max(0, first - OVERLAP) : first + len(sessions)]
        count, changed = _collect_bars(w, data, w.symbols, sessions, now)
        if since is None and changed and (span := data.span):
            # Older values changed, as after a split. Then all that came before did as well.
            log.info("%s: fetching the history of %d symbols again", data.id, len(changed))
            count += _collect_bars(w, data, changed, _sessions(w.cal, span[0], now), now)[0]
    data.note(until=now.isoformat(), problem=None)
    return count


def _sessions(cal: Calendar, start: pd.Timestamp, now: pd.Timestamp) -> pd.DataFrame:
    """The sessions that ended after ``start``, until the one in progress; at least the latest."""
    last = cal.index_of(now)
    first = int(cal._hours["close"].searchsorted(start, side="right"))
    return cal._hours.iloc[min(first, last) : last + 1]


def _collect_bars(
    w: Wanted, data: Dataset, symbols: list[str], sessions: pd.DataFrame, now: pd.Timestamp
) -> tuple[int, list[str]]:
    """Rows saved, and the symbols whose values in the first of the sessions have changed.

    The newest come first: if there is not enough space, it is the oldest that are left out.
    """
    bars = 1
    if w.about["freq"] != "1D":
        length = (sessions["close"] - sessions["open"]).max()
        bars = int(np.ceil(length / pd.Timedelta(w.about["freq"])))
    size = max(1, ROWS // (bars * max(1, len(symbols))))
    count, changed = 0, []
    for last in range(len(sessions), 0, -size):
        part = sessions.iloc[max(0, last - size) : last]
        start, end = part["open"].iloc[0], min(part["close"].iloc[-1], now)
        fresh = data.add(_rows(w, symbols, start, end, now))
        count += len(fresh)
        first = fresh["time"] < sessions["close"].iloc[0]
        changed = sorted(set(fresh["symbol"][first & fresh["changed"]]))
        gone = data.archive.make_room()
        if any(month.parent == data.folder for month in gone) and last > size:
            log.info("%s: the space allows nothing older than %s", data.id, gone[-1].name)
            break
    return count, changed


def _rows(
    w: Wanted, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp, now: pd.Timestamp
) -> pd.DataFrame:
    """What the feed delivers, in the archive's own form, without anything unfinished."""
    freq = w.about["freq"]
    names = {f: f for f in w.feed.fields}
    rows = fetch_rows(w.feed, symbols, start, end, names, f"feed {w.about['use']!r}", some=True)
    time = pd.DatetimeIndex(rows[TIME])
    if freq == IRREGULAR:
        time = time.tz_localize("UTC") if time.tz is None else time.tz_convert("UTC")
        known = pd.DatetimeIndex(rows[KNOWN])
        keep = np.ones(len(rows), dtype=bool)
    else:
        time, ended, keep = bar_times(time, freq, w.cal)
        rows = rows[keep]
        known = pd.DatetimeIndex(ended)
        if KNOWN in rows:
            known = known.where(known > pd.DatetimeIndex(rows[KNOWN]), rows[KNOWN])
        keep = np.asarray((time >= start) & (ended <= end))
    out = pd.DataFrame({
        "time": time.as_unit("ns"),
        "symbol": rows[SYMBOL].astype(str).to_numpy(),
        "known_at": known.as_unit("ns"),
        "received_at": now.as_unit("ns"),
    })  # fmt: skip
    for name in names:
        if name in rows:
            out[name] = rows[name].to_numpy()
    return out[keep & np.asarray(known <= now)]
