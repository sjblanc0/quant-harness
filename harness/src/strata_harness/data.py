"""Market data: what a source must provide, and the point-in-time store built on it."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from pyarrow.dataset import dataset

from .schedule import Calendar
from .schedule import calendar as get_calendar

FIELDS = ("open", "high", "low", "close", "volume")


class StaleData(Exception):
    """The newest expected bar has not arrived yet."""


class Source(Protocol):
    """Where bars come from. Implement ``fetch`` and the harness does the rest."""

    freq: str  # "1D", or a bar length such as "5m"

    def fetch(self, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Adjusted bars with columns time, symbol, open, high, low, close, volume.

        ``time`` is the session date for daily bars and the bar's start for intraday bars.
        Bars that are still forming may be included; they are dropped.
        """
        ...


@dataclass(frozen=True)
class Bars:
    """Bars as one time-by-symbol frame per field, indexed by when each bar completed (UTC)."""

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    start: pd.DatetimeIndex

    @property
    def end(self) -> pd.DatetimeIndex:
        return self.close.index

    def _take(self, rows: slice) -> Bars:
        return Bars(*(getattr(self, f).iloc[rows] for f in FIELDS), start=self.start[rows])

    def between(self, after: pd.Timestamp, until: pd.Timestamp) -> Bars:
        """Bars that completed in (after, until]."""
        lo, hi = (self.end.searchsorted(t, side="right") for t in (after, until))
        return self._take(slice(lo, hi))

    @classmethod
    def build(cls, rows: pd.DataFrame, symbols: list[str], freq: str, cal: Calendar) -> Bars:
        """Shape a source's rows, giving every bar the exchange's own start and end."""
        wide = rows.pivot(index="time", columns="symbol", values=list(FIELDS)).sort_index()
        start, end, keep = bar_times(pd.DatetimeIndex(wide.index), freq, cal)
        wide = wide[keep]
        wide.index = end = pd.DatetimeIndex(end).as_unit("ns").rename("time")
        # Plain Python strings: pandas takes long to go through its own kind one by one.
        columns = pd.Index(symbols, dtype=object)
        return cls(
            *(wide[f].reindex(columns=columns).astype(float) for f in FIELDS),
            start=pd.DatetimeIndex(start).as_unit("ns"),
        )


def bar_times(
    time: pd.DatetimeIndex, freq: str, cal: Calendar
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex, np.ndarray]:
    """The exchange's own start and end of the bars labelled ``time``, and which to keep.

    Only bars of the regular session are kept; the other two hold just those.
    """
    hours = cal._hours
    if freq == "1D":
        if time.tz is not None:
            time = time.tz_convert(cal.tz).tz_localize(None)
        hours = hours.reindex(time.normalize())
        keep = hours["open"].notna().to_numpy()
        start, end = (pd.DatetimeIndex(hours[c][keep]) for c in ("open", "close"))
        return start, end, keep
    time = time.tz_localize("UTC") if time.tz is None else time.tz_convert("UTC")
    slot = hours["open"].searchsorted(time, side="right") - 1
    closes = pd.DatetimeIndex(hours["close"].iloc[np.maximum(slot, 0)])
    keep = (slot >= 0) & (time < closes)
    start, closes = time[keep], closes[keep]
    end = start + pd.Timedelta(freq)
    return start, end.where(end < closes, closes), keep


class Market:
    """The bars and tables one deployment sees, always cut off at a given moment."""

    def __init__(
        self,
        source: Source,
        symbols: list[str],
        cal: Calendar,
        window: str = "400D",
        tables: Mapping[str, Callable[[], pd.DataFrame]] | None = None,
    ):
        self.source, self.symbols, self.cal = source, symbols, cal
        self.window = pd.Timedelta(window)
        self._loaders = tables or {}
        self.tables: dict[str, pd.DataFrame] = {}
        self.bars: Bars | None = None

    def load(self, start: pd.Timestamp, end: pd.Timestamp) -> None:
        """Fetch everything decisions in [start, end] can look back on."""
        self.load_tables()
        rows = self.source.fetch(self.symbols, start - self.window, end)
        bars = Bars.build(rows, self.symbols, self.source.freq, self.cal)
        self.bars = bars.between(pd.Timestamp.min.tz_localize("UTC"), end)
        if self.bars.end.empty:
            raise StaleData(f"no bars for {self.symbols} up to {end}")

    def load_tables(self) -> None:
        self.tables = {name: _check_table(name, read()) for name, read in self._loaders.items()}

    def view(self, now: pd.Timestamp) -> Bars:
        """Completed bars inside the window: the same in a backtest as in production."""
        return self.bars.between(now - self.window, now)

    def expected(self, now: pd.Timestamp) -> pd.Timestamp:
        """When the newest bar that should exist by ``now`` completed."""
        hours = self.cal.between(now - pd.Timedelta("14D"), now)
        hours = hours[hours["open"] < now]
        opened, closed = hours.iloc[-1]
        if self.source.freq != "1D":
            step = pd.Timedelta(self.source.freq)
            if now >= closed:
                return closed
            if now >= opened + step:
                return opened + (now - opened) // step * step
        elif now >= closed:
            return closed
        return hours.iloc[-2]["close"]

    def forming(self, at: pd.Timestamp) -> bool:
        """Whether a bar is half finished at this moment."""
        hours = self.cal._hours
        i = hours["open"].searchsorted(at) - 1  # the last session that opened before it
        if i < 0 or at >= hours["close"].iat[i]:
            return False
        if self.source.freq == "1D":
            return True
        return (at - hours["open"].iat[i]) % pd.Timedelta(self.source.freq) != pd.Timedelta(0)

    def require_fresh(self, now: pd.Timestamp) -> None:
        latest = self.bars.end[self.bars.end <= now]
        if latest.empty or latest[-1] < self.expected(now):
            have = latest[-1] if len(latest) else "nothing"
            raise StaleData(f"waiting for the bar ending {self.expected(now)}; have {have}")


def _check_table(name: str, table: pd.DataFrame) -> pd.DataFrame:
    index = table.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError(f"table {name!r} needs a timezone-aware index of when rows became known")
    return table.sort_index()


class Parquet:
    """Rows from a parquet file, or a folder of them, with the columns of ``Source.fetch``.

    As a feed it can hold any fields. Without a symbol column it is one series for the market.
    """

    def __init__(self, path: str, freq: str = "1D"):
        self.path, self.freq = Path(path).expanduser(), freq

    @cached_property
    def _columns(self) -> list[str]:
        return dataset(self.path).schema.names

    @property
    def fields(self) -> tuple[str, ...]:
        return tuple(c for c in self._columns if c not in ("time", "symbol", "known_at"))

    @property
    def per(self) -> str:
        return "symbol" if "symbol" in self._columns else "market"

    def fetch(self, symbols, start, end):
        filters = [("symbol", "in", symbols)] if self.per == "symbol" else None
        rows = pd.read_parquet(self.path, filters=filters)
        time = pd.to_datetime(rows["time"])
        if self.freq == "1D" and time.dt.tz is None:
            start, end = (t.tz_localize(None).normalize() for t in (start, end))
        elif time.dt.tz is None:
            time = time.dt.tz_localize("UTC")
        return rows.assign(time=time)[(time >= start) & (time <= end)]


class Synthetic:
    """Made-up prices for demos and tests. A bar is always the same, whenever it is asked for.

    They contain smooth waves that models can learn, so good results on them mean nothing.
    """

    fields = (*FIELDS, "bid", "ask")

    def __init__(self, freq: str = "1D", seed: int = 0, calendar: str = "XNYS"):
        self.freq, self.seed = freq, seed
        self.cal = get_calendar(calendar)

    def fetch(self, symbols, start, end):
        hours = self.cal.between(start, end)
        if self.freq == "1D":
            time, step = hours.index, 86_400
        else:
            step = int(pd.Timedelta(self.freq).total_seconds())
            spans = [
                pd.date_range(o, c, freq=pd.Timedelta(self.freq), inclusive="left")
                for o, c in hours.itertuples(index=False)
            ]
            time = spans[0].append(spans[1:]) if spans else pd.DatetimeIndex([], tz="UTC")
            time = time[time <= end]
        k = np.asarray(time.as_unit("s").asi8 // step, dtype=np.int64)
        return pd.concat([self._bars(s, time, k) for s in symbols], ignore_index=True)

    def _bars(self, symbol: str, time: pd.DatetimeIndex, k: np.ndarray) -> pd.DataFrame:
        code = self.seed * 1_000_003 + sum(ord(c) * 131**i for i, c in enumerate(symbol)) % 999_983
        rng = np.random.default_rng(code)
        periods, phases = rng.uniform(15, 900, 8), rng.uniform(0, 2 * np.pi, 8)
        sizes = 0.004 * np.sqrt(periods / 15)

        def level(j):
            waves = np.sin(2 * np.pi * j[:, None] / periods + phases) @ sizes
            return 100 * np.exp(waves + 0.003 * _noise(j, code))

        open_, close = level(k), level(k + 1)
        spread = 1 + 0.002 * np.abs(_noise(k, code + 1))
        half = 1e-4 * (1 + np.abs(_noise(k, code + 3)))  # of the bid-ask spread
        return pd.DataFrame(
            {
                "time": time,
                "symbol": symbol,
                "open": open_,
                "high": np.maximum(open_, close) * spread,
                "low": np.minimum(open_, close) / spread,
                "close": close,
                "volume": np.round(1e6 * np.exp(0.3 * _noise(k, code + 2))),
                "bid": close * (1 - half),
                "ask": close * (1 + half),
            }
        )


def _noise(k: np.ndarray, seed: int) -> np.ndarray:
    """Roughly normal numbers that depend only on (k, seed)."""
    x = (k.astype(np.uint64) + np.uint64(seed)) * np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    u = ((x ^ (x >> np.uint64(31))) >> np.uint64(11)).astype(float) / 2**53
    u = np.clip(u, 1e-9, 1 - 1e-9)
    return np.log(u / (1 - u)) / 1.8
