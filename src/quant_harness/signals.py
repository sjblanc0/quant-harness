"""Trading a signal file: target weights computed somewhere else, by code this never sees.

A signal is one parquet file with the columns

    session        the trading day whose close the decision was made on, "YYYY-MM-DD"
    symbol         empty on a row that means "hold only cash"
    weight         fraction of equity, signed
    published_at   when the row was written, in UTC

and, under the schema metadata key ``signal``, JSON with ``schema_version``, ``name``,
``through`` (the last session that was computed, whether or not it changed anything) and
``universe`` (every symbol the signal may hold).

A session with no rows means "leave the positions alone".
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .data import StaleData
from .model import Context, Model
from .schedule import daily

SCHEMA_VERSION = 1
log = logging.getLogger("quant_harness")


@dataclass(frozen=True)
class SignalFile:
    name: str
    through: str
    universe: list[str]
    targets: dict[str, dict[str, float]]  # session -> weights; {} means cash
    sessions: list[str]

    @classmethod
    def read(cls, path: Path | str) -> SignalFile:
        table = pq.read_table(path)
        meta = json.loads((table.schema.metadata or {}).get(b"signal", b"{}"))
        if meta.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"{path} is not a version {SCHEMA_VERSION} signal file")
        rows = table.to_pandas()
        if not np.isfinite(rows["weight"]).all():
            raise ValueError(f"{path} has weights that are not finite")
        if rows.duplicated(["session", "symbol"]).any():
            raise ValueError(f"{path} repeats a symbol within a session")
        targets = {}
        for session, group in rows.groupby("session"):
            held = group[group["symbol"].fillna("") != ""]
            targets[session] = dict(zip(held["symbol"], held["weight"].astype(float), strict=True))
        if targets and max(targets) > meta["through"]:
            raise ValueError(f"{path} has decisions after {meta['through']}, where it should end")
        return cls(meta["name"], meta["through"], meta["universe"], targets, sorted(targets))


class Signal(Model):
    """Trade a signal file. Before each open, act on the newest decision not yet acted on.

    Waits for a file that is still being computed, and never trades one that is out of date.
    Symbols without a price are left out if together they are at most ``max_unpriced`` of equity.
    """

    when = daily(at="open-30m")
    window = "30D"

    def __init__(self, path: str, max_unpriced: float = 0.02):
        self.path, self.max_unpriced = Path(path), max_unpriced
        self._read: tuple[int, SignalFile] | None = None

    @property
    def signal(self) -> SignalFile:
        version = self.path.stat().st_mtime_ns
        if self._read is None or self._read[0] != version:
            self._read = version, SignalFile.read(self.path)
        return self._read[1]

    def ready(self, ctx: Context) -> None:
        needed = _last_session(ctx)
        if self.signal.through < needed:
            raise StaleData(f"{self.path.name} ends {self.signal.through}; waiting for {needed}")

    def decide(self, ctx: Context):
        self.ready(ctx)
        last, signal = _last_session(ctx), self.signal
        known = [s for s in signal.sessions if s <= last]
        if not known or ctx.state.get("session") == known[-1]:
            return None
        ctx.state["session"] = known[-1]
        weights = pd.Series(signal.targets[known[-1]], dtype=float)
        if weights.empty:
            return {}
        prices = ctx.history("close").ffill().iloc[-1].reindex(weights.index)
        unpriced = weights[prices.isna()]
        if unpriced.abs().sum() > self.max_unpriced:
            raise ValueError(f"no price for {unpriced.round(4).to_dict()}")
        if len(unpriced):
            log.warning("%s: no price for %s, left out", signal.name, sorted(unpriced.index))
        return weights.drop(unpriced.index)


def _last_session(ctx: Context) -> str:
    """The last session that has closed."""
    bars = ctx.history("close").index
    if ctx.now < ctx.closes_at:
        bars = bars[bars.normalize() < ctx.closes_at.normalize()]
    if bars.empty:
        raise StaleData("no finished session in the price history")
    return str(bars[-1].date())
