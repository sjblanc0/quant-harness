"""Saved backtests: one folder for each, with its settings, numbers and trades."""

from __future__ import annotations

import json
import re
import shutil
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .backtest import Result
from .places import private
from .report import metrics

ABOUT = "run.json"


class Runs:
    """The backtests of a workspace."""

    def __init__(self, folder: Path, keep: int):
        self.folder, self.keep = folder, keep

    def save(self, name: str, result: Result, about: dict | None = None, note: str = "") -> str:
        """Keep a backtest under a name, and drop the oldest ones beyond ``keep``."""
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", name):
            raise ValueError(f"{name!r} cannot be a name: use letters, digits, '-' and '_'")
        now = pd.Timestamp.now("UTC")
        id = f"{name}-{now:%Y%m%dT%H%M%S}{now.microsecond // 1000:03}"
        while (self.folder / id).exists() or (self.folder / f".{id}").exists():
            id += "x"  # another one at the same moment
        draft = private(self.folder / f".{id}")  # seen by nobody until it is complete
        twice = result.stressed.get(2.0)
        returns = pd.DataFrame({"net": result.returns})
        for scale, series in result.stressed.items():
            returns[f"at_{scale:g}x"] = series
        returns.rename_axis("session").to_parquet(draft / "returns.parquet")
        result.equity.rename("equity").rename_axis("time").to_frame().to_parquet(
            draft / "equity.parquet"
        )
        result.trades.to_parquet(draft / "trades.parquet", index=False)
        result.weights.to_parquet(draft / "weights.parquet", index=False)
        result.events.to_parquet(draft / "events.parquet", index=False)
        told = {
            "id": id,
            "name": name,
            "note": note,
            "created": now.isoformat(),
            "start": str(result.returns.index[0].date()) if len(result.returns) else None,
            "end": str(result.returns.index[-1].date()) if len(result.returns) else None,
            "calendar": result.calendar,
            "per_year": result.per_year,
            "metrics": result.metrics
            | {
                "sharpe_2x": metrics(twice, result.per_year)["sharpe"]
                if twice is not None
                else None
            }
            | {"turnover": result.turnover},
            "fills": result.fills,
            "halted": result.halted,
            **(about or {}),
        }
        (draft / ABOUT).write_text(json.dumps(told, indent=1, default=str))
        draft.rename(self.folder / id)
        for old in self.list()[self.keep :]:
            shutil.rmtree(self.folder / old["id"])
        return id

    def list(self) -> list[dict]:
        """What each run says of itself, the newest first."""
        found = [_about(path) for path in self.folder.glob(f"[!.]*/{ABOUT}")]
        return sorted(found, key=lambda run: run["created"], reverse=True)

    def newest(self, name: str) -> dict | None:
        return next((run for run in self.list() if run["name"] == name), None)

    def about(self, id: str) -> dict:
        path = self.folder / id / ABOUT
        if Path(id).name != id or id.startswith(".") or not path.exists():
            raise KeyError(id)
        return _about(path)

    def table(self, id: str, name: str) -> pd.DataFrame:
        """returns, equity, trades, weights or events."""
        self.about(id)
        return _table(self.folder / id / f"{name}.parquet")


@lru_cache(maxsize=2000)  # a run never changes
def _about(path: Path) -> dict:
    return json.loads(path.read_text())


@lru_cache(maxsize=400)
def _table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)
