"""What a training script is given by the harness, and how it gives back a model."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._strata import Model, load

if TYPE_CHECKING:
    import pandas as pd


class Job:
    """One training. ``read`` gives the data of a pipe, and ``save`` hands over the new model."""

    def __init__(self, path: str | Path | None = None):
        """``path`` is that of a job.json, or its folder. The harness sets STRATA_JOB to it."""
        path = path or os.environ.get("STRATA_JOB")
        if not path:
            raise RuntimeError(
                "there is no job: `strata train` runs this script with one, or pass the folder "
                "that `strata train --inputs` made"
            )
        path = Path(path)
        self._folder = path if path.is_dir() else path.parent
        self.about: dict[str, Any] = json.loads((self._folder / "job.json").read_text())
        self.through: str = self.about["through"]  # the last day of data, for `build`
        self.symbols: list[str] = self.about["symbols"]
        self.options: dict[str, Any] = self.about["options"]  # the other keys of [refit]
        self.pipes: list[str] = list(self.about["pipes"])

    def files(self, pipe: str) -> list[Path]:
        """The Parquet files of a pipe, oldest first."""
        return sorted((self._folder / self.about["pipes"][pipe]["folder"]).glob("*.parquet"))

    def read(self, pipe: str, columns: list[str] | None = None) -> pd.DataFrame:
        """The data of a pipe by time and symbol. Needs pandas and pyarrow."""
        import pandas as pd

        names = self.about["pipes"][pipe]["columns"]
        columns = names if columns is None else columns
        if missing := sorted(set(columns) - set(names)):
            raise KeyError(f"pipe {pipe!r} has no {missing}, only {names}")
        parts = [pd.read_parquet(path, columns=columns) for path in self.files(pipe)]
        if not parts:
            return pd.DataFrame(columns=columns)
        rows = pd.concat(parts, ignore_index=True)
        by = [name for name in ("time", "symbol") if name in columns]
        return rows.sort_values(by, kind="stable", ignore_index=True) if by else rows

    def current(self) -> Model:
        """The model in charge."""
        return load(self._folder / self.about["current"])

    def save(self, model: Model) -> None:
        """Hand over the new model. Without this, the current one stays in charge."""
        model.save(self._folder / self.about["output"])


def job(path: str | Path | None = None) -> Job:
    """The training that the harness runs this script for."""
    return Job(path)
