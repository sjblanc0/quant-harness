"""Training Strata models: a command of the user's own gets the collected data and leaves a model.

The harness knows when to train, which data to hand over and how to check the result. What happens
in between is not its business: the command can be written in any language.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import math
import os
import shlex
import shutil
import signal
import subprocess
from contextlib import suppress
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import pandas as pd
import pyarrow.parquet as pq

from .collector import collect, wanted
from .errors import ConfigError
from .exported import SUFFIX, Versions, _strata
from .model import Context, NoNewModel
from .places import private
from .schedule import refit_schedule

if TYPE_CHECKING:
    from .config import Deployment

log = logging.getLogger("strata_harness")
ROWS = 4_000_000  # about how many to hold in memory at once
SECRETS = ("ALPACA_LIVE_KEY", "ALPACA_LIVE_SECRET")  # of no use for training
_running: set[subprocess.Popen] = set()


@atexit.register
def _stop_all() -> None:
    for child in list(_running):
        _stop(child)


def _stop(child: subprocess.Popen) -> None:
    with suppress(ProcessLookupError, PermissionError):  # macOS says the latter of a zombie
        os.killpg(child.pid, signal.SIGKILL)  # with everything it has started
    child.wait()


class Trainer:
    """Runs a command to get a new model, and otherwise picks up new files like `Versions`."""

    replaying = False  # in a backtest: only the past counts, and nothing is remembered

    def __init__(
        self,
        deployment: Deployment,
        path: Path,
        run: str | list[str],
        when: str,
        at: str = "open-45m",
        history: str | None = None,
        timeout: str = "12h",
        **options: Any,
    ):
        self.deployment, self.files, self.options = deployment, Versions(path, at), options
        self.command = shlex.split(run) if isinstance(run, str) else [str(part) for part in run]
        try:
            self.schedule = refit_schedule(when, deployment.cal)
            self.history = pd.Timedelta(history) if history else None
            self.timeout = pd.Timedelta(timeout).total_seconds()
        except ValueError as problem:
            raise ConfigError(f"[refit] {problem}") from problem
        if not self.command:
            raise ConfigError("[refit] run: give the command that trains the model")
        if not deployment.workspace.storage()["collect"]:
            raise ConfigError("[refit] run needs collected data, but collect is off in config.toml")
        self.when = self.files.when | self.schedule

    def fit(self, ctx: Context) -> bytes:
        found = self._new_file(ctx)
        if found is not None:
            return found
        if self._is_only_a_check(ctx.now):
            raise NoNewModel("no new file")
        return self.train(ctx.now, ctx.fitted.data if ctx.fitted else None)

    def _new_file(self, ctx: Context) -> bytes | None:
        """The model's file, at first and whenever somebody has put another one in place."""
        try:
            data = self.files.fit(ctx)
        except (OSError, ValueError) as problem:
            if self.replaying:  # it was trained later than this
                return None
            if ctx.fitted is None:
                raise
            log.warning("%s: %s", self.deployment.key, problem)
            return None
        if self.replaying:
            return data if ctx.fitted is None else None
        note = self._folder() / f"{self.deployment.key}.json"
        code = hashlib.sha256(data).hexdigest()
        known = json.loads(note.read_text())["file"] if note.exists() else None
        if ctx.fitted is not None and code == known:
            return None
        note.write_text(json.dumps({"file": code}))
        return data

    def _is_only_a_check(self, now: pd.Timestamp) -> bool:
        def is_due(schedule) -> bool:
            return bool(schedule.between(self.deployment.cal, now - pd.Timedelta("1us"), now))

        return is_due(self.files.when) and not is_due(self.schedule)

    def _folder(self) -> Path:
        """Beside the collected data, because the inputs of a training can be as large."""
        return private(self.deployment.workspace.archive().folder.parent / "training")

    def train(self, now: pd.Timestamp, current: bytes | None, show: bool = False) -> bytes:
        """Run the command on what was known at ``now``, and return the model it leaves.

        What the command prints goes to its log file, or with ``show`` to the terminal.
        """
        home = self._folder()
        for left in home.glob("job-*"):  # by a process that was killed
            if not _is_alive(int(left.name.split("-")[1])):
                shutil.rmtree(left, ignore_errors=True)
        folder = home / f"job-{os.getpid()}-{self.deployment.key}-{now:%Y%m%dT%H%M%S}"
        path = home / f"{self.deployment.key}.log"
        try:
            about = self.prepare(folder, now, current)
            if show:
                self._run(folder, None)
            else:
                with open(path, "w") as sink:
                    self._run(folder, sink, path)
            return self._check(folder / about["output"], about["through"])
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def prepare(self, folder: Path, now: pd.Timestamp, current: bytes | None = None) -> dict:
        """Write everything a training is given to a folder, and return its job.json."""
        d = self.deployment
        archive = d.workspace.archive()
        if not self.replaying:
            self._collect(archive, now)
        private(folder)
        current = current or self.files.newest()[0]
        (folder / f"current{SUFFIX}").write_bytes(current)
        closed = d.cal._hours["close"].searchsorted(now, side="right") - 1
        sources = d.sources()
        pipes = {}
        for source in sources:
            data = archive.dataset(source.about)
            where = private(folder / "inputs" / source.name)
            names = {theirs: ours for ours, theirs in source.names.items()}
            columns = self._write(data, where, source.symbols, names, now)
            if not columns:
                raise FileNotFoundError(f"no data was collected yet for pipe {source.name!r}")
            pipes[source.name] = {
                "folder": f"inputs/{source.name}", "every": source.about["freq"],
                "per": source.about["per"], "columns": columns,
            }  # fmt: skip
        about = {
            "version": 1,
            "deployment": d.name,
            "now": now.isoformat(),
            "through": str(d.cal._hours.index[closed].date()),
            "calendar": d.calendar,
            "symbols": json.loads(_strata().from_bytes(current).describe())["universe"],
            "pipes": pipes,
            "options": self.options,
            "current": f"current{SUFFIX}",
            "output": f"new{SUFFIX}",
        }
        (folder / "job.json").write_text(json.dumps(about, indent=1, default=str))
        return about

    def _collect(self, archive, now: pd.Timestamp) -> None:
        """The latest session belongs to the training, even if the collector was not there yet."""
        for w in wanted([self.deployment], archive).values():
            data = archive.dataset(w.about)
            try:
                collect(w, data, now)
            except Exception as problem:
                until = data.about.get("until")
                if not until or pd.Timestamp(until) < self.deployment.cal.closes_before(now):
                    raise
                log.warning("%s: training on data up to %s: %s", data.id, until, problem)

    def _write(self, data, folder: Path, symbols, names: dict, now: pd.Timestamp) -> list[str]:
        """One pipe's data as it was known, with its own names. Returns the columns."""
        first = now - self.history if self.history else None
        columns: list[str] = []
        for month in sorted({path.parent.name for path in data.files(first, now)}):
            start = pd.Timestamp(month, tz="UTC")
            end = start + pd.offsets.MonthBegin(1)
            files = [path for path in data.files(start, start)]
            count = sum(pq.read_metadata(path).num_rows for path in files)
            edges = pd.date_range(start, end, periods=math.ceil(count / ROWS) + 1)
            for i, (low, high) in enumerate(zip(edges, edges[1:], strict=False)):
                low = max(low, first) if first is not None else low
                rows = data.read(
                    low, high - pd.Timedelta("1ns"), None if data.per == "market" else symbols
                )
                rows = rows[rows["known_at"] <= now].drop(columns="received_at")
                if data.per == "market":
                    rows = rows.drop(columns="symbol")
                rows = rows.rename(columns=names)
                if len(rows):
                    columns += [name for name in rows.columns if name not in columns]
                    rows.to_parquet(folder / f"{month}-{i}.parquet", index=False)
        return columns

    def _run(self, folder: Path, out: IO | None, path: Path | None = None) -> None:
        env = {name: value for name, value in os.environ.items() if name not in SECRETS}
        env["STRATA_JOB"] = str(folder / "job.json")
        child = subprocess.Popen(
            self.command,
            cwd=self.deployment.root, env=env, start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
        )  # fmt: skip
        _running.add(child)
        try:
            with suppress(OSError):  # it may have ended already
                os.setpriority(os.PRIO_PGRP, child.pid, 10)  # trading comes first
            code = child.wait(self.timeout)
        except subprocess.TimeoutExpired as problem:
            hours = f"{self.timeout / 3600:g} hours"
            raise RuntimeError(f"the training was stopped after {hours}") from problem
        finally:
            _stop(child)
            _running.discard(child)
        if code:
            said = path.read_text(errors="replace").strip().splitlines() if path else []
            raise RuntimeError(
                f"{self.command[0]} failed with code {code}"
                + (f": {said[-1][:300]} (see {path})" if said else "")
            )

    def _check(self, path: Path, through: str) -> bytes:
        if not path.exists():
            raise NoNewModel("the training left no new model")
        data = path.read_bytes()
        model = _strata().from_bytes(data)
        if model.through > through:
            raise ValueError(
                f"the new model says it was trained through {model.through}, "
                f"but the data ends on {through}"
            )
        return data


def _is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True
