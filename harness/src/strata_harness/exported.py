"""Running models that another project exported as ``.sco`` files.

A deployment names a folder of versions, ``<last training day>.sco``. ``Versions`` picks one up
like any other refit, and ``Exported`` runs it on what the feeds deliver.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import StaleData
from .feeds import Held, Pipes
from .model import Context, Model
from .replay import Recording
from .schedule import Calendar, Schedule, daily, intraday

SUFFIX = ".sco"
SCRIPT = ".strata"  # what is compiled. Early versions gave this ending to compiled files too


def _strata():
    try:
        import strata
    except ImportError as missing:
        raise RuntimeError(
            "running a .sco model needs the strata package: install strata-harness[strata]"
        ) from missing
    return strata


class Versions:
    """A trainer that trains nothing: it picks up the newest file from a folder of versions.

    A backtest gets the version it would have had at the time, never one from its future. A single
    file works too, as the only version there is.
    """

    def __init__(self, path: Path | str, at: str = "open-45m"):
        self.path, self.when = Path(path), daily(at=at)

    def fit(self, ctx: Context) -> bytes:
        latest = str((ctx.closes_at - pd.Timedelta("1s")).date())  # a close can be at midnight
        done = ctx.now >= ctx.closes_at  # else that session is still going on
        return self.newest(lambda day: day < latest or (done and day == latest))[0]

    def newest(self, usable: Callable[[str], bool] = lambda day: True) -> tuple[bytes, Any]:
        """The newest usable version, as the file's bytes and as a model."""
        if self.path.suffix == SCRIPT and self.path.is_file():
            raise ValueError(_not_compiled(self.path))
        if self.path.suffix == SUFFIX:
            data, model = _read(self.path)
            if not usable(model.through):
                raise FileNotFoundError(f"{self.path} was trained on data up to {model.through}")
            return data, model
        found = [p for p in self._files() if usable(p.stem)]
        if not found:
            for path in self.path.glob(f"*{SCRIPT}"):
                raise ValueError(_not_compiled(path))
            raise FileNotFoundError(f"no {SUFFIX} model in {self.path} was ready by now")
        return _read_version(found[0])

    def newest_sound(self) -> Any:
        """The newest model that can be read at all, passing over damaged or misnamed files."""
        for path in self._files():
            try:
                return _read_version(path)[1]
            except (OSError, ValueError):
                continue
        return self.newest()[1]  # there is none: say what is wrong with the newest

    def _files(self) -> list[Path]:
        return sorted(self.path.glob(f"*{SUFFIX}"), reverse=True)


def _not_compiled(path: Path) -> str:
    """What to do with a file that ends in .strata where a compiled model belongs."""
    with path.open("rb") as file:
        compiled = file.read(7) == b"\x89STRATA"
    if compiled:
        return f"{path} is a compiled model: rename it to {path.with_suffix(SUFFIX).name}"
    return f"{path} is a script: run `strata compile` on it, and use the {SUFFIX} file"


def _read_version(path: Path) -> tuple[bytes, Any]:
    data, model = _read(path)
    if model.through != path.stem:
        raise ValueError(
            f"{path} was trained through {model.through}, so call it {model.through}{SUFFIX}"
        )
    return data, model


def _read(path: Path) -> tuple[bytes, Any]:
    data = path.read_bytes()
    try:
        return data, _strata().from_bytes(data)
    except ValueError as problem:
        raise ValueError(f"{path}: {problem}") from problem


@dataclass(frozen=True)
class Loaded:
    """One version, ready to run."""

    model: Any
    data: bytes  # the file it came from
    pipes: Pipes
    rules: dict[str, str]  # by pipe: its if_missing
    when: Schedule


class Exported(Model):
    """Runs whichever version is in charge. All it knows about the model comes from the file."""

    trainer: Any = None  # if it is trained here
    window = "10D"  # the bars only price the portfolio: the model's inputs come from its pipes

    def __init__(
        self, connect: Callable[[dict], Pipes], symbols: list[str], cal: Calendar, first: Any
    ):
        self.connect, self.symbols, self.cal = connect, set(symbols), cal
        self.when = read_schedule(first.decide)
        self.period: tuple[pd.Timestamp, pd.Timestamp] | None = None
        self._names: dict[tuple, tuple] = {}
        self._decided: dict[Any, tuple] = {}  # in a backtest, which decides everything twice
        self._pipes: dict[str, Pipes] = {}  # versions that need the same data share it

    def load(self, fitted: bytes) -> Loaded:
        model = _strata().from_bytes(fitted)
        if unknown := sorted(set(model.universe) - self.symbols):
            raise ValueError(
                f"the model through {model.through} trades symbols this deployment does not: "
                f"{unknown}; restart it to take them from the newest version"
            )
        about = json.loads(model.describe())
        pipes = about["recipe"]["pipes"]
        needs = json.dumps([pipes, about["plan"]["pipes"], about["universe"]], sort_keys=True)
        if needs not in self._pipes:
            self._pipes[needs] = self.connect(about)
        rules = {  # what the harness fills itself is never late
            name: "blank" if "from" in pipe else pipe.get("if_missing", "wait")
            for name, pipe in pipes.items()
        }
        return Loaded(model, fitted, self._pipes[needs], rules, read_schedule(model.decide))

    def schedule(self, fitted: Loaded | None) -> Schedule:
        return fitted.when if fitted else self.when

    def prepare(self, start: pd.Timestamp, end: pd.Timestamp) -> None:
        self.period, self._pipes, self._decided = (start, end), {}, {}
        if self.trainer:
            self.trainer.replaying = True

    def ready(self, ctx: Context) -> None:
        if ctx.fitted is None or self._flat(ctx):
            return
        pipes, rules = ctx.fitted.pipes, ctx.fitted.rules
        pipes.refresh(ctx.now)
        late = [n for n, share in _missing(pipes.view(ctx.now)).items() if share == 1]
        if late := [name for name in late if rules[name] == "wait"]:
            raise StaleData(f"nothing has arrived for {', '.join(late)}")

    def decide(self, ctx: Context) -> dict[str, float] | None:
        """What the model says, or said: without a look at the portfolio, higher costs change
        nothing about its decisions."""
        if not self.period or ctx.fitted.pipes.needs_portfolio:
            return self._decide(ctx)
        if ctx.now not in self._decided:
            weights = self._decide(ctx)
            memory = ctx.state.get("memory")
            symbols = () if weights is None else tuple(weights)
            symbols = self._names.setdefault(symbols, symbols)
            values = None if weights is None else np.fromiter(weights.values(), float)
            self._decided[ctx.now] = symbols, values, memory, ctx.note
            return weights
        symbols, values, ctx.state["memory"], ctx.note = self._decided[ctx.now]
        return None if values is None else dict(zip(symbols, values.tolist(), strict=True))

    def _decide(self, ctx: Context) -> dict[str, float] | None:
        if self._flat(ctx):
            ctx.note = f"flat from {ctx.fitted.model.flat_from}"
            return {}
        pipes, rules = ctx.fitted.pipes, ctx.fitted.rules
        if self.period and not pipes.loaded:
            pipes.load(*self.period)
        held = None
        if pipes.needs_portfolio:
            held = Held(ctx.weights, ctx.account.equity, ctx.account.cash)
        view, memory = pipes.view(ctx.now, held), ctx.state.get("memory")
        ctx.recording = Recording(ctx.fitted.data, view, memory)
        for name, share in _missing(view).items():
            rule = rules[name]
            if share and (rule == "skip_decision" or (share == 1 and rule != "blank")):
                some = "every symbol" if share == 1 else "some symbols"
                ctx.note = f"{name}: no data for {some}"
                return None
        weights, memory = ctx.fitted.model.step(view, memory)
        ctx.recording.weights = weights
        if not weights:  # which is not the same as a model that wants to hold nothing
            ctx.note = "no symbol has all of its data"
            return None
        if skipped := len(ctx.fitted.model.universe) - len(weights):
            ctx.note = f"{skipped} symbols skipped for lack of data"
        ctx.state["memory"] = memory  # the engine keeps it if the decision is carried out
        return weights

    def _flat(self, ctx: Context) -> bool:
        moment = ctx.fitted.model.flat_from
        if moment is None:
            return False
        opened = self.cal._hours["open"].searchsorted(ctx.now, side="right") - 1
        return ctx.now >= self.cal.resolve(moment, self.cal._hours.index[opened])


def _missing(view: dict[str, dict[str, np.ndarray]]) -> dict[str, float]:
    """By pipe: the share of its symbols without a value for the newest bar."""
    newest = {
        name: [table[-1] for field, table in fields.items() if field != "session"]
        for name, fields in view.items()
    }
    return {name: float(np.isnan(rows).any(axis=0).mean()) for name, rows in newest.items()}


def read_schedule(text: str) -> Schedule:
    """ "every 30m from open+6m to close-10m", "daily at close+5m" or "every 5 sessions at
    close+5m"; the compiler checked it."""
    if at := re.fullmatch(r"every (\d+) sessions at (\S+)", text):
        return daily(at=at[2], every=int(at[1]))
    if at := re.fullmatch(r"daily at (\S+)", text):
        return daily(at=at[1])
    every, start, end = re.fullmatch(r"every (\S+)(?: from (\S+))?(?: to (\S+))?", text).groups()
    return intraday(every, start or "open", end or "close")
