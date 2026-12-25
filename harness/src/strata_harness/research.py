"""Backtests from Python, for research: a compiled model and DataFrames, without a deployment."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from . import places
from .backtest import Result, backtest
from .broker import Costs
from .config import Workspace
from .data import FIELDS, Market
from .engine import Limits
from .execution import Execution
from .exported import SUFFIX, Exported, _strata
from .feeds import IRREGULAR, Connection, FeedError, Pipes
from .model import Context, NoNewModel
from .schedule import calendar as get_calendar
from .schedule import daily


class Frame:
    """A DataFrame as a feed, with the columns that `Feed.fetch` returns."""

    def __init__(self, rows: pd.DataFrame, freq: str):
        self.rows, self.freq = rows, freq
        self.fields = tuple(c for c in rows.columns if c not in ("time", "symbol", "known_at"))
        self.per = "symbol" if "symbol" in rows else "market"

    def fetch(self, symbols, start, end):
        time = pd.to_datetime(self.rows["time"])
        if time.dt.tz is None:
            start, end = (t.tz_convert("UTC").tz_localize(None) for t in (start, end))
            if self.freq == "1D":
                start = start.normalize()
        elif self.freq == "1D":
            start = start.normalize()
        return self.rows[(time >= start) & (time <= end)]


class _Given:
    """Trains nothing: each model takes over after the last day it was trained on."""

    def __init__(self, models: Sequence[Any]):
        self.models = sorted(models, key=lambda m: m.through)
        self.when = daily(at="open-45m")

    def fit(self, ctx: Context) -> bytes:
        latest = str((ctx.closes_at - pd.Timedelta("1s")).date())
        done = ctx.now >= ctx.closes_at
        if len(self.models) == 1:
            found = self.models
        else:
            found = [m for m in self.models if m.through < latest or (done and m.through == latest)]
        if not found:
            raise FileNotFoundError(
                f"the first model was trained through {self.models[0].through}: start after that"
            )
        if ctx.fitted and ctx.fitted.data == (data := bytes(found[-1].to_bytes())):
            raise NoNewModel
        return bytes(found[-1].to_bytes()) if not ctx.fitted else data


def simulate(
    model: Any,
    data: Mapping[str, Any],
    start: str,
    end: str,
    *,
    prices: Any = None,
    calendar: str = "XNYS",
    cash: float = 100_000.0,
    costs: Costs | None = None,
    limits: Limits | None = None,
    execution: Mapping[str, Any] | None = None,
    warm_up: str | None = None,
    stress: tuple[float, ...] = (2.0,),
    progress: Callable[[float], None] | None = None,
) -> Result:
    """Backtest a compiled model on data of your own, exactly as a deployment would.

    ``model`` is a ``strata.Model`` or the path of one. A list of models trained through
    different days is a walk-forward test: each is used from the session after its last day. A
    single model is used throughout, so ``start`` should be after the data it was trained on.

    ``data`` has a DataFrame for each pipe, with the columns time, symbol and the fields, and
    known_at for irregular pipes. A feed works too. Orders fill at the opens of ``prices``, a
    DataFrame with open and close. By default that is the data of a pipe with both.
    ``execution`` has the settings of [execution], such as ``{"use": "close"}``.
    """
    models = [_model(m) for m in (model if isinstance(model, (list, tuple)) else [model])]
    cal = get_calendar(calendar)
    pipes = json.loads(models[-1].describe())["recipe"]["pipes"]
    feeds = {
        name: Frame(given, pipes[name]["every"]) if _is_frame(given) and name in pipes else given
        for name, given in data.items()
    }

    def connect(about: dict) -> Pipes:
        return Pipes(about, {name: Connection(feed) for name, feed in feeds.items()}, cal)

    if prices is None:
        prices = next((f for f in feeds.values() if _has_prices(f)), None)
        if prices is None:
            raise FeedError("no pipe has open and close: pass prices to fill orders at")
    elif _is_frame(prices):
        prices = Frame(prices, _freq(prices))
    symbols = sorted({symbol for m in models for symbol in m.universe})
    runner = Exported(connect, symbols, cal, models[-1])
    given = _Given(models)
    runner.fit, runner.refit = given.fit, given.when
    market = Market(_Filled(prices), symbols, cal, runner.window)
    return backtest(
        runner, market, start, end, cash, costs, limits or Limits(max_gross=float("inf")),
        stress=stress, warm_up=warm_up, progress=progress,
        execution=Execution.read(dict(execution or {})),
    )  # fmt: skip


def save_backtest(
    result: Result, name: str, *, note: str = "", workspace: Path | str | None = None
) -> str:
    """Save a backtest where the dashboard shows it, and return its id.

    ``workspace`` is found like that of the ``strata`` command if it is not given.
    """
    root = places.find(Path(workspace) if workspace else None)
    return Workspace(root).runs().save(name, result, {"model": "from Python"}, note)


class _Filled:
    """Prices with every field of a bar, since orders need only opens and closes."""

    def __init__(self, feed: Any):
        self.feed, self.freq = feed, feed.freq

    def fetch(self, symbols, start, end):
        rows = self.feed.fetch(symbols, start, end)
        rows = rows[rows["symbol"].isin(symbols)]
        gaps = {name: float("nan") for name in FIELDS if name not in rows}
        return rows.assign(**gaps) if gaps else rows


def _is_frame(given: Any) -> bool:
    return isinstance(given, pd.DataFrame)


def _has_prices(feed: Any) -> bool:
    regular = getattr(feed, "freq", IRREGULAR) != IRREGULAR
    return regular and {"open", "close"} <= set(getattr(feed, "fields", ()))


def _freq(rows: pd.DataFrame) -> str:
    time = pd.to_datetime(rows["time"])
    if time.dt.tz is None and (time == time.dt.normalize()).all():
        return "1D"
    step = pd.Series(time.unique()).sort_values().diff().min()
    return "1D" if step >= pd.Timedelta("20h") else f"{int(step.total_seconds())}s"


def _model(given: Any) -> Any:
    if isinstance(given, (str, Path)):
        if Path(given).suffix != SUFFIX:
            raise ValueError(f"{given} is not a {SUFFIX} file")
        return _strata().load(given)
    return given
