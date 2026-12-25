"""A deployment: one TOML file naming a model, its data, its broker and its limits."""

from __future__ import annotations

import importlib
import json
import logging
import re
import sys
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from . import installed, places, settings
from .archive import Archive, read_size
from .backtest import remember
from .broker import Broker, Costs, SimBroker
from .data import Market, Parquet, StaleData, Synthetic
from .engine import Engine, Limits
from .errors import ConfigError
from .execution import Execution
from .exported import SUFFIX, Exported, Versions
from .feeds import IRREGULAR, Connection, FeedError, Pipes, misfits
from .model import Model
from .notify import Notice, Notifications, silent
from .runs import Runs
from .schedule import Calendar, calendar
from .store import Store

if TYPE_CHECKING:
    from .training import Trainer

log = logging.getLogger("strata_harness")
MODES = ("paper", "live")
BUILT_IN = ("synthetic", "parquet", "alpaca", "alpaca-quotes")


def load_object(path: str) -> Any:
    """Import "package.module:Name"."""
    module, _, name = path.partition(":")
    if not name:
        raise ConfigError(f"{path!r} should look like 'package.module:Name'")
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as problem:
        raise ConfigError(f"cannot load {path!r}: {problem}") from problem


@dataclass(frozen=True)
class FeedInUse:
    """A feed that a deployment connects to a pipe."""

    name: str  # of the pipe
    about: dict  # what tells it apart from other feeds
    feed: Any
    pipe: dict
    plan: dict
    symbols: list[str]
    names: Mapping[str, str]  # by field of the pipe: the feed's name for it, if it differs


@dataclass
class Deployment:
    name: str
    model: str  # "module:Class", an installed model, or a path: a .strata file or folder of them
    symbols: list[str]  # in the file: a list, or the path of a text file
    mode: str = "paper"
    calendar: str = "XNYS"
    cash: float = 100_000.0  # starting cash of the simulated broker
    grace: str = "10m"  # a decision later than this is skipped rather than traded
    params: dict = field(default_factory=dict)
    data: dict = field(default_factory=lambda: {"use": "synthetic"})
    feeds: dict = field(default_factory=dict)  # one for each pipe of a Strata model
    broker: dict = field(default_factory=lambda: {"use": "sim"})
    costs: dict = field(default_factory=dict)
    limits: dict = field(default_factory=dict)
    execution: dict = field(default_factory=dict)  # how orders are placed
    tables: dict = field(default_factory=dict)
    refit: dict = field(default_factory=dict)  # keep, and optionally use: a trainer
    warm_up: str | None = None  # how long to run over the past first, for a model that remembers
    record: int = 200  # how many decisions of a Strata model to keep for `strata replay`
    root: Path = Path(".")
    collected: bool = False  # not in the file: use the collected data instead of the feeds

    @classmethod
    def read(cls, path: Path, defaults: dict | None = None) -> Deployment:
        try:
            raw = tomllib.loads(path.read_text())
        except (OSError, tomllib.TOMLDecodeError) as problem:
            raise ConfigError(f"{path}: {problem}") from problem
        known = {f.name for f in fields(cls)} - {"root", "collected"}
        if unknown := sorted(set(raw) - known):
            raise ConfigError(f"{path}: unknown settings {unknown}")
        folder = path.resolve().parent
        root = folder.parent if folder.name == "deployments" else folder
        if defaults is None:
            defaults = settings.read(root)["defaults"]
        raw = settings.merge(defaults, raw)
        exported, unreadable = not _is_class(raw.get("model", ":")), False
        if exported and "symbols" not in raw:
            try:
                raw["symbols"] = _sound(_model_path(raw["model"], root)).universe
            except ConfigError:  # it cannot start, but can still be looked at and halted
                unreadable, raw["symbols"] = True, []
        if missing := sorted({"model", "symbols"} - set(raw)):
            raise ConfigError(f"{path}: missing {missing}")
        if isinstance(raw["symbols"], str):
            raw["symbols"] = _read_symbols(root / Path(raw["symbols"]).expanduser())
        self = cls(**{"name": path.stem, **raw}, root=root)
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", self.name):
            raise ConfigError(f"{path}: name may only use letters, digits, '-' and '_'")
        if self.feeds and not exported:
            raise ConfigError(f"{path}: [feeds] are for {SUFFIX} models; others use [data]")
        Execution.read(self.execution)
        if self.mode not in MODES:
            raise ConfigError(f"{path}: mode must be 'paper' or 'live'")
        try:
            long = self.warm_up is None or pd.Timedelta(self.warm_up) > pd.Timedelta(0)
        except ValueError:
            long = False
        if not long:
            raise ConfigError(f'{path}: warm_up must be a time such as "250D"')
        if type(self.record) is not int or self.record < 0:
            raise ConfigError(f"{path}: record must be a number of decisions, or 0")
        if not (self.symbols or unreadable) or len(set(self.symbols)) != len(self.symbols):
            raise ConfigError(f"{path}: symbols must be a list without repeats")
        return self

    @property
    def key(self) -> str:
        """Paper and live records of the same model never mix."""
        return f"{self.name}@{self.mode}"

    @property
    def cal(self) -> Calendar:
        return calendar(self.calendar)

    @property
    def workspace(self) -> Workspace:
        return Workspace(self.root)

    def _load(self, path: str) -> Any:
        """Import something of yours: from the workspace, or an installed package."""
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        return load_object(path)

    def build_model(self) -> Model:
        options = self._paths(self.refit)
        options.pop("keep", None)
        name, use = self.model, options.pop("use", None)
        if not _is_class(self.model):
            if use:
                raise ConfigError(
                    f"[refit] use is for Python models; to train {SUFFIX} files, "
                    'give a command: run = "python train.py"'
                )
            if self.params:
                raise ConfigError(f"[params] are for Python models: a {SUFFIX} file has its own")
            path = _model_path(self.model, self.root)
            connect = partial(self.build_pipes, made={})
            model = Exported(connect, self.symbols, self.cal, _sound(path))
            trainer = self.build_trainer() or _make(partial(Versions, path), options, "refit")
            if "run" in options:
                model.trainer = trainer
            model.fit, model.refit = trainer.fit, trainer.when
            return model
        if "run" in options:
            raise ConfigError(f"[refit] run is for {SUFFIX} models; use a trainer or fit() instead")
        model = _make(self._load(name), self._paths(self.params), "params")
        if not isinstance(model, Model):
            raise ConfigError(f"{name} is not a strata_harness.Model")
        if use:
            trainer = _make(self._load(use), options, "refit")
            model.fit = trainer.fit
            model.refit = getattr(trainer, "when", None) or model.refit
            if model.refit is None:
                raise ConfigError(f"{use} needs a `when`: the model has no refit schedule")
        elif options:
            raise ConfigError(f"[refit] {sorted(options)} need a trainer: use = 'module:Name'")
        return model

    def build_trainer(self) -> Trainer | None:
        """What trains a Strata model, if [refit] has a command for it."""
        from .training import Trainer

        options = {k: v for k, v in self.refit.items() if k != "keep"}
        if _is_class(self.model) or "run" not in options:
            return None
        if "when" not in options:
            raise ConfigError('[refit] run needs a schedule, such as when = "monthly at close+2h"')
        path = _model_path(self.model, self.root)
        return _make(partial(Trainer, self, path), options, "refit")

    def build_market(self, window: str) -> Market:
        source = self._collected(self.data, self._connect(self.data, "data"), needed=False)
        tables = {name: self._table(options) for name, options in self.tables.items()}
        return Market(source, self.symbols, self.cal, window, tables)

    def build_pipes(self, model: dict, made: dict | None = None) -> Pipes:
        """Connect [feeds] to a Strata model's pipes. ``model`` is its description.

        A pipe without a feed uses [data] if that fits. ``made`` keeps feeds, to share them.
        """
        connections = self._connections(model, {} if made is None else made)
        try:
            return Pipes(model, {n: c for n, (c, _) in connections.items()}, self.cal)
        except FeedError as problem:
            raise ConfigError(f"{self.name}: {problem}") from problem

    def sources(self) -> list[FeedInUse]:
        """The feeds of the newest model, with their settings. Python models have none."""
        if _is_class(self.model):
            return []
        about = json.loads(_sound(_model_path(self.model, self.root)).describe())
        plans, found = about["plan"]["pipes"], []
        for name, (connection, options) in self._connections(about, {}).items():
            pipe, feed = about["recipe"]["pipes"].get(name), connection.feed
            if pipe is None or misfits(pipe, connection):
                raise ConfigError(f"[feeds.{name}] does not fit the model")
            which, symbols = self._identity(options, feed), about["universe"]
            found.append(FeedInUse(name, which, feed, pipe, plans[name], symbols, connection.names))
        return found

    def _identity(self, options: dict, feed: Any) -> dict:
        """What tells a feed apart from others: collected data belongs to exactly one."""
        options = self._paths(options)
        return {
            "use": options.pop("use"), "options": options, "freq": feed.freq,
            "calendar": self.calendar, "per": getattr(feed, "per", "symbol"),
        }  # fmt: skip

    def _collected(self, options: dict, feed: Any, needed: bool = True) -> Any:
        """The collected data of a feed, if this deployment is to use that."""
        if not self.collected:
            return feed
        data = self.workspace.archive().dataset(self._identity(options, feed))
        if data.files():
            return data
        if needed:
            raise ConfigError(f"nothing was collected from {options['use']}: see strata collect")
        return feed

    def _connections(self, model: dict, made: dict) -> dict[str, tuple[Connection, dict]]:
        """By pipe: its feed, and the settings that made it."""
        known = model["recipe"]["pipes"]

        def connect(options: dict, table: str) -> Any:
            key = table, options.get("freq")
            if key not in made:
                made[key] = self._collected(options, self._connect(options, table))
            return made[key]

        connections = {}
        for name, pipe in known.items():
            if name not in self.feeds and "from" not in pipe:
                options = dict(self.data)
                if options.get("use") in ("synthetic", "alpaca") and pipe["every"] != IRREGULAR:
                    options["freq"] = pipe["every"]
                connection = Connection(connect(options, "data"))
                if not misfits(pipe, connection):
                    connections[name] = connection, options
        for name, options in self.feeds.items():
            options = dict(options)
            names = options.pop("fields", {})
            if not isinstance(names, dict):
                raise ConfigError(f"[feeds.{name}] fields: use {{ pipe_field = 'feed_field' }}")
            if options.get("use") in BUILT_IN and name in known:
                options.setdefault("freq", known[name]["every"])
            connections[name] = Connection(connect(options, f"feeds.{name}"), names), options
        return connections

    def _connect(self, options: dict, table: str) -> Any:
        """The source of bars or the feed that ``use`` names."""
        options = self._paths(options)
        use = options.pop("use", None)
        if use == "synthetic":
            build = partial(Synthetic, calendar=self.calendar)
        elif use == "parquet":
            build = Parquet
        elif use == "alpaca":
            from .alpaca import AlpacaData as build
        elif use == "alpaca-quotes":
            from .alpaca import AlpacaQuotes

            build = partial(AlpacaQuotes, calendar=self.calendar)
        else:
            build = self._load(use or "")
        return _make(build, options, table)

    def _table(self, options: dict) -> Callable[[], pd.DataFrame]:
        options = self._paths(options)
        if use := options.pop("use", None):
            return partial(self._load(use), **options)
        return partial(pd.read_parquet, options["path"])

    def build_broker(self, now: pd.Timestamp) -> Broker:
        options = dict(self.broker)
        use, live = options.pop("use", "sim"), self.mode == "live"
        if use == "sim":
            costs = _make(Costs, self.costs, "costs")
            build = partial(SimBroker, self.symbols, self.cash, now, costs, cal=self.cal)
        elif use == "alpaca":
            from .alpaca import AlpacaBroker

            build = partial(AlpacaBroker, live=live)
        else:
            build = partial(self._load(use), live=live)
        broker = _make(build, options, "broker")
        if broker.live != live:
            raise ConfigError(f"{self.name}: mode is {self.mode!r} but the broker is not")
        return broker

    def build_engine(
        self, store: Store, now: pd.Timestamp, tell: Callable[[Notice], None] = silent
    ) -> Engine:
        """A production engine, resumed from whatever the store remembers."""
        model = self.build_model()
        try:
            self.check_feeds(model)
        except ConfigError as problem:
            if not self._can_go_on(model, store):
                raise
            log.warning("%s: keeps its current model, because: %s", self.name, problem)
        market, broker = self.build_market(model.window), self.build_broker(now)
        engine = Engine(
            self.key, model, market, broker, store, self.build_limits(), self.grace,
            keep=self.refit.get("keep", 5), record=self.record,
            execution=self.build_execution(), tell=tell,
        )  # fmt: skip
        if store.get(self.key, "cursor") is None:
            if self.warm_up:
                store.set(self.key, "model", self._warm_up(now))
            if isinstance(broker, SimBroker):
                store.add_equity(self.key, [(now, self.cash)])
        engine.resume(now)
        return engine

    def _warm_up(self, now: pd.Timestamp) -> dict:
        """What the model remembers when it starts: it first runs over the time before."""
        model = self.build_model()
        if not isinstance(model, Exported):
            raise ConfigError(f"{self.name}: warm_up is for {SUFFIX} models")
        try:
            fitted = model.load(Versions(_model_path(self.model, self.root)).newest()[0])
            log.info("%s: running over the last %s to warm up", self.name, self.warm_up)
            return remember(
                model, self.build_market(model.window), fitted, now, self.warm_up, cash=self.cash,
                costs=_make(Costs, self.costs, "costs"), limits=self.build_limits(),
                execution=self.build_execution(),
            )  # fmt: skip
        except (OSError, ValueError, StaleData) as problem:
            raise ConfigError(f"{self.name}: cannot warm up: {problem}") from problem

    def check_feeds(self, model: Model) -> None:
        """Fail before anything starts if the newest model's pipes and the feeds do not match."""
        if isinstance(model, Exported):
            try:
                model.load(Versions(_model_path(self.model, self.root)).newest()[0])
            except (OSError, ValueError) as problem:
                raise ConfigError(str(problem)) from problem

    def _can_go_on(self, model: Model, store: Store) -> bool:
        """Is there a version in charge that still runs? Then a bad new one stops nothing."""
        version = store.get(self.key, "active")
        try:
            return bool(version and model.load(store.load_fit(self.key, version)))
        except Exception:
            return False

    def build_limits(self) -> Limits:
        return _make(Limits, self.limits, "limits")

    def build_execution(self) -> Execution:
        return Execution.read(self.execution)

    def _paths(self, options: dict) -> dict:
        """A relative path means relative to the workspace."""
        options = dict(options)
        if "path" in options:
            options["path"] = str(self.root / Path(options["path"]).expanduser())
        return options


def _read_symbols(path: Path) -> list[str]:
    try:
        return path.read_text().split()
    except (OSError, ValueError) as problem:
        raise ConfigError(f"cannot read symbols from {path}: {problem}") from problem


def _is_class(model: str) -> bool:
    return ":" in model


def _model_path(model: str, root: Path) -> Path:
    if installed.is_name(model) and not (root / model).exists():
        return installed.find(model, root)
    return root / Path(model).expanduser()


def newest(model: str, root: Path) -> Any:
    """What is in a .strata file, a folder of them, or an installed model."""
    path = _model_path(model, root)
    return _find(lambda: Versions(path).newest()[1])


def _sound(path: Path) -> Any:
    return _find(Versions(path).newest_sound)


def _find(model: Callable[[], Any]) -> Any:
    try:
        return model()
    except (OSError, ValueError, RuntimeError) as problem:
        raise ConfigError(str(problem)) from problem


def _make(build: Callable, options: dict, table: str) -> Any:
    try:
        return build(**options)
    except TypeError as problem:
        raise ConfigError(f"[{table}] {problem}") from problem


class Workspace:
    """A folder with ``deployments/*.toml`` and ``models/``. `places` says where its data is."""

    def __init__(self, root: Path | str = "."):
        self.root = Path(root).resolve()
        self.data = places.data(self.root)

    @property
    def name(self) -> str:
        if places.is_system(self.root):
            return "system"
        return "personal" if places.is_user(self.root) else self.root.name

    def make_data(self) -> Path:
        """Records tell what is held, so only their owner may read them."""
        places.prepare(self.root)
        return places.private(self.data)

    def store(self) -> Store:
        return Store(self.make_data() / "strata.db")

    def storage(self) -> dict:
        """The settings of [storage]."""
        return settings.read(self.root)["storage"]

    def notifications(self) -> Notifications:
        """What tells people about events, as set up in config.toml."""
        return Notifications(settings.read(self.root)["notify"], self.root)

    def archive(self) -> Archive:
        """The data that was collected from feeds."""
        options = self.storage()
        folder = Path(options["path"]) if options["path"] else self.make_data()
        return Archive(places.private(folder / "collected"), read_size(options["limit"]))

    def runs(self) -> Runs:
        """The backtests that were saved."""
        options = self.storage()
        folder = Path(options["path"]) if options["path"] else self.make_data()
        return Runs(places.private(folder / "backtests"), options["backtests"])

    def deployments(self) -> list[Deployment]:
        defaults = settings.read(self.root)["defaults"]
        files = sorted((self.root / "deployments").glob("*.toml"))
        found = [Deployment.read(path, defaults) for path in files]
        names = [d.name for d in found]
        if repeated := sorted({n for n in names if names.count(n) > 1}):
            raise ConfigError(f"two deployments are called {repeated}")
        return found

    def deployment(self, name: str, anyhow: bool = False) -> Deployment:
        """One of them, even if another one's file is broken.

        ``anyhow`` passes over trouble in config.toml as well: halting must always work.
        """
        defaults = {} if anyhow else settings.read(self.root)["defaults"]
        found, broken = [], None
        for path in sorted((self.root / "deployments").glob("*.toml")):
            try:
                found.append(Deployment.read(path, defaults))
            except ConfigError as problem:
                broken = broken or problem
        named = [d for d in found if d.name == name]
        if len(named) > 1:
            raise ConfigError(f"two deployments are called {name!r}")
        if named:
            return named[0]
        if broken:
            raise broken
        have = ", ".join(d.name for d in found) or "none"
        raise ConfigError(f"no deployment called {name!r} in {self.root} (have: {have})")
