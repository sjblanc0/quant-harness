"""``config.toml``: what every deployment uses unless its own file says otherwise."""

from __future__ import annotations

import tomllib
from pathlib import Path
from zoneinfo import ZoneInfo

from pandas import Timedelta

from .archive import read_size
from .errors import ConfigError
from .places import SETTINGS, layers

DEFAULTS = {"calendar", "cash", "grace", "record", "data", "broker", "costs", "limits", "execution"}
TABLES = {"data", "broker", "costs", "limits", "execution"}
UI = {
    "enabled": True,
    "port": 8788,
    "title": "",
    "theme": "auto",
    "timezone": "local",
    "refresh": 5,
    "rank_by": "sharpe",
    "top": 20,
}
STORAGE = {"collect": True, "limit": "10GB", "every": "session", "path": "", "backtests": 200}
CHOICES = {
    "theme": ("auto", "light", "dark"),
    "rank_by": ("sharpe", "total_return", "cagr", "max_drawdown", "volatility", "hit_rate"),
    "top": (5, 10, 20, 50, 100),
}
RANGES = {"port": (0, 65535), "refresh": (1, 3600)}


def read(root: Path) -> dict:
    """The settings for a workspace: the system's, then the user's, then the folder's own."""
    merged: dict = {"defaults": {}, "ui": dict(UI), "storage": dict(STORAGE), "notify": {}}
    for folder in reversed(layers(root)):
        found = _read(folder / SETTINGS)
        merged["defaults"] = merge(merged["defaults"], found.get("defaults", {}))
        merged["ui"] |= found.get("ui", {})
        merged["storage"] |= found.get("storage", {})
        merged["notify"] |= found.get("notify", {})  # a name that is used again starts anew
    return merged


def merge(under: dict, over: dict) -> dict:
    """``over`` wins, setting by setting. Naming another source or broker starts that table anew."""
    result = dict(under)
    for key, value in over.items():
        below = under.get(key)
        if isinstance(value, dict) and isinstance(below, dict):
            named = {table["use"] for table in (below, value) if "use" in table}
            value = value if len(named) > 1 else below | value
        result[key] = value
    return result


def _wrong(key: str, value) -> str | None:
    """What a setting of the dashboard should have been, if it is not that."""
    kind = type(UI[key])
    if key in RANGES:
        low, high = RANGES[key]
        fine = type(value) is int and low <= value <= high
        return None if fine else f"a whole number from {low} to {high}"
    if key in CHOICES:
        fine = type(value) is kind and value in CHOICES[key]
        return None if fine else "one of " + ", ".join(map(str, CHOICES[key]))
    if type(value) is not kind:
        return "true or false" if kind is bool else "text"
    if key == "timezone" and value != "local":
        try:
            ZoneInfo(value)
        except (KeyError, ValueError, OSError):
            return '"local" or a name such as "America/New_York"'
    return None


def _wrong_storage(key: str, value) -> str | None:
    if key == "backtests":
        return None if type(value) is int and value > 0 else "a whole number above 0"
    if type(value) is not type(STORAGE[key]):
        return "true or false" if key == "collect" else "text"
    try:
        if key == "limit":
            read_size(value)
        if key == "every" and value != "session" and not Timedelta(value) >= Timedelta("5min"):
            raise ValueError
    except ValueError:
        return 'a size such as "10GB"' if key == "limit" else '"session", or "5m" or longer'
    return None


def _read(path: Path) -> dict:
    try:
        found = tomllib.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as problem:
        raise ConfigError(f"{path}: {problem}") from problem
    known = {"defaults": DEFAULTS, "ui": set(UI), "storage": set(STORAGE)}
    notify = found.get("notify", {})
    if not isinstance(notify, dict) or not all(isinstance(v, dict) for v in notify.values()):
        raise ConfigError(f"{path}: write [notify.NAME], with a name for each notifier")
    for table, values in found.items():
        if table == "notify":
            continue
        if table not in known or not isinstance(values, dict):
            raise ConfigError(
                f"{path}: unknown setting {table!r}; it takes [defaults], [notify.NAME],"
                " [storage] and [ui]"
            )
        if extra := sorted(set(values) - known[table]):
            allowed = ", ".join(sorted(known[table]))
            raise ConfigError(f"{path}: [{table}] cannot set {extra}; it takes {allowed}")
    for key, value in found.get("ui", {}).items():
        if wrong := _wrong(key, value):
            raise ConfigError(f"{path}: {key} in [ui] must be {wrong}")
    for key, value in found.get("storage", {}).items():
        if wrong := _wrong_storage(key, value):
            raise ConfigError(f"{path}: {key} in [storage] must be {wrong}")
        if key == "path" and value:
            found["storage"][key] = str(path.parent.resolve() / Path(value).expanduser())
    defaults = {k: v for k, v in found.get("defaults", {}).items() if v != {}}
    found["defaults"] = defaults
    for name, value in defaults.items():
        if isinstance(value, dict) != (name in TABLES):
            kind = "a table" if name in TABLES else "a single value"
            raise ConfigError(f"{path}: {name} in [defaults] must be {kind}")
        if name in TABLES and "path" in value:  # relative to the file that says it
            value["path"] = str(path.parent.resolve() / Path(value["path"]).expanduser())
    return found
