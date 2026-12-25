"""``config.toml``: what every deployment uses unless its own file says otherwise."""

from __future__ import annotations

import tomllib
from pathlib import Path

from .errors import ConfigError
from .places import SETTINGS, layers

DEFAULTS = {"calendar", "cash", "grace", "record", "data", "broker", "costs", "limits"}
TABLES = {"data", "broker", "costs", "limits"}
UI = {"enabled": True, "port": 8788}


def read(root: Path) -> dict:
    """The settings for a workspace: the system's, then the user's, then the folder's own."""
    merged: dict = {"defaults": {}, "ui": dict(UI)}
    for folder in reversed(layers(root)):
        found = _read(folder / SETTINGS)
        merged["defaults"] = merge(merged["defaults"], found.get("defaults", {}))
        merged["ui"] |= found.get("ui", {})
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


def _read(path: Path) -> dict:
    try:
        found = tomllib.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as problem:
        raise ConfigError(f"{path}: {problem}") from problem
    known = {"defaults": DEFAULTS, "ui": set(UI)}
    for table, values in found.items():
        if table not in known or not isinstance(values, dict):
            raise ConfigError(f"{path}: unknown setting {table!r}; it takes [defaults] and [ui]")
        if extra := sorted(set(values) - known[table]):
            allowed = ", ".join(sorted(known[table]))
            raise ConfigError(f"{path}: [{table}] cannot set {extra}; it takes {allowed}")
    ui = UI | found.get("ui", {})
    if type(ui["enabled"]) is not bool:
        raise ConfigError(f"{path}: enabled in [ui] must be true or false")
    if type(ui["port"]) is not int or not 0 <= ui["port"] <= 65535:
        raise ConfigError(f"{path}: port in [ui] must be a number from 0 to 65535")
    defaults = {k: v for k, v in found.get("defaults", {}).items() if v != {}}
    found["defaults"] = defaults
    for name, value in defaults.items():
        if isinstance(value, dict) != (name in TABLES):
            kind = "a table" if name in TABLES else "a single value"
            raise ConfigError(f"{path}: {name} in [defaults] must be {kind}")
        if name in TABLES and "path" in value:  # relative to the file that says it
            value["path"] = str(path.parent.resolve() / Path(value["path"]).expanduser())
    return found
