"""What a script imports from Python: run once while compiling, and only its values are kept."""

from __future__ import annotations

import datetime
import importlib
import json
import math
import sys
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

from ._strata import kind_of

_ONE_AT_A_TIME = threading.RLock()  # sys.path and sys.modules belong to the whole program
_running: list[Path] = []


def is_network(value: Any) -> bool:
    return hasattr(value, "forward") and hasattr(value, "state_dict")


def to_bytes(value: Any) -> bytes | None:
    """A trained model as the compiler reads it, or None if it cannot be one."""
    value = getattr(value, "booster_", value)  # LightGBM's scikit-learn classes hold a Booster
    if hasattr(value, "model_to_string"):
        value = value.model_to_string()
    if isinstance(value, Path):
        return value.read_bytes()
    if isinstance(value, str):
        return value.encode()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    return None


def load(script: Path, wanted: Mapping[str, Sequence[str]]) -> dict[str, dict[str, Any]]:
    """The wanted names of each module, as far as they exist."""
    script = script.resolve()
    with _ONE_AT_A_TIME:
        if script in _running:
            raise ValueError(f"{script.name} is compiled by a module that it imports")
        _running.append(script)
        try:
            with _modules_of(script.parent, wanted):
                return {name: _names(name, names, script) for name, names in wanted.items()}
        finally:
            _running.pop()


class Missing:
    """Stands for a name of a module that does not exist."""

    def __init__(self, why: str) -> None:
        self.why = why


def _names(module: str, names: Sequence[str], script: Path) -> dict[str, Any]:
    try:
        found = importlib.import_module(module)
    except ModuleNotFoundError as problem:
        if problem.name is None or not f"{module}.".startswith(f"{problem.name}."):
            raise  # something that the module itself needs
        file = module.replace(".", "/")
        why = f"there is no {file}.strata or {file}.py in the folder of {script.name}"
        return dict.fromkeys(names, Missing(f"{why}, and no installed package {module}"))
    return {name: getattr(found, name) for name in names if hasattr(found, name)}


@contextmanager
def _modules_of(folder: Path, wanted: Mapping[str, Sequence[str]]) -> Iterator[None]:
    """Modules in the folder come first, and are forgotten afterwards.

    Another script can have a different `training`, and compiling again runs a changed file again.
    """
    path, no_files = list(sys.path), sys.dont_write_bytecode
    heads = {name.partition(".")[0] for name in wanted}
    own = {head for head in heads if (folder / f"{head}.py").is_file() or (folder / head).is_dir()}
    before = {
        name: sys.modules[name] for name in list(sys.modules) if name.partition(".")[0] in own
    }
    for name in before:
        del sys.modules[name]
    known = set(sys.modules)
    sys.path.insert(0, str(folder))
    sys.dont_write_bytecode = True
    importlib.invalidate_caches()
    try:
        yield
    finally:
        for name in set(sys.modules) - known:
            if _is_in(sys.modules[name], folder):
                del sys.modules[name]
        sys.modules.update(before)
        sys.path[:], sys.dont_write_bytecode = path, no_files


def _is_in(module: ModuleType, folder: Path) -> bool:
    """Whether a module is part of the project, and not of an environment inside its folder."""
    files = [getattr(module, "__file__", None) or "", *getattr(module, "__path__", [])]
    for file in filter(None, files):
        try:
            parts = Path(file).resolve().relative_to(folder).parts
        except ValueError:
            continue
        if not any(part.startswith(".") or part.endswith("-packages") for part in parts):
            return True
    return False


def describe(name: str, value: Any) -> list[str]:
    """What the compiler has to know: types of layers, a value after "=", or "!" and a problem."""
    if isinstance(value, Missing):
        return [f"!{value.why}"]
    if kind := _trained(value):
        return [kind]
    if isinstance(value, (list, tuple)) and value:
        kinds = [_trained(one) for one in value]
        if all(kinds):
            return kinds
    try:
        return [f"={json.dumps(_plain(value), allow_nan=False)}"]
    except (TypeError, ValueError) as problem:
        return [f"!{name} {problem}"]


def _trained(value: Any) -> str | None:
    if is_network(value) and not isinstance(value, type):
        return "network"
    if isinstance(value, str) and not {"{", "\n"} & set(value):
        return None  # a date or a symbol
    if isinstance(value, type) or (isinstance(value, Path) and not value.is_file()):
        return None
    data = to_bytes(value)
    try:
        return None if data is None else kind_of(data)
    except ValueError:
        return None


def _plain(value: Any) -> Any:
    """A fixed value of a script. NumPy and pandas have types of their own for these."""
    if isinstance(value, datetime.datetime):
        value = value.date()
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, Path):
        missing = not value.is_file()
        raise TypeError(f"is the path of {'no file' if missing else 'a file that is not a model'}")
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"is {value}, not a finite number")
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(one) for one in value]
    if isinstance(value, type) or callable(value):
        raise TypeError(
            "is Python code, which cannot run when the model trades: write a function in a script, "
            "or a custom layer"
        )
    raise TypeError(
        f"is {type(value).__name__}: a script can import trained models, numbers, text, dates, and "
        "lists of these"
    )
