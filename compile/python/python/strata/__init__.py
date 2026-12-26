"""Layered trading models as one checked binary file.

``build`` compiles a recipe and whatever its layers were trained to, straight from memory.
``Model.save`` writes the ``.sco`` file that the harness runs.
"""

from __future__ import annotations

import json
import textwrap
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import _imports
from ._job import Job, job
from ._strata import Model, Script, from_bytes, kind_of, load
from ._strata import build as _build
from ._strata import cli as _cli
from ._strata import expand as _expand

__all__ = [
    "Job",
    "Model",
    "build",
    "cli",
    "expand",
    "from_bytes",
    "job",
    "linear",
    "load",
    "states",
]


def build(
    model: Path | str | Mapping,
    *,
    universe: Sequence[str] | None = None,
    through: str | None = None,
    data: Mapping[str, Any] | None = None,
    width: int | Mapping[str, int] | None = None,
) -> Model:
    """Compile a model.

    ``model`` is the path of a ``.strata`` script. What the script imports from Python is run, so
    only compile scripts that you trust. ``model`` can also be a recipe: a dictionary, or TOML
    text. ``universe`` lists the symbols, and ``through`` is the last day of training data; for a
    script, they replace what it says. ``data`` holds what the layers were trained to, by name: a
    LightGBM model, a PyTorch module, the result of ``linear`` or ``states``, the text or ONNX bytes
    that such a model was saved as, WebAssembly code, or the path of a file with any of these.

    ``width`` rounds results to 32 bits: ``32`` for every layer that has no width of its own, or
    ``{"layer": 32}`` for some. Otherwise they keep 64.
    """
    data = dict(data or {})
    every, some = (None, dict(width)) if isinstance(width, Mapping) else (width, {})
    symbols = None if universe is None else list(universe)
    day = None if through is None else str(through)
    if isinstance(model, str) and model.endswith(".strata") and "\n" not in model:
        model = Path(model)
    if isinstance(model, Path):
        return _build_script(model, symbols, day, data, every, some)
    if symbols is None or day is None:
        raise TypeError("a recipe needs universe=[...] and through='YYYY-MM-DD'")
    text = model if isinstance(model, str) else json.dumps(model)
    return _build(text, symbols, day, _trained(data, text, len(symbols)), every, some)


def _build_script(
    path: Path,
    symbols: list[str] | None,
    day: str | None,
    data: dict[str, Any],
    every: int | None,
    some: dict[str, int],
) -> Model:
    text = path.read_text("utf-8")
    kinds = {name: _kind(name, given) for name, given in data.items()}
    # Without what it imports at first: a mistake in the script is found before any training runs.
    script = Script(str(path), text, path.parent, kinds, {})
    if script.python:
        modules = _imports.load(path, script.python)
        known = {
            module: {name: _imports.describe(name, value) for name, value in names.items()}
            for module, names in modules.items()
        }
        script = Script(str(path), text, path.parent, kinds, known)
        for name, source in script.data.items():
            if source is not None:
                module, attribute, place = source
                value = modules[module][attribute]
                data[name] = value[place] if isinstance(value, (list, tuple)) else value
    count = len(symbols or script.universe or [])
    return script.build(_trained(data, script.recipe, count), symbols, day, every, some)


def cli(args: Sequence[str]) -> tuple[str, int]:
    """Run a command of the compiler, such as ``compile``: what it said, and its exit code."""
    return _cli(list(args), _from_command)


def _from_command(
    path: Path,
    data: dict[str, bytes],
    symbols: list[str] | None,
    day: str | None,
    every: int | None,
    some: dict[str, int],
) -> bytes | str:
    """The compiled script, or what is wrong. Code of the user gets a traceback."""
    try:
        return _build_script(path, symbols, day, dict(data), every, some).to_bytes()
    except Exception as problem:
        frames = traceback.extract_tb(problem.__traceback__)
        first = next((i for i, frame in enumerate(frames) if _is_yours(frame.filename)), None)
        if first is None:
            plain = isinstance(problem, (ValueError, TypeError, OSError))
            return str(problem) if plain else f"{type(problem).__name__}: {problem}"
        trace = [*traceback.format_list(frames[first:]), *traceback.format_exception_only(problem)]
        return f"{path} imports code that failed\n" + textwrap.indent("".join(trace), "  ")


def _is_yours(file: str) -> bool:
    """Whether code is neither from this package, nor from Python or a library."""
    path = Path(file)
    libraries = (Path(__file__).parent, Path(textwrap.__file__).parent)
    return not (
        file.startswith("<")
        or any(path.is_relative_to(library) for library in libraries)
        or any(part.endswith("-packages") for part in path.parts)
    )


def _kind(name: str, given: Any) -> str:
    """The type of layer for something trained."""
    if _imports.is_network(given):
        return "network"
    try:
        return kind_of(_to_bytes(name, given))
    except ValueError as problem:
        raise ValueError(f"data {name!r}: {problem}") from problem


def _trained(data: Mapping[str, Any], recipe: str, symbols: int) -> dict[str, bytes]:
    trained = {}
    for name, given in data.items():
        if _imports.is_network(given):
            from ._torch import export

            given = export(name, given, expand(recipe), symbols)
        trained[name] = _to_bytes(name, given)
    return trained


def expand(recipe: str | Mapping) -> dict[str, Any]:
    """The recipe as a dictionary, with the layers of its blocks in their place."""
    return json.loads(_expand(recipe if isinstance(recipe, str) else json.dumps(recipe)))


def linear(
    features: Sequence[str],
    weights: Sequence[float],
    offset: float = 0.0,
    *,
    mean: Sequence[float] | None = None,
    scale: Sequence[float] | None = None,
    sigmoid: bool = False,
) -> str:
    """A linear model for ``data``: offset + sum of weight * (value - mean) / scale.

    ``features`` are the names its layer lists in ``of``. ``sigmoid`` turns the sum into a
    probability, as logistic regression does.
    """
    model = {"features": list(features), "weights": _numbers(weights), "offset": float(offset)}
    for name, values in (("mean", mean), ("scale", scale)):
        if values is not None:
            model[name] = _numbers(values)
    return json.dumps({**model, "sigmoid": bool(sigmoid)})


def states(
    features: Sequence[str],
    means: Sequence[Sequence[float]],
    covariances: Sequence[Sequence[Sequence[float]]],
    transitions: Sequence[Sequence[float]],
    *,
    start: Sequence[float] | None = None,
    mean: Sequence[float] | None = None,
    scale: Sequence[float] | None = None,
) -> str:
    """A hidden Markov model with normal distributions for ``data``.

    ``means`` is states x features, ``covariances`` is states x features x features, and
    ``transitions[i][j]`` is the chance to go from state i to j in one bar. ``start`` holds the
    chances before the first bar, all equal by default. Values are first scaled with ``mean`` and
    ``scale``, if given.
    """
    model: dict[str, Any] = {
        "features": list(features),
        "means": [_numbers(row) for row in means],
        "covariances": [[_numbers(row) for row in state] for state in covariances],
        "transitions": [_numbers(row) for row in transitions],
    }
    for name, values in (("start", start), ("mean", mean), ("scale", scale)):
        if values is not None:
            model[name] = _numbers(values)
    return json.dumps(model)


def _numbers(values: Sequence[float]) -> list[float]:
    return [float(v) for v in values]


def _to_bytes(name: str, given: Any) -> bytes:
    data = _imports.to_bytes(given)
    if data is None:
        raise TypeError(
            f"data {name!r}: use a LightGBM model, a PyTorch module, strata.linear(...), "
            "strata.states(...), or a path or the bytes of a saved one, "
            f"not {type(given).__name__}"
        )
    return data
