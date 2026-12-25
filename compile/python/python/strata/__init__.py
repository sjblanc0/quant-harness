"""Layered trading models as one checked binary file.

``build`` compiles a recipe and whatever its layers were trained to, straight from memory.
``Model.save`` writes the ``.strata`` file that the harness runs.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._job import Job, job
from ._strata import Model, cli, from_bytes, load
from ._strata import build as _build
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
    recipe: str | Mapping,
    *,
    universe: Sequence[str],
    through: str,
    data: Mapping[str, Any] | None = None,
    width: int | Mapping[str, int] | None = None,
) -> Model:
    """Compile a model.

    ``recipe`` is a dictionary, or TOML text. ``universe`` lists the symbols, and ``through`` is
    the last day of training data. ``data`` holds what the layers were trained to, by name: a
    LightGBM model, a PyTorch module, the result of ``linear`` or ``states``, the text or ONNX bytes
    that such a model was saved as, WebAssembly code, or the path of a file with any of these.

    ``width`` rounds results to 32 bits: ``32`` for every layer that has no width of its own in
    the recipe, or ``{"layer": 32}`` for some. Otherwise they keep 64.
    """
    text = recipe if isinstance(recipe, str) else json.dumps(recipe)
    trained = {}
    for name, given in (data or {}).items():
        if hasattr(given, "forward") and hasattr(given, "state_dict"):
            from ._torch import export

            given = export(name, given, expand(recipe), len(universe))
        trained[name] = _to_bytes(name, given)
    every, some = (None, dict(width)) if isinstance(width, Mapping) else (width, {})
    return _build(text, list(universe), str(through), trained, every, some)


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
    given = getattr(given, "booster_", given)  # LightGBM's scikit-learn classes hold a Booster
    if hasattr(given, "model_to_string"):
        given = given.model_to_string()
    if isinstance(given, Path):
        return given.read_bytes()
    if isinstance(given, str):
        return given.encode()
    if isinstance(given, (bytes, bytearray, memoryview)):
        return bytes(given)
    raise TypeError(
        f"data {name!r}: use a LightGBM model, a PyTorch module, strata.linear(...), "
        f"strata.states(...), or a path or the bytes of a saved one, not {type(given).__name__}"
    )
