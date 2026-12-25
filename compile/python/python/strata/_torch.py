"""PyTorch networks to ONNX, compared with the original before they are used."""

from __future__ import annotations

import contextlib
import copy
import io
import logging
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np

from ._strata import run_network

TOLERANCE = 1e-4  # of a result, or of 1 if that is more
OPSET = 18


def export(name: str, module: Any, recipe: Mapping, symbols: int) -> bytes:
    """The network as ONNX, in the shape that its layer in the recipe asks for."""
    import torch

    layer = _layer(name, recipe)
    of = [layer["of"]] if isinstance(layer["of"], str) else list(layer["of"])
    history, together = layer.get("history"), layer.get("symbols") == "together"
    if all(_for_market(recipe, reference) for reference in of):
        symbols = 1
    shape = (*((1,) if together else ()), symbols, *((history,) if history else ()), len(of))

    # A copy, so that the caller's module stays as it was: where it is, and still training.
    module = copy.deepcopy(module).to("cpu", torch.float32).eval()
    generator = torch.Generator().manual_seed(0)
    inputs = [torch.randn(shape, generator=generator)]
    if together:
        inputs.append(torch.arange(symbols)[None] % 5 != 3)
    with torch.no_grad():
        wanted = module(*inputs)
    if not isinstance(wanted, torch.Tensor) or wanted.numel() != symbols:
        size = tuple(wanted.shape) if isinstance(wanted, torch.Tensor) else type(wanted).__name__
        raise ValueError(f"data {name!r}: it must give one number per symbol, not {size}")

    onnx = _to_onnx(name, module, tuple(inputs))
    mask = inputs[1][0].tolist() if together else [True] * symbols
    values = inputs[0].numpy().reshape(-1)
    found = np.array(run_network(onnx, values, mask, history, len(of), together))
    wanted = wanted.double().numpy().reshape(-1)
    off = np.abs(found - wanted) / np.maximum(np.abs(wanted), 1)
    if not (off[np.array(mask)] <= TOLERANCE).all():
        raise ValueError(
            f"data {name!r}: the compiled network differs from PyTorch by up to {off.max():.2g}"
        )
    return onnx


def _layer(name: str, recipe: Mapping) -> Mapping:
    for layer in recipe.get("layers", {}).values():
        data = layer.get("data", [])
        if name == data or (not isinstance(data, str) and name in data):
            if layer.get("type") != "network" or "of" not in layer:
                break
            return layer
    raise ValueError(f"data {name!r} is a network, but no layer of type 'network' uses it")


def _for_market(recipe: Mapping, reference: str) -> bool:
    """Whether a reference is one value for the whole market. The compiler checks the rest."""
    layers = recipe.get("layers", {})
    head = reference if reference in layers else reference.split(".")[0]
    if pipe := recipe.get("pipes", {}).get(head):
        return pipe.get("per") == "market"
    layer = layers.get(head, {})
    of = layer.get("of", [])
    if isinstance(of, Mapping):  # by name: only the risk of a portfolio is one value
        return layer.get("type") == "portfolio_risk"
    of = [of] if isinstance(of, str) else of
    return (layer.get("type", "").startswith("market_") and "by" not in layer) or (
        bool(of) and all(_for_market(recipe, r) for r in of)
    )


def _to_onnx(name: str, module: Any, inputs: tuple) -> bytes:
    import torch

    def newer() -> bytes:
        program = torch.onnx.export(module, inputs, dynamo=True, opset_version=OPSET, verbose=False)
        return program.model_proto.SerializeToString()

    def older() -> bytes:
        out = io.BytesIO()
        torch.onnx.export(module, inputs, out, dynamo=False, opset_version=OPSET)
        return out.getvalue()

    problems = []
    for way in (newer, older):  # each can export networks that the other cannot
        try:
            with _quiet():
                return way()
        except ImportError as missing:
            problems.append(f"{missing}: install strata-compile[torch]")
        except Exception as problem:
            problems.append(str(problem).strip().splitlines()[0])
    raise ValueError(f"data {name!r}: PyTorch could not export it to ONNX: {'; '.join(problems)}")


@contextlib.contextmanager
def _quiet():
    """Exporters print pages about their progress."""
    before = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            with contextlib.redirect_stderr(io.StringIO()):
                yield
    finally:
        logging.disable(before)
