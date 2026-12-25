"""Recorded decisions of ``.strata`` models: what each one saw, and running it again."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .store import Store

View = dict[str, dict[str, np.ndarray]]


@dataclass
class Recording:
    """One decision, complete in itself: it does not need the model's file or the feeds."""

    model: bytes
    view: View
    memory: str | None = None  # what the model remembered of earlier decisions
    weights: dict[str, float] | None = None  # None: the model was not run, or failed

    def pack(self) -> bytes:
        import strata

        plan = json.loads(strata.from_bytes(self.model).describe())["plan"]["pipes"]
        out, arrays = io.BytesIO(), {}
        for pipe, fields in self.view.items():
            first = _first_used(fields, **plan[pipe])
            arrays |= {f"{pipe}.{field}": table[first:] for field, table in fields.items()}
        if self.memory is not None:
            arrays["memory"] = np.frombuffer(self.memory.encode(), dtype=np.uint8)
        np.savez_compressed(out, **arrays)
        return out.getvalue()


def _first_used(
    fields: dict[str, np.ndarray], bars: int, sessions: int | None = None, **_: Any
) -> int:
    """The oldest row a model looks at. It is given more, in case symbols have gaps."""
    there = ~np.any([np.isnan(t) for name, t in fields.items() if name != "session"], axis=0)
    first = len(there) - 1
    for column in there.T:
        rows = np.flatnonzero(column)
        if len(rows):
            first = min(first, rows[-bars:][0])
        if len(rows) and sessions is not None:  # whole ones, and the current one
            session = fields["session"]
            oldest = np.unique(session[rows])[-(sessions + 1) :][0]
            first = min(first, np.flatnonzero(session == oldest)[0])
    return int(first)


def unpack(data: bytes) -> tuple[View, str | None]:
    """What the model saw, and what it remembered."""
    view: View = {}
    memory = None
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        for name in arrays.files:
            if name == "memory":
                memory = arrays[name].tobytes().decode()
                continue
            pipe, field = name.split(".")
            view.setdefault(pipe, {})[field] = arrays[name]
    return view, memory


@dataclass
class Replay:
    at: str
    through: str  # the version that ran
    layers: pd.DataFrame  # symbol by layer, in the order they run
    weights: dict[str, float]
    recorded: dict[str, float] | None

    @property
    def same(self) -> bool:
        if self.recorded is None:
            return True  # there is nothing to compare with
        if self.weights.keys() != self.recorded.keys():
            return False
        return all(abs(w - self.recorded[s]) <= 1e-9 for s, w in self.weights.items())


def replay(store: Store, key: str, at: str) -> Replay:
    """Run a recorded decision again."""
    import strata

    data, weights, inputs = store.recording(key, at)
    model, (view, memory) = strata.from_bytes(data), unpack(inputs)
    values: dict[str, Any] = model.layers(view, memory)
    order = json.loads(model.describe())["plan"]["order"]
    symbols = pd.Index(model.universe, name="symbol")
    layers = pd.DataFrame(  # a layer for the market has one value for all symbols
        {name: np.broadcast_to(values[name], len(symbols)) for name in order}, index=symbols
    )
    return Replay(
        at, model.through, layers, model.run(view, memory), weights and json.loads(weights)
    )
