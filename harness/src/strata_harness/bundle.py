"""The file format for a model trained in another project.

A bundle is a zip file holding ``manifest.json`` and the files it lists:

    format      1
    name        what to call it
    model       "module:Class", the strata_harness.Model that runs it
    through     last session of data it was trained on, "YYYY-MM-DD"
    created_at  UTC
    universe    symbols it trades
    features    its inputs, in order
    params      any other settings, as JSON
    files       {file name: sha256}

Arrays are stored as .npy, tables as .parquet, and anything else as the bytes given: a model in
its library's own format. Nothing is ever unpickled, so opening a bundle cannot run code.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import uuid
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .schedule import daily

FORMAT = 1
SUFFIX = ".bundle"
MANIFEST = "manifest.json"
Content = bytes | str | np.ndarray | pd.DataFrame


@dataclass(frozen=True)
class Bundle:
    name: str
    model: str
    through: str
    universe: Sequence[str] = ()
    features: Sequence[str] = ()
    params: Mapping[str, Any] = field(default_factory=dict)
    files: Mapping[str, Content] = field(default_factory=dict)
    created_at: str = field(
        default_factory=lambda: pd.Timestamp.now("UTC").isoformat(timespec="seconds")
    )

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", self.name):
            raise ValueError(f"bundle name {self.name!r}: use letters, digits, '-' and '_'")
        if not re.fullmatch(r"[\w.]+:\w+", self.model):
            raise ValueError(f"model {self.model!r} should look like 'package.module:Class'")
        if not re.fullmatch(r"\d{4}-\d\d-\d\d", self.through):
            raise ValueError(f"through should be a date like 2024-12-31, not {self.through!r}")
        for name in self.files:
            if name == MANIFEST or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", name):
                raise ValueError(f"{name!r} cannot be used as a file name in a bundle")
        for part in ("universe", "features"):
            object.__setattr__(self, part, list(getattr(self, part)))
        encoded = {name: _encode(name, content) for name, content in self.files.items()}
        object.__setattr__(self, "files", encoded)

    # contents ---------------------------------------------------------------------------
    def bytes(self, name: str) -> bytes:
        try:
            return self.files[name]
        except KeyError:
            raise KeyError(f"no {name!r} in {self.name}; it has {sorted(self.files)}") from None

    def text(self, name: str) -> str:
        return self.bytes(name).decode()

    def array(self, name: str) -> np.ndarray:
        return np.load(io.BytesIO(self.bytes(name)), allow_pickle=False)

    def table(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(io.BytesIO(self.bytes(name)))

    def verify(self, predict: Callable[[np.ndarray], np.ndarray], tol: float = 1e-6) -> None:
        """Raise unless ``predict`` turns check_inputs.npy into check_outputs.npy.

        The exporter saves a few of its own predictions under these names. A different library
        version, or a changed feature order, then stops the model before it trades.
        """
        want, got = self.array("check_outputs.npy"), predict(self.array("check_inputs.npy"))
        if np.shape(got) != want.shape or not np.allclose(got, want, atol=tol, equal_nan=True):
            raise ValueError(f"{self.name} ({self.through}) does not predict what it did before")

    # files ------------------------------------------------------------------------------
    def manifest(self) -> dict:
        fields = ("name", "model", "through", "created_at", "universe", "features")
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in self.files.items()}
        about = {key: getattr(self, key) for key in fields}
        return {"format": FORMAT, **about, "params": dict(self.params), "files": hashes}

    def write(self, path: Path | str) -> Path:
        """Write in one step: readers see the old file or the new one, never half of one."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{uuid.uuid4().hex}.part")
        manifest = json.dumps(self.manifest(), indent=2, allow_nan=False)
        try:
            with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr(MANIFEST, manifest)
                for name, data in self.files.items():
                    z.writestr(name, data)
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
        return path

    def publish(self, folder: Path | str) -> Path:
        """Add this version to a deployment's folder of versions."""
        if any(Path(folder).glob(f"*{SUFFIX}")) and (old := newest(folder).model) != self.model:
            raise ValueError(f"{folder} holds versions of {old}; publish {self.model} elsewhere")
        return self.write(Path(folder) / f"{self.through}{SUFFIX}")

    @classmethod
    def read(cls, path: Path | str) -> Bundle:
        try:
            with zipfile.ZipFile(path) as z:
                about = json.loads(z.read(MANIFEST))
                if about.get("format") != FORMAT:
                    raise ValueError(f"{path} is not a version {FORMAT} bundle")
                files = {name: z.read(name) for name in about["files"]}
        except (zipfile.BadZipFile, KeyError, json.JSONDecodeError) as problem:
            raise ValueError(f"{path} is not a complete bundle: {problem}") from problem
        for name, data in files.items():
            if hashlib.sha256(data).hexdigest() != about["files"][name]:
                raise ValueError(f"{path}: {name} is damaged")
        return cls(**{k: v for k, v in about.items() if k not in ("format", "files")}, files=files)


class Bundles:
    """A trainer that trains nothing: it picks up the newest version from a folder of bundles.

    Used by a deployment whose model is such a folder. Each file is ``<through>.bundle``. A
    backtest gets the version it would have had at the time, never one from its future.
    """

    def __init__(self, path: str, at: str = "open-45m"):
        self.path, self.when = Path(path), daily(at=at)

    def fit(self, ctx) -> Bundle:
        latest = str((ctx.closes_at - pd.Timedelta("1s")).date())  # a close can be at midnight
        done = ctx.now >= ctx.closes_at  # else that session is still going on
        return newest(self.path, lambda day: day < latest or (done and day == latest))


def newest(folder: Path, usable: Callable[[str], bool] = lambda day: True) -> Bundle:
    found = sorted(p for p in Path(folder).glob(f"*{SUFFIX}") if usable(p.stem))
    if not found:
        raise FileNotFoundError(f"no bundle in {folder} was ready by now")
    bundle = Bundle.read(found[-1])
    if bundle.through != found[-1].stem:
        raise ValueError(f"{found[-1]} was trained through {bundle.through}, not {found[-1].stem}")
    return bundle


def _encode(name: str, content: Content) -> bytes:
    if isinstance(content, bytes):
        return content
    if isinstance(content, str):
        return content.encode()
    out = io.BytesIO()
    if isinstance(content, np.ndarray) and name.endswith(".npy"):
        np.save(out, content, allow_pickle=False)
    elif isinstance(content, pd.DataFrame) and name.endswith(".parquet"):
        content.to_parquet(out, index=False)
    else:
        raise TypeError(f"{name}: give bytes, text, an array as .npy or a DataFrame as .parquet")
    return out.getvalue()
