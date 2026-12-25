"""Installed models: ``models/<name>.sco`` in a workspace, a user's folder or the system's."""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .errors import ConfigError
from .exported import SCRIPT, SUFFIX, _not_compiled, _read
from .places import is_system, layers, prepare

NAME = re.compile(r"[A-Za-z0-9_-]{1,60}")


@dataclass(frozen=True)
class Installed:
    name: str
    path: Path
    hidden: bool  # by one of the same name that comes first


def is_name(model: str) -> bool:
    return bool(NAME.fullmatch(model))


def find(name: str, root: Path) -> Path:
    """The file of an installed model, or a folder with its versions."""
    folders = [folder / "models" for folder in layers(root)]
    for folder in folders:
        for path in (folder / f"{name}{SUFFIX}", folder / name):
            if path.exists():
                return path
    for folder in folders:
        if (path := folder / f"{name}{SCRIPT}").is_file():
            raise ConfigError(_not_compiled(path))
    looked = ", ".join(str(folder) for folder in folders)
    raise ConfigError(f"no model called {name!r} is installed (looked in {looked})")


def installed(root: Path) -> list[Installed]:
    found: list[Installed] = []
    for folder in layers(root):
        for path in sorted((folder / "models").glob(f"*{SUFFIX}")):
            hidden = any(other.name == path.stem for other in found)
            found.append(Installed(path.stem, path, hidden))
    return found


def install(source: Path, root: Path, name: str | None = None) -> tuple[Path, str | None, str]:
    """Check a model and put it in place in one step, so that nobody ever reads half of it.

    Returns where it is, up to when the one it replaces was trained, and the same for this one.
    """
    data, model = _checked(source)
    name = name or model.name
    if not is_name(name):
        raise ConfigError(f"{name!r} cannot be a name: use letters, digits, '-' and '_', or --as")
    folder = prepare(root) / "models"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}{SUFFIX}"
    before = None
    if path.exists():
        try:
            before = _checked(path)[1].through
        except ConfigError:
            before = "a damaged file"
    handle, draft = tempfile.mkstemp(dir=folder, prefix=f".{name}-")
    try:
        with os.fdopen(handle, "wb") as sink:
            sink.write(data)
            sink.flush()
            # Everyone may use the system's models; your own are nobody else's business.
            os.fchmod(sink.fileno(), 0o644 if is_system(root) else 0o600)
            os.fsync(sink.fileno())
        os.replace(draft, path)
    except BaseException:
        os.unlink(draft)
        raise
    return path, before, model.through


def _checked(path: Path):
    try:
        return _read(path)
    except (OSError, ValueError, RuntimeError) as problem:
        raise ConfigError(str(problem)) from problem
