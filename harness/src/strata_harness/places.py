"""Where things live: the system's folders, a user's own, and any other folder as a workspace.

A workspace has ``deployments/*.toml`` and ``models/``. Its records are in ``.strata/``, but those
of the system and of a user go where such things belong on a Unix system.
"""

from __future__ import annotations

import os
from pathlib import Path

SYSTEM = Path("/etc/strata")
SYSTEM_STATE = Path("/var/lib/strata")
SETTINGS = "config.toml"


def _xdg(variable: str, default: str) -> Path:
    """The XDG standard says to ignore a path that is not absolute."""
    given = Path(os.environ.get(variable, ""))
    return (given if given.is_absolute() else Path.home() / default) / "strata"


def user() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config")


def user_state() -> Path:
    return _xdg("XDG_STATE_HOME", ".local/state")


def is_system(root: Path) -> bool:
    return root.resolve() == SYSTEM.resolve()


def state(root: Path) -> Path:
    """Where the records, the log and the lock of a workspace are."""
    if is_system(root):
        return SYSTEM_STATE
    return user_state() if root.resolve() == user().resolve() else root / ".strata"


def find(given: Path | None) -> Path:
    """The folder a command is about: as told, else this one if it is a workspace, else the
    system's for root and your own for anyone else.

    Root has to name any other folder: it may hold somebody else's code.
    """
    if given is not None:
        return given
    if os.geteuid() == 0:
        return SYSTEM
    here = Path.cwd()
    return here if (here / "deployments").is_dir() else user()


def layers(root: Path) -> list[Path]:
    """Folders with shared settings and installed models, the most specific one first.

    The system's own deployments never depend on what is in somebody's home.
    """
    if is_system(root):
        return [SYSTEM]
    return list(dict.fromkeys([root.resolve(), user().resolve(), SYSTEM.resolve()]))


def step_down(root: Path) -> None:
    """Root acts as the owner of the system's records, so that the daemon can still write them.

    It also keeps the code of a model from running as root.
    """
    if os.geteuid() != 0 or not is_system(root) or not SYSTEM_STATE.exists():
        return
    owner = SYSTEM_STATE.stat()
    if owner.st_uid == 0:
        return
    os.setgroups([])
    os.setgid(owner.st_gid)
    os.setuid(owner.st_uid)
