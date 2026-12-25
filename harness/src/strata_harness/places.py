"""Where things live: the system's folders, a user's own, and any other folder as a workspace.

What people write (``config.toml``, ``deployments/*.toml``) and what they install (``models/``) is
in the root of a place. What the harness writes is in its data folder, and nowhere else.
"""

from __future__ import annotations

import os
from pathlib import Path

from .errors import ConfigError

SYSTEM = Path("/etc/strata")
SYSTEM_DATA = Path("/var/lib/strata")
SETTINGS = "config.toml"
DATA = ".strata"  # in a workspace, and in the home folder of a user


def user() -> Path:
    given = os.environ.get("STRATA_HOME")
    if not given:
        return Path.home() / DATA
    if not Path(given).is_absolute():  # it would be another place in every folder
        raise ConfigError(f"STRATA_HOME must be an absolute path, not {given!r}")
    return Path(given)


def is_system(root: Path) -> bool:
    return root.resolve() == SYSTEM.resolve()


def is_user(root: Path) -> bool:
    return root.resolve() == user().resolve()


def data(root: Path) -> Path:
    """Where the harness keeps everything it writes for a place."""
    if is_system(root):
        return SYSTEM_DATA
    if is_user(root):
        return root
    if (root / DATA).resolve() == user().resolve():
        raise ConfigError(f"{root} cannot be a workspace: {root / DATA} holds your own settings")
    return root / DATA


def private(folder: Path) -> Path:
    """Make a folder that only its owner may read."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return folder


def prepare(root: Path) -> Path:
    """Make the root of a place. A user's own also holds records, so it is nobody else's business,
    whoever made it and however."""
    if not is_user(root):
        root.mkdir(parents=True, exist_ok=True)
        return root
    private(root)
    if root.stat().st_uid == os.geteuid() and root.stat().st_mode & 0o077:
        root.chmod(0o700)
    return root


def check_moved(root: Path) -> None:
    """Records must not be passed over in silence because this version looks elsewhere."""
    if commands := _moved(root):
        raise ConfigError(
            f"an earlier version kept its files elsewhere. Stop its daemon, then: {commands}"
        )


def _moved(root: Path) -> str | None:
    if (root / ".harness").exists() and not (root / DATA).exists():
        return "mv .harness .strata && mv .strata/harness.db .strata/strata.db"
    old, records = Path.home() / ".config/strata", Path.home() / ".local/state/strata"
    if is_user(root) and "STRATA_HOME" not in os.environ and not root.exists() and old.is_dir():
        also = f" && mv {records}/* {root}/" if records.is_dir() else ""
        return f"mv {old} {root}{also}"
    return None


def find(given: Path | None) -> Path:
    """The folder a command is about: as told, else this one if it is a workspace, else the
    system's for root and your own for anyone else.

    Root has to name any other folder: it may hold somebody else's code.
    """
    root = given or _default()
    check_moved(root)
    return root


def _default() -> Path:
    if os.geteuid() == 0:
        return SYSTEM
    here = Path.cwd()
    if (here / "deployments").is_dir() and (here / DATA).resolve() != user().resolve():
        return here
    return user()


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
    if os.geteuid() != 0 or not is_system(root) or not SYSTEM_DATA.exists():
        return
    owner = SYSTEM_DATA.stat()
    if owner.st_uid == 0:
        return
    os.setgroups([])
    os.setgid(owner.st_gid)
    os.setuid(owner.st_uid)
