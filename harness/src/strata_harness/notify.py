"""Telling people when something needs their attention.

The daemon passes every `Notice` to the notifiers set up in ``config.toml``. Each has a thread of
its own, so one that is slow or broken delays neither trading nor the others.
"""

from __future__ import annotations

import html
import logging
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from .errors import ConfigError

log = logging.getLogger("strata_harness")
KINDS = {
    "failed": "a decision, a refit or loading a model failed, was rejected, missed or interrupted",
    "halted": "a deployment halted itself",
    "orders": "orders were refused, or not completely filled",
    "trouble": "data or the broker cannot be reached for 5 minutes, or can be again",
    "daemon": "the daemon started or stopped",
    "test": "sent by strata notify",
}


@dataclass(frozen=True)
class Notice:
    """Something worth knowing. It never holds positions, weights or amounts of money."""

    kind: str  # one of KINDS
    title: str  # one line
    text: str = ""
    deployment: str | None = None
    mode: str | None = None  # "paper" or "live"
    at: pd.Timestamp = field(default_factory=lambda: pd.Timestamp.now("UTC"))


class Notifier(Protocol):
    """Implement this to be told in another way, such as by email or in a chat."""

    def send(self, notice: Notice) -> None:
        """Deliver it, or raise an error. This may take a while: nothing waits for it."""
        ...


class Desktop:
    """Notifications of macOS or Linux, for whoever is logged in where the daemon runs."""

    timeout = 10

    def __init__(self):
        if sys.platform == "darwin":
            script = (
                "on run argv",
                "display notification (item 2 of argv) with title (item 1 of argv)",
                "end run",
            )
            self.command = ["osascript", *(part for line in script for part in ("-e", line))]
        else:
            self.command = ["notify-send", "--app-name=strata", "--"]
        if not shutil.which(self.command[0]):
            raise ConfigError(f"desktop notifications need the program {self.command[0]}")

    def send(self, notice: Notice) -> None:
        # The texts are arguments, never part of a script or a shell command.
        text = notice.text if sys.platform == "darwin" else html.escape(notice.text, quote=False)
        subprocess.run(
            [*self.command, notice.title, text],
            check=True, capture_output=True, timeout=self.timeout, stdin=subprocess.DEVNULL,
        )  # fmt: skip


class _Channel:
    """One notifier with its queue and thread."""

    most = 100  # notices that may wait

    def __init__(self, name: str, notifier: Notifier, kinds: set[str]):
        self.name, self.notifier, self.kinds = name, notifier, kinds
        self.waiting: queue.Queue[Notice | None] = queue.Queue(self.most)
        self.thread = threading.Thread(target=self._run, name=f"notify {name}", daemon=True)
        self.thread.start()

    def put(self, notice: Notice | None) -> None:
        try:
            self.waiting.put_nowait(notice)
        except queue.Full:
            log.warning("notifier %s is too slow: left out %s", self.name, notice)

    def _run(self) -> None:
        while (notice := self.waiting.get()) is not None:
            try:
                self.notifier.send(notice)
            except Exception as problem:  # that of a notifier can be anything
                log.warning(
                    "notifier %s failed: %s: %s", self.name, type(problem).__name__, problem
                )


class Notifications:
    """All notifiers of a workspace. Calling it returns at once."""

    def __init__(self, options: dict[str, dict], root: Path):
        made = build(options, root)  # all of them, before any thread starts
        self.channels = [_Channel(name, *found) for name, found in made.items()]

    def __call__(self, notice: Notice) -> None:
        for channel in self.channels:
            if notice.kind in channel.kinds:
                channel.put(notice)

    def close(self, timeout: float = 10.0) -> None:
        """Give what still waits some time to go out."""
        for channel in self.channels:
            channel.put(None)
        deadline = time.monotonic() + timeout
        for channel in self.channels:
            channel.thread.join(max(deadline - time.monotonic(), 0))


def build(options: dict[str, dict], root: Path) -> dict[str, tuple[Notifier, set[str]]]:
    """By name: the notifier that ``[notify.NAME]`` describes, and the kinds it wants."""
    from .config import _make, load_object

    found = {}
    for name, given in options.items():
        given, table = dict(given), f"notify.{name}"
        use, on = given.pop("use", None), given.pop("on", None)
        if on is None:
            on = list(KINDS)
        if not isinstance(on, list) or (set(on) - set(KINDS)):
            raise ConfigError(f"[{table}] on must be a list with some of {', '.join(KINDS)}")
        if not isinstance(use, str):
            raise ConfigError(f'[{table}] needs use = "desktop" or "module:Name"')
        if use != "desktop" and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        maker: Callable[..., Any] = Desktop if use == "desktop" else load_object(use)
        notifier = _make(maker, given, table)
        if not callable(getattr(notifier, "send", None)):
            raise ConfigError(f"[{table}] {use} has no method send(notice)")
        found[name] = notifier, {*on, "test"}
    return found


def silent(notice: Notice) -> None:
    """For backtests, and commands run by hand."""
