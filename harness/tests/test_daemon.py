"""How the daemon takes turns, what stops it, and what never does."""

import os
import signal
import threading
import time
from types import SimpleNamespace

import pandas as pd
import pytest

from strata_harness import daemon
from strata_harness.config import ConfigError, Workspace
from strata_harness.store import Store

MODEL = """
from strata_harness import Model, intraday


class Quick(Model):
    when = intraday("2s")
    window = "10m"

    def decide(self, ctx):
        return {"AAA": 0.5}
"""
DEPLOYMENT = """
model = "models.quick:Quick"
symbols = ["AAA"]
calendar = "24/7"
[data]
use = "synthetic"
freq = "2s"
"""


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "__init__.py").touch()
    (tmp_path / "models" / "quick.py").write_text(MODEL)
    (tmp_path / "deployments").mkdir()
    (tmp_path / "deployments" / "quick.toml").write_text(DEPLOYMENT)
    (tmp_path / "config.toml").write_text("[ui]\nport = 0\n")
    return Workspace(tmp_path)


def until(true, seconds=20.0):
    deadline = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < deadline, "it took too long"
        time.sleep(0.02)


def test_one_daemon_per_workspace(ws):
    assert daemon.running_pid(ws) is None  # before there is a lock file
    with daemon.only_one(ws):
        assert daemon.running_pid(ws) == os.getpid()
        with pytest.raises(daemon.AlreadyRunning):
            with daemon.only_one(ws):
                pass
        assert daemon.running_pid(ws) == os.getpid()
    assert daemon.running_pid(ws) is None
    with daemon.only_one(ws):  # and it can start again
        pass


def test_stopping(ws, monkeypatch):
    assert daemon.stop(ws) is False
    sent = []
    pids = iter([123, 123, None, None])
    monkeypatch.setattr(daemon, "running_pid", lambda ws: next(pids))
    monkeypatch.setattr(os, "kill", lambda *args: sent.append(args))
    assert daemon.stop(ws) is True and sent == [(123, signal.SIGTERM)]
    monkeypatch.setattr(daemon, "running_pid", lambda ws: 123)
    with pytest.raises(ConfigError, match="123 is still finishing"):
        daemon.stop(ws, timeout=0.05)


def test_there_must_be_something_to_run():
    with pytest.raises(ConfigError, match="nothing to run"):
        daemon.check([], allow_live=True)
    live = SimpleNamespace(name="x", mode="live")
    with pytest.raises(ConfigError, match="--live"):
        daemon.check([live], allow_live=False)
    daemon.check([live], allow_live=True)


def test_it_runs_until_it_is_told_to_stop(ws, monkeypatch):
    """The whole of `strata up`, in this process."""
    handlers = {}
    monkeypatch.setattr(signal, "signal", lambda sig, handler: handlers.setdefault(sig, handler))
    thread = threading.Thread(target=daemon.run, args=(ws, ws.deployments()), daemon=True)
    thread.start()
    try:
        until(lambda: ws.store().rows("fills", "quick@paper"))
        said = daemon.dashboard(ws)
        assert said["pid"] == os.getpid() and said["url"].startswith("http://127.0.0.1:")
        assert ws.store().get("quick@paper", "seen")
    finally:
        handlers[signal.SIGTERM]()
        thread.join(20)
    assert not thread.is_alive()
    assert daemon.running_pid(ws) is None and daemon.dashboard(ws) is None


def test_one_round_does_what_is_due(ws):
    daemon.tick(ws, ws.deployments())
    time.sleep(2.1)
    daemon.tick(ws, ws.deployments())
    assert any(e["kind"] == "decide" for e in ws.store().rows("events", "quick@paper"))
    assert daemon.running_pid(ws) is None


class Engine:
    """Fails as often as it is told to."""

    key = "t@paper"

    def __init__(self, failures, done):
        self.failures, self.done, self.told, self.store = failures, done, [], None

    def run_due(self, clock):
        if self.failures:
            self.failures -= 1
            raise OSError("no connection")
        self.done.set()
        return True

    def notify(self, *said):
        self.told.append(said)


def attend(ws, engine, monkeypatch):
    monkeypatch.setattr(daemon, "_sleep", lambda *_: None)
    monkeypatch.setattr(daemon, "_pause", lambda *_: 0.0)
    daemon._attend(ws, engine, engine.done)


def test_trouble_is_shown_until_it_is_over(ws, monkeypatch):
    engine, seen = Engine(3, threading.Event()), []
    monkeypatch.setattr(Store, "set", lambda self, name, key, value: seen.append((key, value)))
    attend(ws, engine, monkeypatch)
    trouble = [value for key, value in seen if key == "trouble"]
    assert trouble == ["OSError: no connection"] * 3 + [None]
    assert engine.told == []  # it was away too briefly to tell anybody


def test_lasting_trouble_is_told_once(ws, monkeypatch):
    monkeypatch.setattr(daemon, "PATIENCE", 0.0)
    engine = Engine(3, threading.Event())
    attend(ws, engine, monkeypatch)
    assert [what for _, what, *_ in engine.told] == [
        "data or broker cannot be reached",
        "works again",
    ]


def test_trouble_with_collecting_is_no_reason_to_stop(monkeypatch, caplog):
    done, calls = threading.Event(), []

    class Collector:
        def run_due(self, now):
            calls.append(now)
            if len(calls) == 2:
                done.set()
            raise OSError("disk is full")

    monkeypatch.setattr(daemon, "HEARTBEAT", 0.0)
    daemon._collect(Collector(), done)
    assert len(calls) == 2 and "disk is full" in caplog.text


def test_a_command_ends_the_wait():
    store, done = Store(), threading.Event()
    engine = SimpleNamespace(store=store, key="t@paper")
    store.set("t@paper", "command", "cancel")
    timer = threading.Timer(15.0, done.set)  # so that a mistake does not hang
    timer.start()
    began = time.monotonic()
    daemon._sleep(engine, done, 60.0)
    timer.cancel()
    assert time.monotonic() - began < 10 and not done.is_set()


def test_waiting_ends_with_the_daemon():
    done = threading.Event()
    done.set()
    began = time.monotonic()
    daemon._sleep(SimpleNamespace(store=Store(), key="t"), done, 60.0)
    assert time.monotonic() - began < 1


def test_time_between_attempts_grows_to_a_minute():
    waits = [daemon._pause(None, pd.Timestamp.now("UTC"), True, n) for n in range(1, 6)]
    assert waits == [10, 20, 40, 60, 60]


def test_a_command_needs_something_to_command(ws):
    with pytest.raises(ConfigError, match="has not started yet"):
        daemon.command(ws, ws.deployment("quick"), "cancel")
    daemon.tick(ws, ws.deployments())
    assert daemon.command(ws, ws.deployment("quick"), "cancel") is False  # done, without a daemon
    assert not ws.store().get("quick@paper", "command")
