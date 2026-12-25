"""People are told what matters, and trading never waits for that."""

import subprocess
import sys
import threading
import time

import pandas as pd
import pytest
from typer.testing import CliRunner

from strata_harness import Engine, Limits, SimBroker, daemon, notify, settings
from strata_harness.cli import app
from strata_harness.config import ConfigError, Workspace
from strata_harness.notify import Desktop, Notice, Notifications
from strata_harness.store import Store
from tests.models import Broken, Greedy, Hold
from tests.test_engine import market
from tests.test_execution import Desk
from tests.test_places import run, write

MINE = """
import pathlib, time
class Note:
    def __init__(self, path, broken=False):
        self.path, self.broken = pathlib.Path(path), broken
    def send(self, notice):
        if self.broken:
            raise OSError("no signal")
        with self.path.open("a") as f:
            f.write(f"{notice.kind}|{notice.title}|{notice.text}\\n")
class Silent:
    pass
"""


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATA_HOME", str(tmp_path / "user"))
    run("new", tmp_path / "desk")
    write(tmp_path / "desk" / "my_notes.py", MINE)
    yield tmp_path / "desk"
    sys.modules.pop("my_notes", None)


def configure(desk, more, extra=""):
    text = f"[ui]\nenabled = false\n[storage]\ncollect = false\n{more}"
    write(desk / "config.toml", text + extra)


def test_the_daemon_and_the_test_command_use_your_own(desk, tmp_path):
    said = tmp_path / "said"
    configure(desk, f'[notify.mine]\nuse = "my_notes:Note"\npath = "{said}"\non = ["daemon"]\n')
    assert "mine: sent" in run("notify", "Hello", "-w", desk).output
    run("up", "example", "-d", "-w", desk)
    run("down", "-w", desk)
    assert said.read_text().splitlines() == [
        "test|strata: test of mine|Hello",
        "daemon|strata started|example",
        "daemon|strata stopped|open positions stay open",
    ]
    configure(desk, f'[notify.mine]\nuse = "my_notes:Note"\npath = "{said}"\nbroken = true\n')
    assert CliRunner().invoke(app, ["notify", "-w", str(desk)]).exit_code == 1


@pytest.mark.parametrize(
    "text, problem",
    [
        ('[notify]\nuse = "desktop"\n', r"write \[notify.NAME\]"),
        ("[notify.a]\n", "needs use"),
        ('[notify.a]\nuse = "desktop"\non = ["everything"]\n', "on must be a list"),
        ('[notify.a]\nuse = "desktop"\non = "failed"\n', "on must be a list"),
        ('[notify.a]\nuse = "my_notes:Nobody"\n', "cannot load"),
        ('[notify.a]\nuse = "my_notes:Note"\n', "path"),
        ('[notify.a]\nuse = "my_notes:Silent"\n', "no method send"),
    ],
)
def test_mistakes_are_found_before_anything_starts(desk, text, problem, monkeypatch):
    monkeypatch.setattr(notify.shutil, "which", lambda name: name)
    configure(desk, text)
    with pytest.raises(ConfigError, match=problem):
        Workspace(desk).notifications()


def test_settings_of_the_same_name_replace_each_other(desk, tmp_path):
    write(
        tmp_path / "user" / "config.toml",
        '[notify.a]\nuse = "x:Y"\nkey = 1\n[notify.b]\nuse = "x:Z"\n',
    )
    configure(desk, '[notify.a]\nuse = "desktop"\n')
    found = settings.read(desk)["notify"]
    assert found == {"a": {"use": "desktop"}, "b": {"use": "x:Z"}}


def test_a_slow_or_broken_notifier_delays_nothing(tmp_path, monkeypatch, caplog):
    free, got = threading.Event(), []

    class Slow:
        def send(self, notice):
            free.wait(20)

    class Bad:
        def send(self, notice):
            raise RuntimeError("no")

    class Good:
        def send(self, notice):
            got.append(notice.title)

    made = {n: (c(), {"failed"}) for n, c in (("slow", Slow), ("bad", Bad), ("good", Good))}
    monkeypatch.setattr(notify, "build", lambda options, root: made)
    monkeypatch.setattr(notify._Channel, "most", 1000)
    tell = Notifications({}, tmp_path)
    tell.channels[0].waiting.maxsize = 5
    began = time.monotonic()
    for i in range(50):
        tell(Notice("failed", str(i)))
        tell(Notice("daemon", "not wanted"))
    assert time.monotonic() - began < 1
    tell.close(timeout=1)
    assert got == [str(i) for i in range(50)]
    assert "bad failed: RuntimeError: no" in caplog.text and "too slow" in caplog.text
    free.set()


def heard(model, times, limits=None, **kw):
    got, now = [], pd.Timestamp("2024-06-03 12:00Z")
    m = market(model)
    engine = Engine("t@paper", model, m, SimBroker(m.symbols, 1e5, now), Store(), limits,
                    tell=got.append, **kw)  # fmt: skip
    engine.resume(now)
    for time_ in times:
        engine.run_due(lambda t=time_: pd.Timestamp(t))
    return [(n.kind, n.title) for n in got], got


def test_what_is_told():
    close = "2024-06-03 20:06Z"
    assert heard(Hold(), [close])[0] == []
    assert heard(Hold(), ["2024-06-04 12:00Z"])[0] == [("failed", "t (paper): decide missed")]
    kinds, notices = heard(Broken(), [close])
    assert ("failed", "t (paper): decide failed") in kinds
    assert (notices[-1].deployment, notices[-1].mode) == ("t", "paper")
    assert ("failed", "t (paper): decide rejected") in heard(Greedy(), [close])[0]
    ruined = heard(Hold(), [close, "2024-06-04 20:06Z", "2024-06-20 20:06Z"],
                   Limits(max_drawdown=1e-6))[0]  # fmt: skip
    assert ("halted", "t (paper): halted") in ruined

    desk, got = Desk({"POOR": 0.1, "AAA": 0.1}), []
    desk.engine.tell = got.append
    desk.go("10:00")
    desk.broker.cancel()
    desk.go("10:01")
    assert [n.title for n in got] == [
        "t (paper): 1 orders rejected",
        "t (paper): 2 trades not completely filled",
    ]


def test_an_interrupted_decision_is_told_at_the_next_start():
    desk, got = Desk({"AAA": 0.1}), []
    desk.store.record("t@paper", "decide", pd.Timestamp("2024-06-03 14:00Z"), "started")
    e = desk.make()
    e.tell = got.append
    e.resume(pd.Timestamp("2024-06-03 14:05Z"))
    assert [n.title for n in got] == ["t (paper): decide interrupted"]


def test_an_outage_is_told_once_and_so_is_its_end(desk, monkeypatch):
    got, done, turns = [], threading.Event(), iter([1, 1, 1, 1, 0, 0])
    clock = iter(range(0, 10**6, 100))
    engine = (
        Workspace(desk)
        .deployment("example")
        .build_engine(Workspace(desk).store(), daemon.utcnow(), got.append)
    )

    def run_due(now):
        if next(turns):
            raise ConnectionError("no route")
        return True

    def sleep(*args):
        if turns.__length_hint__() == 0:
            done.set()

    engine.run_due = run_due
    monkeypatch.setattr(daemon, "_sleep", sleep)
    monkeypatch.setattr(daemon.time, "monotonic", lambda: next(clock))
    daemon._attend(Workspace(desk), engine, done)
    assert [n.title for n in got] == [
        "example (paper): data or broker cannot be reached", "example (paper): works again",
    ]  # fmt: skip


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_the_desktop_gets_texts_as_arguments(monkeypatch, platform):
    calls = []
    monkeypatch.setattr(notify.sys, "platform", platform)
    monkeypatch.setattr(notify.shutil, "which", lambda name: name)
    monkeypatch.setattr(subprocess, "run", lambda command, **kw: calls.append(command))
    text = '"; do shell script "x" <b>'
    Desktop().send(Notice("test", "Title", text))
    (command,) = calls
    assert command[0] == {"darwin": "osascript", "linux": "notify-send"}[platform]
    assert command[-2] == "Title" and not any("shell script" in part for part in command[:-1])
    assert command[-1] == (text if platform == "darwin" else text.replace("<b>", "&lt;b&gt;"))
    monkeypatch.setattr(notify.shutil, "which", lambda name: None)
    with pytest.raises(ConfigError, match="need the program"):
        Desktop()
