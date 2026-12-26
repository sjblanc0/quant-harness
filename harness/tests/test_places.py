"""One command for everything, and files where a Unix system expects them."""

import json
import os
import re
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from strata_harness import daemon, installed, places, settings
from strata_harness.cli import _open, app
from strata_harness.config import ConfigError, Workspace
from strata_harness.templates import SETTINGS

strata = pytest.importorskip("strata")

RECIPE = """
name = "day-1"
decide = "daily at close+5m"
output.weights = "book"
pipes.bars = { fields = ["close"], per = "symbol", every = "1D" }
[layers]
r = { type = "return", of = "bars.close", bars = 2 }
book = { type = "long_short", of = "r", fraction = 0.5 }
"""


def run(*args, ok=True):
    result = CliRunner().invoke(app, [str(a) for a in args])
    if ok and result.exception:
        raise result.exception
    return result


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A user and a system that are not the real ones."""
    monkeypatch.setattr(places, "SYSTEM", tmp_path / "etc")
    monkeypatch.setattr(places, "SYSTEM_DATA", tmp_path / "var")
    monkeypatch.delenv("STRATA_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("sys.path", list(sys.path))
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    return tmp_path


@pytest.fixture
def root(monkeypatch):
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    calls = []
    for name in ("setgroups", "setgid", "setuid"):
        monkeypatch.setattr(os, name, lambda value, name=name: calls.append((name, value)))
    return calls


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def compiled(folder, through="2024-05-31", name="day-1"):
    path = folder / f"{name}-{through}.sco"
    text = RECIPE.replace("day-1", name)
    strata.build(tomllib.loads(text), universe=["A", "B"], through=through).save(path)
    return path


def test_compile_is_part_of_the_same_command(home):
    text = (
        'model(name="day-1", decide="daily at close+5m")\n'
        'bars = pipe("close", per="symbol", every="1D")\n'
        "output(weights=weights(rolling_mean(bars.close, 5)))\n"
    )
    script = write(home / "work" / "day-1.strata", text)
    symbols = write(home / "work" / "symbols.txt", "A B")
    how = ("compile", script, "--universe", symbols, "--through", "2024-05-31")
    assert "wrote   day-1.sco" in run(*how).output
    assert strata.load("day-1.sco").universe == ["A", "B"]
    old = run("compile", write(home / "work" / "day.toml", RECIPE), ok=False)
    assert old.exit_code == 1 and "end in .strata" in old.stderr
    assert "rolling_mean" in run("layers").output
    assert "strata compile" in run("compile", "--help").output
    script = write(
        home / "work" / "day-2.strata",
        'model(name="day-2", decide="daily at close+5m", universe=["A"], through="2024-05-31")\n'
        'bars = pipe("close", per="symbol", every="1D")\n'
        "output(weights=weights(rolling_mean(bars.close, 5)))\n",
    )
    assert "no problems found" in run("check", script).output
    assert "wrote   day-2.sco" in run("compile", script).output
    wrong = run(*how, "--data", "nothing", ok=False)
    assert wrong.exit_code == 1 and "NAME=FILE" in wrong.stderr


def test_without_root_everything_is_your_own(home):
    file = compiled(home)
    assert "trained through 2024-05-31." in run("install", file).output.replace("\n", " ")
    path = home / ".strata" / "models" / "day-1.sco"
    assert path.read_bytes() == file.read_bytes()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    write(home / ".strata" / "deployments" / "d.toml", 'model = "day-1"')
    assert "not started" in run("status").output
    records = home / ".strata"
    assert (records / "strata.db").exists() and stat.S_IMODE(records.stat().st_mode) == 0o700
    assert run("show", "day-1").output == strata.load(path).summary()
    assert json.loads(run("show", file, "--json").output)["through"] == "2024-05-31"
    with pytest.raises(ConfigError, match="used by d"):
        run("uninstall", "day-1")
    (home / ".strata" / "deployments" / "d.toml").unlink()
    run("uninstall", "day-1")
    assert not path.exists() and "No models" in run("models").output


def test_a_newer_file_replaces_the_installed_one(home):
    run("install", compiled(home))
    said = run("install", compiled(home, "2024-06-28")).output.replace("\n", " ")
    assert "trained through 2024-06-28, replacing 2024-05-31" in said
    folder = home / ".strata" / "models"
    assert [p.name for p in folder.iterdir()] == ["day-1.sco"]
    with pytest.raises(ConfigError):
        run("install", write(home / "bad.sco", "not a model"))
    assert strata.load(folder / "day-1.sco").through == "2024-06-28"
    with pytest.raises(ConfigError, match="cannot be a name"):
        run("install", compiled(home), "--as", "../elsewhere")


def test_root_installs_for_everyone_and_a_user_can_have_their_own(home, monkeypatch):
    with monkeypatch.context() as as_root:
        as_root.setattr(os, "geteuid", lambda: 0)
        run("install", compiled(home))
    everyone = home / "etc" / "models" / "day-1.sco"
    assert stat.S_IMODE(everyone.stat().st_mode) == 0o644
    mine = home / ".strata"
    assert installed.find("day-1", mine) == everyone
    run("install", compiled(home, "2024-06-28"))
    assert installed.find("day-1", mine) == mine / "models" / "day-1.sco"
    assert installed.find("day-1", home / "etc") == everyone  # the system ignores users
    assert [m.hidden for m in installed.installed(mine)] == [False, True]
    with pytest.raises(ConfigError, match="no model called 'other'"):
        installed.find("other", mine)


def test_a_command_finds_its_workspace(home, monkeypatch):
    assert places.find(None) == home / ".strata"
    (home / "work" / "deployments").mkdir()
    assert places.find(None) == home / "work"
    assert Workspace(places.find(None)).data == home / "work" / ".strata"
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    assert places.find(None) == home / "etc"  # never whatever folder root happens to be in


def test_settings_go_from_the_system_to_the_deployment(home):
    write(
        home / "etc" / "config.toml",
        '[defaults]\ngrace = "3m"\ncash = 5\n[defaults.data]\nuse = "alpaca"\nlive = true\n'
        "[defaults.limits]\nmax_gross = 1.0\nmax_weight = 0.1\n",
    )
    mine = home / ".strata"
    write(
        mine / "config.toml",
        '[defaults]\ncash = 6\n[defaults.data]\nuse = "parquet"\npath = "bars"\n'
        "[defaults.limits]\nmax_weight = 0.2\n[ui]\nport = 9000\n",
    )
    file = write(mine / "deployments" / "d.toml", 'model = "m:M"\nsymbols = ["A"]\ncash = 7')
    d = Workspace(mine).deployment("d")
    assert (d.grace, d.cash, d.limits) == ("3m", 7, {"max_gross": 1.0, "max_weight": 0.2})
    assert d.data == {"use": "parquet", "path": str(mine / "bars")}  # nothing left of alpaca
    assert settings.read(mine)["ui"] == settings.UI | {"port": 9000}

    write(home / "etc" / "deployments" / "d.toml", file.read_text())
    d = Workspace(home / "etc").deployment("d")
    assert d.data == {"use": "alpaca", "live": True} and d.limits["max_weight"] == 0.1


@pytest.mark.parametrize(
    "text, message",
    [
        ('[defaults]\nmode = "live"', r"cannot set \['mode'\]"),
        ("[default]\ncash = 1", "unknown setting 'default'"),
        ("[defaults]\nlimits = 1", "must be a table"),
        ("cash =", "config.toml"),
        ("[ui]\nenabled = 1", "true or false"),
        ("[ui]\nport = 70000", "0 to 65535"),
        ('[ui]\ntheme = "blue"', "one of auto, light, dark"),
        ("[ui]\nrefresh = 0", "1 to 3600"),
        ("[ui]\ntop = 7", "one of 5, 10"),
        ('[ui]\nrank_by = "luck"', "one of sharpe"),
        ('[ui]\ntimezone = "Mars/Base"', "America/New_York"),
        ("[ui]\ntitle = 1", "must be text"),
        ("[storage]\nlimit = 10", "must be text"),
        ('[storage]\nlimit = "10 apples"', "a size such as"),
        ('[storage]\nevery = "1s"', '"5m" or longer'),
        ('[storage]\ncollect = "yes"', "true or false"),
    ],
)
def test_mistakes_in_the_settings_are_explained_and_do_not_stop_a_halt(home, text, message):
    mine = home / ".strata"
    write(mine / "config.toml", text)
    write(mine / "deployments" / "d.toml", 'model = "m:M"\nsymbols = ["A"]')
    with pytest.raises(ConfigError, match=message):
        Workspace(mine).deployments()
    run("halt", "d")
    assert Workspace(mine).store().get("d@paper", "halted")


def test_the_documented_settings_are_the_real_ones(home):
    text = (Path(__file__).parents[2] / "docs" / "configuration.md").read_text()
    shown = text.split("## `config.toml`")[1].split("```toml\n")[1].split("```")[0]
    commented = "\n".join(re.sub(r"^# (?=\w+ = |\[)", "", x) for x in SETTINGS.splitlines())
    for example in (shown, commented):
        write(home / ".strata" / "config.toml", example)
        found = settings.read(home / ".strata")
        assert (
            found["ui"] | {"title": ""} == settings.UI
            and found["defaults"]["limits"]["max_gross"] == 1.0
        )
    assert set(found["defaults"]) == settings.DEFAULTS
    assert found["storage"] == settings.STORAGE | {"path": "/mnt/disk/strata"}
    for key in settings.STORAGE:
        assert f"| `{key}` |" in text.split("### `[storage]`")[1].split("### ")[0]
    for key in settings.UI:  # each one is in the template and in the reference
        assert re.search(rf"^{key} = ", commented, re.M) and f"| `{key}` |" in text


def test_init_keeps_what_is_there(home):
    run("init")
    mine = home / ".strata"
    assert settings.read(mine) == {
        "defaults": {},
        "ui": settings.UI,
        "storage": settings.STORAGE,
        "notify": {},
    }  # all of it is commented out
    write(mine / "config.toml", "[ui]\nport = 9000\n")
    run("init")
    assert "9000" in (mine / "config.toml").read_text()
    assert (mine / "deployments").is_dir() and (home / ".strata").is_dir()


def test_root_becomes_the_owner_of_the_records(home, root, monkeypatch):
    (home / "etc").mkdir()
    (home / "var").mkdir()
    owner = (home / "var").stat()
    _open(None)
    if owner.st_uid:  # the tests may run as root themselves
        assert root == [("setgroups", []), ("setgid", owner.st_gid), ("setuid", owner.st_uid)]
    root.clear()
    _open(home / "work")
    assert root == []


def test_records_of_somebody_else_are_refused(home, monkeypatch):
    (home / "etc").mkdir()
    (home / "var").mkdir()
    allowed = os.access
    var = home / "var"
    monkeypatch.setattr(os, "access", lambda path, *a: path != var and allowed(path, *a))
    with pytest.raises(ConfigError, match="belongs to .* sudo"):
        run("status", "-w", home / "etc")


def test_old_records_are_not_passed_over(home):
    (home / "work" / "deployments").mkdir()
    (home / "work" / ".harness").mkdir()
    with pytest.raises(ConfigError, match="mv .harness .strata"):
        run("status")


def test_what_an_earlier_version_kept_for_a_user_is_not_passed_over(home):
    old = write(home / ".config" / "strata" / "deployments" / "d.toml", 'model = "m:M"')
    write(home / ".local" / "state" / "strata" / "strata.db", "")
    for command in (["status"], ["init"], ["models"], ["install", compiled(home)]):
        with pytest.raises(ConfigError, match="earlier version") as said:
            run(*command)
    assert not (home / ".strata").exists()
    subprocess.run(str(said.value).split("then: ")[1], shell=True, check=True)
    assert (home / ".strata" / "strata.db").exists() and not old.exists()
    assert places.find(None) == home / ".strata"


def test_a_user_can_keep_everything_elsewhere(home, monkeypatch):
    monkeypatch.setenv("STRATA_HOME", str(home / "disk" / "strata"))
    run("init")
    assert places.data(places.find(None)) == home / "disk" / "strata"
    assert not (home / ".strata").exists()
    monkeypatch.setenv("STRATA_HOME", "relative")
    with pytest.raises(ConfigError, match="absolute"):
        run("status")


def test_nobody_else_can_read_the_folder_of_a_user(home):
    (home / ".strata").mkdir(mode=0o755)
    (home / ".strata").chmod(0o755)
    run("install", compiled(home))
    assert stat.S_IMODE((home / ".strata").stat().st_mode) == 0o700


def test_a_home_folder_is_not_a_workspace(home, monkeypatch):
    (home / "deployments").mkdir()  # of something else, perhaps
    monkeypatch.chdir(home)
    assert places.find(None) == home / ".strata"
    with pytest.raises(ConfigError, match="cannot be a workspace"):
        run("status", "-w", home)


def test_the_daemon_of_a_user(home):
    mine = home / ".strata"
    write(
        mine / "deployments" / "d.toml",
        'model = "strategies.cash:Cash"\nsymbols = ["A"]\ncalendar = "24/7"\n'
        '[data]\nuse = "synthetic"\nfreq = "1m"',
    )
    write(
        mine / "strategies" / "cash.py",
        "from strata_harness import Model, intraday\n"
        "class Cash(Model):\n    when = intraday('1m')\n    def decide(self, ctx):\n"
        "        return {}\n",
    )
    write(mine / "config.toml", "[ui]\nport = 0\n")
    run("up", "-d")
    try:
        assert daemon.running_pid(Workspace(mine))
        assert "Daemon running" in run("status").output
    finally:
        assert "Stopped" in run("down").output
    assert (home / ".strata" / "daemon.log").exists()
