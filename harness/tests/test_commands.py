"""Commands that look at a workspace or change what a deployment does next."""

import logging
import os
from pathlib import Path

import pandas as pd
import pytest
from rich.console import Console

from strata_harness import cli, daemon, places
from strata_harness.broker import Fill, Order
from strata_harness.config import ConfigError, Deployment, Workspace, load_object
from tests.test_places import run

strata = pytest.importorskip("strata")

REFERENCE = Path(__file__).parents[2] / "compile" / "tests" / "models"
KEY = "example@paper"


def at(text):
    return pd.Timestamp(text, tz="UTC")


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setattr(places, "SYSTEM", tmp_path / "etc")
    monkeypatch.setenv("STRATA_HOME", str(tmp_path / "user"))
    monkeypatch.setattr(cli, "out", Console(highlight=False, width=200))  # so that no cell wraps
    run("new", tmp_path / "ws")
    return Workspace(tmp_path / "ws")


def say(ws, *args):
    return " ".join(run(*args, "-w", ws.root).output.split())


def write(ws, name, text):
    (ws.root / "deployments" / f"{name}.toml").write_text(text)


# Compiled models -------------------------------------------------------------------------------


def test_a_model_in_use_is_not_removed(ws):
    run("install", REFERENCE / "trees.sco", "-w", ws.root)
    write(ws, "user", 'model = "trees"\n')
    with pytest.raises(ConfigError, match="used by user"):
        run("uninstall", "trees", "-w", ws.root)
    (ws.root / "deployments" / "user.toml").unlink()
    assert "Removed" in say(ws, "uninstall", "trees")
    for name in ("trees", "../trees"):
        with pytest.raises(ConfigError, match="no model called"):
            run("uninstall", name, "-w", ws.root)


def test_the_list_of_models_shows_what_is_damaged(ws):
    assert "No models are installed" in say(ws, "models")
    (ws.root / "models" / "bad.sco").write_bytes(b"\x89STRATA\n and then nothing")
    assert "damaged" in say(ws, "models")


def test_what_is_no_model_is_not_installed(ws, tmp_path):
    (tmp_path / "text.sco").write_text("model(name='x')")
    with pytest.raises(ConfigError, match="text, not a compiled model"):
        run("install", tmp_path / "text.sco", "-w", ws.root)
    with pytest.raises(ConfigError, match="cannot be a name"):
        run("install", REFERENCE / "trees.sco", "--as", "a/b", "-w", ws.root)
    assert not list((ws.root / "models").glob("*.sco"))


# What a deployment does ------------------------------------------------------------------------


def test_status_says_how_it_goes(ws):
    assert "Daemon stopped" in say(ws, "status") and "not started" in say(ws, "status")
    store = ws.store()
    store.record(KEY, "decide", at("2024-06-03 20:05"), "done")
    assert "decide done" in say(ws, "status")
    store.set(KEY, "trouble", "OSError: no connection")
    assert "no connection" in say(ws, "status")
    store.set(KEY, "halted", "by hand")
    assert "halted: by hand" in say(ws, "status")


def test_the_log_shows_the_newest_first(ws):
    for day in (3, 4, 5):
        ws.store().record(KEY, "decide", at(f"2024-06-0{day} 20:05"), "done", f"day {day}")
    said = say(ws, "log", "example", "-n", 2)
    assert "day 3" not in said and "day 4" in said and "day 5" in said
    assert "16:05" in said  # the time at the exchange


def test_orders_show_what_they_lost(ws):
    assert "No orders yet" in say(ws, "orders", "example")
    store = ws.store()
    store.add_order(KEY, Order("o1", at("2024-06-03 20:05"), "AAA", 10, 100.0), "sent")
    store.update_order("o1", "filled", 10, 100.5)
    store.add_order(KEY, Order("o2", at("2024-06-03 20:05"), "BBB", 5, 10.0), "rejected", "[why]")
    said = say(ws, "orders", "example")
    assert "+50.0" in said and "Average shortfall: +50.0 basis points" in said
    assert "rejected: [why]" in said  # and not read as a colour


def test_going_back_to_an_older_model(ws):
    store = ws.store()
    with pytest.raises(ConfigError, match="no older model"):
        run("rollback", "example", "-w", ws.root)
    for day in (1, 2, 3):
        store.save_fit(KEY, at(f"2024-06-0{day}"), f"model {day}")
    versions = [version for version, _ in store.fits(KEY)]
    assert "in charge" in say(ws, "versions", "example")
    run("rollback", "example", "-w", ws.root)
    assert store.get(KEY, "active") == versions[1]
    run("rollback", "example", "-w", ws.root)
    assert store.get(KEY, "active") == versions[2]
    with pytest.raises(ConfigError, match="no older model"):
        run("rollback", "example", "-w", ws.root)
    run("rollback", "example", "--to", versions[0], "-w", ws.root)
    assert store.get(KEY, "active") == versions[0]
    with pytest.raises(ConfigError, match="does not keep never"):
        run("rollback", "example", "--to", "never", "-w", ws.root)


def test_resuming_measures_losses_from_here(ws):
    store = ws.store()
    run("halt", "example", "--reason", "a test", "-w", ws.root)
    assert store.get(KEY, "halted") == "a test"
    store.set(KEY, "peak", 100.0)
    store.add_equity(KEY, [(at("2024-06-03"), 80.0)])
    run("resume", "example", "-w", ws.root)
    assert store.get(KEY, "halted") is None and store.get(KEY, "peak") == 80.0


def test_closing_everything_asks_first(ws):
    with pytest.raises(ConfigError, match="nothing to close"):
        run("flatten", "example", "-w", ws.root)
    daemon.tick(ws, [ws.deployment("example")])
    ws.store().set(KEY, "positions", {"AAA": 5.0, "BBB": 0.0})
    refused = run("flatten", "example", "-w", ws.root, ok=False)  # nobody answers
    assert refused.exit_code == 1 and "AAA 5" in refused.output and "BBB" not in refused.output
    assert ws.store().get(KEY, "halted") is None
    assert "on paper" in say(ws, "flatten", "example", "--yes")
    assert ws.store().get(KEY, "halted") == "flattened by hand"


def test_only_what_can_be_fitted_is_refitted(ws):
    write(ws, "still", 'model = "models.example:AboveAverage"\nsymbols = ["AAA"]\n')
    with pytest.raises(ConfigError, match="nothing to fit"):
        run("refit", "still", "-w", ws.root)
    run("install", REFERENCE / "trees.sco", "-w", ws.root)
    write(ws, "trees", 'model = "trees"\n[data]\nuse = "synthetic"\n')
    assert "refits within a minute" in say(ws, "refit", "trees")
    assert ws.store().get("trees@paper", "refit") is True


def test_backtests_are_listed_by_name(ws):
    assert "No backtests yet" in say(ws, "backtests")
    run("backtest", "example", "--start", "2024-05-01", "--end", "2024-06-28", "-w", ws.root)
    assert "2024-05-01" in say(ws, "backtests", "example")
    assert "No backtests yet" in say(ws, "backtests", "other")


def test_up_runs_in_the_foreground_unless_told_otherwise(ws, monkeypatch):
    ran = []
    monkeypatch.setattr(daemon, "run", lambda *args: ran.append(args))
    monkeypatch.setattr(logging, "basicConfig", lambda **_: None)
    run("up", "example", "-w", ws.root)
    ((_, (deployment,), live),) = ran
    assert deployment.name == "example" and live is False


def test_a_daemon_that_cannot_start_says_why(ws):
    write(ws, "bad", 'model = "models.nope:Nope"\nsymbols = ["AAA"]\n')
    with pytest.raises(ConfigError, match="(?s)could not start.*nope"):
        run("up", "bad", "-d", "-w", ws.root)
    assert daemon.running_pid(ws) is None


def test_down_without_a_daemon(ws):
    assert "Nothing was running" in say(ws, "down")


# Mistakes --------------------------------------------------------------------------------------


def test_problems_are_said_without_a_traceback(monkeypatch, capsys):
    def fails(problem):
        def app():
            raise problem

        monkeypatch.setattr(cli, "app", app)
        with pytest.raises(SystemExit) as end:
            cli.main()
        assert end.value.code == 1
        return capsys.readouterr().err

    assert fails(ConfigError("what [is] wrong")) == "what [is] wrong\n"
    denied = PermissionError(13, "denied", "/etc/strata/x")
    assert "/etc/strata/x: permission denied; it may need sudo" in fails(denied)


def test_a_new_workspace_never_overwrites(tmp_path, ws):
    with pytest.raises(ConfigError, match="is not empty"):
        run("new", ws.root)
    (tmp_path / "empty").mkdir()
    run("new", tmp_path / "empty")
    assert (tmp_path / "empty" / "deployments").is_dir()


@pytest.mark.parametrize(
    "path, message",
    [
        ("models", "should look like"),
        ("models.example:Nope", "cannot load"),
        ("no_such_module:Name", "cannot load"),
    ],
)
def test_names_of_code_are_explained(path, message):
    with pytest.raises(ConfigError, match=message):
        load_object(path)


EXAMPLE = 'model = "models.example:AboveAverage"\nsymbols = ["AAA", "BBB"]\n'


@pytest.mark.parametrize(
    "text, message",
    [
        ("model = ", "Invalid value"),
        (EXAMPLE + 'name = "a b"', "may only use letters"),
        (EXAMPLE + "record = -1", "record must be"),
        (EXAMPLE + "record = true", "record must be"),
        (EXAMPLE + 'warm_up = "soon"', "warm_up must be"),
        (EXAMPLE + 'warm_up = "-5D"', "warm_up must be"),
        (EXAMPLE.replace('["AAA", "BBB"]', "[]"), "without repeats"),
        (EXAMPLE.replace('["AAA", "BBB"]', '"nowhere.txt"'), "cannot read symbols"),
        (EXAMPLE + '[feeds.p]\nuse = "synthetic"', "others use"),
    ],
)
def test_mistakes_in_a_deployment(ws, text, message):
    write(ws, "bad", text)
    with pytest.raises(ConfigError, match=message):
        Deployment.read(ws.root / "deployments" / "bad.toml")


@pytest.mark.parametrize(
    "text, message",
    [
        ('[refit]\nrun = "python train.py"', "run is for .sco models"),
        ("[refit]\nsize = 5", "need a trainer"),
        ('[refit]\nuse = "models.example:Nope"', "cannot load"),
    ],
)
def test_mistakes_in_what_a_model_is_built_from(ws, text, message):
    write(ws, "bad", EXAMPLE + text)
    with pytest.raises(ConfigError, match=message):
        ws.deployment("bad").build_model()


def test_a_class_that_is_no_model(ws):
    write(ws, "bad", 'model = "pathlib:Path"\nsymbols = ["AAA"]\n')
    with pytest.raises(ConfigError, match="is not a strata_harness.Model"):
        ws.deployment("bad").build_model()


def test_symbols_can_come_from_a_file(ws):
    (ws.root / "symbols.txt").write_text("AAA BBB\nCCC\n")
    write(ws, "many", EXAMPLE.replace('["AAA", "BBB"]', '"symbols.txt"'))
    assert ws.deployment("many").symbols == ["AAA", "BBB", "CCC"]


def test_two_deployments_need_two_names(ws):
    write(ws, "one", EXAMPLE + 'name = "same"')
    write(ws, "two", EXAMPLE + 'name = "same"')
    with pytest.raises(ConfigError, match="two deployments are called"):
        ws.deployments()
    with pytest.raises(ConfigError, match="two deployments are called"):
        ws.deployment("same")
    assert ws.deployment("example").name == "example"  # the others still work
    with pytest.raises(ConfigError, match="no deployment called 'other'.*have: example"):
        ws.deployment("other")


def test_records_are_private(ws):
    ws.store()
    assert os.stat(ws.data).st_mode & 0o077 == 0


def test_fills_and_orders_of_two_modes_stay_apart(ws):
    ws.store().add_fills("example@live", [Fill("f", at("2024-06-03"), "AAA", 1, 1.0)])
    assert ws.store().rows("fills", KEY) == []
