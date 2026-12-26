"""Recorded decisions: complete, limited in number, and the same when they run again."""

import tomllib

import numpy as np
import pandas as pd
import pytest
import strata
from typer.testing import CliRunner

from strata_harness.cli import app
from strata_harness.config import ConfigError, Workspace
from strata_harness.replay import Recording, replay, unpack
from tests.test_engine import Clock
from tests.test_exported import SYMBOLS, Bars, deployment, last, publish, start

OPENS = pd.Timestamp("2024-06-03 13:30Z")


def trade(root, until="2024-06-03 15:31Z", text=""):
    """A morning of decisions, every half hour from 14:00."""
    store = Workspace(root).store()
    engine = start(deployment(root, text), store)
    for at in pd.date_range("2024-06-03 14:01Z", until, freq="30min"):
        engine.run_due(Clock(at))
    return engine


def command(root, *words):
    done = CliRunner().invoke(app, ["replay", "m", "-w", str(root), *words])
    assert done.exception is None or isinstance(done.exception, (SystemExit, ConfigError))
    return done


def test_a_decision_comes_out_the_same_without_its_file_and_feeds(tmp_path, monkeypatch):
    publish(tmp_path)
    engine = trade(tmp_path)
    (tmp_path / "models" / "m" / "2024-05-31.sco").unlink()
    monkeypatch.setattr(Bars, "fetch", None)
    times = engine.store.recordings(engine.key)
    assert [t[11:16] for t in times] == ["15:30", "15:00", "14:30", "14:00"]
    for at in times:
        again = replay(engine.store, engine.key, at)
        assert again.same and again.through == "2024-05-31"
        assert list(again.layers.columns) == ["r", "book"] and list(again.layers.index) == SYMBOLS
    held = {s: w for s, w in replay(engine.store, engine.key, times[0]).weights.items() if w}
    assert held == engine.store.get(engine.key, "targets") and len(held) == 2
    engine.store.db.execute("UPDATE recordings SET weights = '{}'")
    assert not replay(engine.store, engine.key, times[0]).same


def test_only_so_many_are_kept_and_models_only_as_long_as_they_are_used(tmp_path):
    publish(tmp_path)
    engine = trade(tmp_path, text="record = 2")
    models = "SELECT count(*) FROM recorded_models"
    assert len(engine.store.recordings(engine.key)) == 2
    assert engine.store.db.execute(models).fetchone()[0] == 1
    publish(tmp_path, "2024-06-03")
    engine.run_due(Clock("2024-06-04 14:01Z"))
    assert engine.store.db.execute(models).fetchone()[0] == 2  # the old one, for an old decision
    engine.run_due(Clock("2024-06-04 14:31Z"))
    assert engine.store.db.execute(models).fetchone()[0] == 1
    engine.store.clear(engine.key)
    assert engine.store.recordings(engine.key) == []


def test_recording_can_be_off_and_never_gets_in_the_way(tmp_path, monkeypatch):
    publish(tmp_path)
    engine = trade(tmp_path, "2024-06-03 14:01Z", "record = 0")
    assert last(engine)[1] == "done" and engine.store.recordings(engine.key) == []
    engine.record = 5
    monkeypatch.setattr("strata_harness.replay.np.savez_compressed", None)
    engine.run_due(Clock("2024-06-03 14:31Z"))
    assert last(engine)[:2] == ("14:30", "done") and engine.store.recordings(engine.key) == []
    for wrong in ("-1", "true", '"all"'):
        with pytest.raises(ConfigError, match="record must be"):
            deployment(tmp_path, f"record = {wrong}")


def test_a_decision_that_was_not_made_can_be_looked_at(tmp_path, monkeypatch):
    publish(tmp_path, rule="skip_decision")
    monkeypatch.setattr(Bars, "lost", {"AAA": str(OPENS + pd.Timedelta("20min"))})
    engine = trade(tmp_path, "2024-06-03 14:01Z")
    assert last(engine)[1:] == ("held", "bars: no data for some symbols")
    shown = command(tmp_path).output
    assert "did not decide" in shown and "1 sat out" in shown


def test_the_command(tmp_path):
    publish(tmp_path)
    deployment(tmp_path)
    assert "no recorded decisions" in str(command(tmp_path).exception)
    trade(tmp_path)
    newest = command(tmp_path).output
    assert "Jun 03 11:30" in newest and "same weights" in newest and "2 of 4 symbols" in newest
    earlier = command(tmp_path, "--at", "2024-06-03 10:45", "--symbol", "BBB").output
    assert "Jun 03 10:30" in earlier and "BBB" in earlier and "book" in earlier
    assert "10:30" in command(tmp_path, "--at", "2024-06-03T14:45Z").output
    assert "4 of 4 decisions came out the same" in command(tmp_path, "--all").output
    command(tmp_path, "--csv", str(tmp_path / "all.csv"))
    table = pd.read_csv(tmp_path / "all.csv", index_col="symbol")
    assert list(table.columns) == ["r", "book", "weight"] and len(table) == 4
    for words, message in (
        (("--at", "2024-01-01"), "no recorded decision up to"),
        (("--at", "yesterday-ish"), "use a time such as"),
        (("--symbol", "ZZZ"), "does not trade ZZZ"),
    ):
        assert message in str(command(tmp_path, *words).exception)
    Workspace(tmp_path).store().db.execute("UPDATE recordings SET weights = '{}'")
    assert "Not the weights" in command(tmp_path).output
    assert command(tmp_path, "--all").exit_code == 1


def test_a_recording_has_no_more_than_the_model_looks_at():
    recipe = """
name = "m"
decide = "every 5m"
pipes.p = { fields = ["x"], per = "symbol", every = "1m" }
layers.r = { type = "return", of = "p.x", bars = 3 }
layers.old = { type = "past_sessions_mean", of = "p.x", sessions = 2 }
layers.v = { type = "difference", of = ["r", "old"] }
layers.w = { type = "long_short", of = "v", fraction = 0.34 }
output.weights = "w"
"""
    short = recipe.replace(
        'type = "past_sessions_mean", of = "p.x", sessions = 2', 'type = "log", of = "p.x"'
    )
    x = 100 + np.random.default_rng(0).normal(size=(60, 3))
    x[50:58, 1] = np.nan  # its last four bars go further back
    view = {"p": {"x": x, "session": np.arange(60) // 10}}
    for text, rows in ((recipe, 30), (short, 12)):
        model = strata.build(tomllib.loads(text), universe=["A", "B", "C"], through="2024-06-28")
        kept, _ = unpack(Recording(model.to_bytes(), view).pack())
        assert len(kept["p"]["x"]) == rows
        for name, values in model.layers(view).items():
            np.testing.assert_array_equal(model.layers(kept)[name], values)
