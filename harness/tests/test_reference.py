"""The compiled files of compile/tests/models, installed and run the way the harness runs models.

Rust and Python tests in compile/ check that they are what their scripts compile to, and every value
inside. Here their inputs come from feeds, and the weights have to be the same.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from strata_harness import Calendar, Connection, Pipes, places
from strata_harness.config import Workspace
from strata_harness.exported import Exported
from tests.test_places import run

strata = pytest.importorskip("strata")

FOLDER = Path(__file__).parents[2] / "compile" / "tests" / "models"
FILES = sorted(FOLDER.glob("*.sco"))
CAL = Calendar()
LAST = pd.Timestamp("2024-07-19")


def about(path):
    return json.loads(path.with_suffix(".json").read_text())


def daily(path):
    """Whether all inputs are daily bars. Those of others depend on the clock or the account."""
    pipes = about(path)["contents"]["recipe"]["pipes"].values()
    return all(pipe["every"] == "1D" and "from" not in pipe for pipe in pipes)


class Given:
    """A feed with the inputs of a reference model, one row for each session up to LAST."""

    freq = "1D"

    def __init__(self, fields, per, symbols):
        self.fields, self.per = tuple(fields), per
        rows = len(next(iter(fields.values())))
        sessions = CAL._hours.index[: CAL.number(LAST) + 1][-rows:]
        columns = symbols if per == "symbol" else [""]
        index = pd.MultiIndex.from_product([sessions, columns], names=["time", "symbol"])
        values = {name: np.array(table, dtype=float).ravel() for name, table in fields.items()}
        self.rows = pd.DataFrame(values, index=index).reset_index()
        if per == "market":
            self.rows = self.rows.drop(columns="symbol")

    def fetch(self, symbols, start, end):
        time = self.rows["time"].dt.tz_localize("UTC")
        return self.rows[(time >= start.normalize()) & (time <= end)]


@pytest.mark.parametrize("path", [p for p in FILES if daily(p)], ids=lambda path: path.stem)
def test_the_harness_gets_the_same_weights(path):
    wanted, data = about(path), path.read_bytes()
    contents, universe = wanted["contents"], wanted["contents"]["universe"]
    feeds = {
        name: Connection(Given(pipe["fields"], contents["recipe"]["pipes"][name]["per"], universe))
        for name, pipe in wanted["inputs"].items()
    }
    model = Exported(lambda model: Pipes(model, feeds, CAL), universe, CAL, strata.from_bytes(data))
    fitted, state = model.load(data), {}
    sessions = CAL._hours.index[: CAL.number(LAST) + 1][-len(wanted["decisions"]) :]
    networks = any(part["kind"] == "network" for part in contents["data"])
    for session, decision in zip(sessions, wanted["decisions"], strict=True):
        (now,) = fitted.when.times(CAL, session)
        ctx = SimpleNamespace(now=now, fitted=fitted, state=state, note="", recording=None)
        model.ready(ctx)
        weights = model.decide(ctx)
        active = [s for s, there in zip(universe, decision["active"], strict=True) if there]
        assert sorted(weights) == sorted(active)
        expected = dict(zip(universe, decision["weights"], strict=True))
        within = 1e-6 if networks else 1e-9
        assert weights == pytest.approx({s: expected[s] for s in active}, rel=within, abs=within)


def test_most_of_them_can_be_run_like_this():
    assert len([p for p in FILES if daily(p)]) >= 9


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.stem)
def test_every_one_can_be_installed_and_shown(path, tmp_path, monkeypatch):
    monkeypatch.setattr(places, "SYSTEM", tmp_path / "etc")
    monkeypatch.setenv("STRATA_HOME", str(tmp_path / "user"))
    run("new", tmp_path / "ws")
    ws = Workspace(tmp_path / "ws")
    contents = about(path)["contents"]
    said = run("install", path, "-w", ws.root).output
    assert "trained through 2024-06-28" in " ".join(said.split())
    assert (ws.root / "models" / path.name).read_bytes() == path.read_bytes()
    shown = run("show", path.stem, "--json", "-w", ws.root).output
    assert json.loads(shown) == contents
    shown = run("show", path.stem, "-w", ws.root).output
    assert f"decides {contents['recipe']['decide']}" in shown
    (ws.root / "deployments" / "new.toml").write_text(f'model = "{path.stem}"\n')
    assert ws.deployment("new").symbols == contents["universe"]
