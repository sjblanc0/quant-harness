"""Refitting: any trainer, swapped in without holding up trading, with old models kept."""

import threading

import pandas as pd
import pytest

from strata_harness import Model, daily
from strata_harness.config import ConfigError, Deployment
from strata_harness.data import StaleData
from strata_harness.store import Store
from tests.test_engine import Clock, engine

BEGIN = "2024-06-03 19:00Z"


class Learner(Model):
    when = daily(at="close+5m")
    refit = daily(at="close+5m")
    window = "30D"

    def __init__(self):
        self.n, self.used, self.gate, self.fail = 0, [], None, False

    def fit(self, ctx):
        self.counter.append(ctx.now)
        if self.gate:
            self.gate.wait(20)
        if self.fail:
            raise RuntimeError("did not converge")
        return len(self.counter)

    def decide(self, ctx):
        self.used.append(ctx.fitted)
        return {"AAA": 1.0}


def learner():
    model = Learner()
    model.counter = []
    return model


def run(e, *days, at="20:06"):
    for day in days:
        e.run_due(Clock(f"2024-06-{day} {at}Z"))


def test_each_decision_uses_the_newest_model_and_only_some_are_kept():
    model, store = learner(), Store()
    e = engine(model, store, Clock(BEGIN))
    e.keep = 3
    run(e, "03", "04", "05", "06", "07")
    assert model.used == [2, 3, 4, 5, 6]  # 1 was the fit at the start
    versions = [v[:10] for v, _ in store.fits("t@paper")]
    assert versions == ["2024-06-07", "2024-06-06", "2024-06-05"]


def test_slow_training_never_costs_a_decision():
    model, store = learner(), Store()
    e = engine(model, store, Clock(BEGIN))
    run(e, "03")
    model.gate, e.grace = threading.Event(), pd.Timedelta("100ms")
    e.run_due(lambda: pd.Timestamp("2024-06-04 20:05Z"))
    assert model.used == [2, 2]  # still the old model
    assert store.status("t@paper", "fit", pd.Timestamp("2024-06-04 20:05Z")) == "started"
    model.gate.set()
    e.wait()
    done = store.status("t@paper", "fit", pd.Timestamp("2024-06-04 20:05Z"))
    assert (e.fitted, done) == (3, "done")


def test_a_failed_fit_keeps_the_current_model():
    model, store = learner(), Store()
    e = engine(model, store, Clock(BEGIN))
    run(e, "03")
    model.fail = True
    run(e, "04")
    assert model.used == [2, 2]
    failed = [r for r in store.rows("events", "t@paper") if r["status"] == "failed"]
    assert "did not converge" in failed[0]["detail"]


def test_rolling_back_lasts_until_the_next_refit():
    model, store = learner(), Store()
    model.refit = daily(at="close+5m", every=2)
    e = engine(model, store, Clock(BEGIN))
    run(e, "03", at="19:01")
    run(e, "03", "04", "05")
    first = store.fits("t@paper")[-1][0]
    store.set("t@paper", "active", first)
    before = len(model.counter)
    run(e, "06", "07")
    used = model.used[-2:]
    assert 1 in used and len(model.counter) == before + 1 and max(used + [e.fitted]) == before + 1


def test_a_fit_cut_off_by_a_crash_is_done_again(tmp_path):
    store = Store(tmp_path / "h.db")
    engine(learner(), store, Clock(BEGIN))
    store.record("t@paper", "fit", pd.Timestamp(BEGIN), "started")
    model = learner()
    e = engine(model, store, Clock("2024-06-03 19:30Z"))
    e.run_due(Clock("2024-06-03 19:30Z"))
    assert len(model.counter) == 1 and e.fitted == 1


class Trainer:
    when = daily(at="close+1m")

    def __init__(self, level=1):
        self.level = level

    def fit(self, ctx):
        return self.level


def test_a_trainer_plugs_in_from_the_settings():
    def build(**refit):
        return Deployment("d", "tests.models:Hold", ["AAA"], refit=refit)

    d = build(use="tests.test_refit:Trainer", level=7, keep=2)
    e = d.build_engine(Store(), pd.Timestamp(BEGIN))
    assert (e.model.fit(None), e.model.refit.label, e.keep) == (7, "daily at close+1m", 2)
    with pytest.raises(ConfigError, match="need a trainer"):
        build(level=7).build_model()


def test_a_decision_waits_for_an_input_that_is_late():
    class Waits(Model):
        when = daily(at="open-30m")
        window = "30D"
        arrived = False

        def ready(self, ctx):
            if not self.arrived:
                raise StaleData("the table is not there yet")

        def decide(self, ctx):
            return {"AAA": 1.0}

    model, store = Waits(), Store()
    e = engine(model, store, Clock("2024-06-03 21:00Z"))
    assert e.run_due(Clock("2024-06-04 13:01Z")) is False
    assert store.rows("events", "t@paper") == []
    model.arrived = True
    assert e.run_due(Clock("2024-06-04 13:05Z"))
    assert store.rows("events", "t@paper")[0]["status"] == "done"
