"""Bundles: one checked file format, and versions that swap in like any other refit."""

import zipfile

import numpy as np
import pandas as pd
import pytest

from strata_harness import Bundle, Bundles, Model, backtest, daily
from strata_harness.config import ConfigError, Deployment
from strata_harness.store import Store
from tests.test_engine import Clock, engine, market

MODEL = "tests.test_bundle:Linear"
BEGIN = "2024-06-03 12:00Z"


def bundle(through, level=1.0, **more):
    x = np.arange(6.0).reshape(3, 2)
    files = {"coef.npy": np.array([level, 0.0]), "check_inputs.npy": x}
    files |= {"check_outputs.npy": x @ files["coef.npy"], "trees.txt": "tree 1"}
    return Bundle(
        "m", MODEL, through, universe=["AAA", "BBB"], features=["a", "b"], files=files, **more
    )


class Linear(Model):
    when = daily(at="open-30m")
    window = "10D"

    def __init__(self):
        self.loads, self.used = [], []

    def load(self, fitted):
        coef = fitted.array("coef.npy")
        fitted.verify(lambda x: x @ coef)
        self.loads.append(fitted.through)
        return coef

    def decide(self, ctx):
        self.used.append(float(ctx.fitted[0]))
        return {"AAA": 0.1}


def test_everything_comes_back_as_it_was(tmp_path):
    table = pd.DataFrame({"s": ["x", "y"], "v": [1.0, 2.0]})
    files = {"t.parquet": table, "raw.bin": b"\x00\x01", "a.npy": np.ones((2, 3), "f4")}
    made = Bundle("m", MODEL, "2024-06-03", params={"h": 30}, features=["b", "a"], files=files)
    back = Bundle.read(made.publish(tmp_path))
    assert back == made and back.features == ["b", "a"] and back.params == {"h": 30}
    pd.testing.assert_frame_equal(back.table("t.parquet"), table)
    assert back.bytes("raw.bin") == b"\x00\x01" and back.array("a.npy").dtype == "f4"
    assert [p.name for p in tmp_path.iterdir()] == ["2024-06-03.bundle"]
    with pytest.raises(KeyError, match="it has"):
        back.array("b.npy")


def test_damaged_and_foreign_files_are_refused(tmp_path):
    path = bundle("2024-06-03").publish(tmp_path)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError, match="complete bundle"):
        Bundle.read(path)
    path.write_bytes(data)
    changed = tmp_path / "changed.bundle"
    with zipfile.ZipFile(path) as old, zipfile.ZipFile(changed, "w") as new:
        for name in old.namelist():
            new.writestr(name, b"tree 2" if name == "trees.txt" else old.read(name))
    with pytest.raises(ValueError, match="trees.txt is damaged"):
        Bundle.read(changed)


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (dict(name="a/b"), ValueError),
        (dict(through="June"), ValueError),
        (dict(model="Linear"), ValueError),
        (dict(files={"../x.txt": "x"}), ValueError),
        (dict(files={"x.npy": [1, 2]}), TypeError),
        (dict(files={"x.npy": np.array([{}], dtype=object)}), ValueError),  # would need pickle
    ],
)
def test_what_cannot_be_bundled(bad, error):
    with pytest.raises(error):
        Bundle(**{"name": "m", "model": MODEL, "through": "2024-06-03", **bad})


def linear(folder):
    model = Linear()
    trainer = Bundles(str(folder))
    model.fit, model.refit = trainer.fit, trainer.when
    return model


def test_a_new_version_takes_over_once_and_a_rollback_stands(tmp_path):
    bundle("2024-05-31", 1.0).publish(tmp_path)
    model, store = linear(tmp_path), Store()
    e = engine(model, store, Clock(BEGIN))
    e.run_due(Clock("2024-06-03 13:01Z"))
    assert model.used == [1.0]
    bundle("2024-06-03", 2.0).publish(tmp_path)
    e.run_due(Clock("2024-06-04 12:45Z"))
    e.run_due(Clock("2024-06-04 13:01Z"))
    assert model.used[-1] == 2.0 and len(store.fits("t@paper")) == 2
    store.set("t@paper", "active", store.fits("t@paper")[1][0])
    e.run_due(Clock("2024-06-05 12:45Z"))  # looks again and finds nothing new
    e.run_due(Clock("2024-06-05 13:01Z"))
    assert model.used[-1] == 1.0 and len(store.fits("t@paper")) == 2
    fits = [r["detail"] for r in store.rows("events", "t@paper") if r["kind"] == "fit"]
    assert fits[0] == "no new model"


def test_a_model_that_predicts_differently_here_is_refused(tmp_path):
    bundle("2024-05-31", 1.0).publish(tmp_path)
    model, store = linear(tmp_path), Store()
    e = engine(model, store, Clock(BEGIN))
    e.run_due(Clock("2024-06-03 13:01Z"))
    good = bundle("2024-06-03", 2.0)
    files = {**good.files, "coef.npy": np.array([3.0, 0.0])}
    Bundle("m", MODEL, "2024-06-03", files=files).publish(tmp_path)
    e.run_due(Clock("2024-06-04 12:45Z"))
    e.run_due(Clock("2024-06-04 13:01Z"))
    assert model.used[-1] == 1.0
    failed = [r for r in store.rows("events", "t@paper") if r["status"] == "failed"]
    assert "does not predict what it did before" in failed[0]["detail"]


def test_a_backtest_never_uses_a_model_from_its_future(tmp_path):
    for day, level in (("2024-05-31", 1.0), ("2024-06-04", 2.0), ("2024-06-06", 3.0)):
        bundle(day, level).publish(tmp_path)
    model = linear(tmp_path)
    backtest(model, market(model), "2024-06-03", "2024-06-07")
    assert model.used[:5] == [1.0, 1.0, 2.0, 2.0, 3.0]


def test_a_deployment_can_be_just_a_folder_of_bundles(tmp_path):
    folder = tmp_path / "bundles" / "m"
    path = tmp_path / "deployments" / "m.toml"
    path.parent.mkdir()
    path.write_text('model = "bundles/m"\n[refit]\nat = "open-1h"\nkeep = 2\n')
    with pytest.raises(ConfigError, match="no bundle"):
        Deployment.read(path)
    bundle("2024-05-31").publish(folder)
    d = Deployment.read(path)
    e = d.build_engine(Store(), pd.Timestamp(BEGIN))
    assert type(e.model).__name__ == "Linear" and d.symbols == ["AAA", "BBB"]
    assert (e.model.refit.label, e.keep) == ("daily at open-1h", 2)
    path.write_text('model = "bundles/m"\n[refit]\nuse = "x:Y"\n')
    with pytest.raises(ConfigError, match="trained elsewhere"):
        Deployment.read(path).build_model()


def test_one_folder_holds_versions_of_one_model(tmp_path):
    bundle("2024-05-31").publish(tmp_path)
    with pytest.raises(ValueError, match="publish other:Model elsewhere"):
        Bundle("m", "other:Model", "2024-06-03").publish(tmp_path)
