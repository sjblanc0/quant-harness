"""The Python side: arrays in, weights out, and errors as exceptions."""

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest
import strata

RECIPE = """
name = "gap"
decide = "every 5m"
flat_from = "close-5m"

[pipes.bars]
fields = ["close"]
per = "symbol"
every = "1m"

[pipes.index]
fields = ["level"]
per = "market"
every = "1m"

[layers]
own = { type = "return", of = "bars.close", bars = 1, within = "session" }
all = { type = "return", of = "index.level", bars = 1 }
gap = { type = "difference", of = ["own", "all"] }
book = { type = "long_short", of = "gap", fraction = 0.34 }

[output]
weights = "book"
"""
CLOSE = np.array([[1.0, 1, 1, 1], [1.0, 2, 4, np.nan]])


@pytest.fixture
def model():
    return strata.build(tomllib.loads(RECIPE), universe=["A", "B", "C", "D"], through="2024-06-28")


def pipes(close=CLOSE, **more):
    level = np.array([[100.0], [150.0]])
    bars = {"close": close, "session": np.array([7, 7]), **more}
    return {"bars": bars, "index": {"level": level}}


def test_arrays_in_and_weights_out(model):
    assert model.run(pipes()) == {"A": -0.5, "B": 0.0, "C": 0.5}  # D has no newest bar
    layers = model.layers(pipes())
    np.testing.assert_allclose(layers["gap"], [-0.5, 0.5, 2.5, np.nan])
    np.testing.assert_allclose(layers["all"], [0.5])


def test_the_memory_layout_of_an_array_does_not_matter(model):
    assert model.run(pipes(np.asfortranarray(CLOSE))) == model.run(pipes())
    wide = np.zeros((4, 8))
    wide[::2, ::2] = CLOSE
    assert model.run(pipes(wide[::2, ::2])) == model.run(pipes())


def test_a_file_gives_back_the_same_model(model, tmp_path):
    path = tmp_path / "gap.sco"
    model.save(path)
    again = strata.load(path)
    assert again.to_bytes() == model.to_bytes() == path.read_bytes()
    assert again.run(pipes()) == model.run(pipes())
    assert (again.name, again.through, again.decide) == ("gap", "2024-06-28", "every 5m")
    assert (again.universe, again.flat_from) == (["A", "B", "C", "D"], "close-5m")
    assert json.loads(again.describe())["plan"]["pipes"]["bars"]["bars"] == 2
    assert list(tmp_path.iterdir()) == [path]


def test_problems_are_exceptions(model, tmp_path):
    with pytest.raises(ValueError, match="no layer type"):
        strata.build(
            tomllib.loads(RECIPE.replace("difference", "diff")),
            universe=["A"],
            through="2024-06-28",
        )
    with pytest.raises(ValueError, match="should be 2 by 4"):
        model.run(pipes(CLOSE[:, :2]))
    with pytest.raises(ValueError, match="was given no data"):
        model.run({"bars": {"close": CLOSE}})
    with pytest.raises(ValueError, match="no field"):
        model.run(pipes(open=CLOSE))
    with pytest.raises(TypeError):
        model.run(pipes(CLOSE.astype(str)))
    with pytest.raises(OSError):
        strata.load(tmp_path / "none.sco")
    data = model.to_bytes()
    with pytest.raises(ValueError, match="damaged"):
        strata.from_bytes(data[:-1])


def test_trees_from_lightgbm_text():
    data = Path(__file__).parents[2] / "tests" / "data"
    recipe = (data / "day.toml").read_text()
    trees = (data / "trees.txt").read_text()
    model = strata.build(
        tomllib.loads(recipe), universe=["A", "B"], through="2024-06-28", data={"trees": trees}
    )
    rows = np.cumsum(np.ones((40, 2)), axis=0)
    quotes = {"bid": rows, "ask": rows + 0.01}
    weights = model.run({"bars": {"close": rows, "volume": rows}, "quotes": quotes})
    assert weights == {"A": 0.0, "B": 0.0}  # a fifth of two symbols is none


def test_widths_are_chosen_when_compiling():
    def layers(width):
        how = {"universe": ["A", "B", "C", "D"], "through": "2024-06-28", "width": width}
        built = strata.build(tomllib.loads(RECIPE), **how)
        return json.loads(built.describe())["recipe"]["layers"], built.layers(pipes())

    assert all("width" not in layer for layer in layers(None)[0].values())
    recipe, values = layers(32)
    assert all(layer["width"] == 32 for layer in recipe.values())
    np.testing.assert_array_equal(values["gap"], values["gap"].astype(np.float32))
    assert [k for k, layer in layers({"own": 32})[0].items() if "width" in layer] == ["own"]
    with pytest.raises(ValueError, match="no layer"):
        layers({"nothing": 32})
