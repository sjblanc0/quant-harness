"""The compiled files of compile/tests/models, read and run from Python.

tests/reference.rs makes them, and checks that the scripts still compile to the same bytes.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import strata

FOLDER = Path(__file__).parents[2] / "tests" / "models"
NAMES = sorted(path.stem for path in FOLDER.glob("*.sco"))
DECISIONS = 3


def wanted(name):
    return json.loads((FOLDER / f"{name}.json").read_text())


def numbers(values):
    return np.array(values, dtype=float)  # null becomes nan


def pipes(about, later):
    """The inputs without the bars of `later` decisions."""
    out = {}
    for name, pipe in about["inputs"].items():
        rows = len(pipe["session"]) - later
        out[name] = {field: numbers(table)[:rows] for field, table in pipe["fields"].items()}
        out[name]["session"] = np.array(pipe["session"][:rows])
    return out


def test_there_is_a_file_for_every_script():
    assert NAMES == sorted(path.stem for path in FOLDER.glob("*.strata")) and NAMES


@pytest.mark.parametrize("name", NAMES)
def test_files_give_the_same_results_in_python(name):
    about, model = wanted(name), strata.load(FOLDER / f"{name}.sco")
    assert json.loads(model.describe()) == about["contents"]
    assert model.to_bytes() == (FOLDER / f"{name}.sco").read_bytes()
    # The last digits depend on the system, and in networks also on the processor.
    networks = any(data["kind"] == "network" for data in about["contents"]["data"])
    within = 1e-5 if networks else 1e-9
    memory = None
    for later, decision in zip(reversed(range(DECISIONS)), about["decisions"], strict=True):
        given = pipes(about, later)
        layers = model.layers(given, memory)
        assert list(layers) == list(decision["layers"])
        for layer, values in decision["layers"].items():
            np.testing.assert_allclose(
                layers[layer], numbers(values), within, within, err_msg=layer
            )
        weights, memory = model.step(given, memory)
        for symbol, active, weight in zip(
            model.universe, decision["active"], decision["weights"], strict=True
        ):
            assert (symbol in weights) == active
            if active:
                assert weights[symbol] == pytest.approx(weight, rel=within, abs=within)


# What the trained models should give, worked out again here -----------------------------------


def newest(name):
    """The inputs and the layers of the last decision."""
    about = wanted(name)
    layers = about["decisions"][-1]["layers"]
    return pipes(about, 0), {key: numbers(values) for key, values in layers.items()}


def same(found, value):
    np.testing.assert_allclose(found, value, rtol=1e-9, atol=1e-12)


def by_symbol(table):
    """The bars of each symbol that have every value, oldest first."""
    fields = np.stack([table[f] for f in sorted(table) if f != "session"], axis=-1)
    kept = ~np.isnan(fields).any(axis=2)
    kept[-1] = True  # no older bar takes the place of the newest
    return [bars[there] for bars, there in zip(fields.swapaxes(0, 1), kept.T, strict=True)]


def test_linear_models():
    given, layers = newest("linear")
    x, y = np.array([bars[-1] for bars in by_symbol(given["p"])]).T
    plain = 0.125 + 0.75 * x - 0.3 * y
    chance = 1 / (1 + np.exp(-(2 * (x - 0.1) / 1.5 + (y + 0.2) / 0.5)))
    same(layers["score"], plain)
    same(layers["likely"], chance)
    same(layers["both"], (plain + chance) / 2)


def test_networks():
    given, layers = newest("network")
    bars = by_symbol(given["p"])
    moved = [b[-1, 0] - b[-3, 0] + 10 * b[-1, 1] for b in bars]
    x = 2 * np.array([b[-1, 0] for b in bars])
    np.testing.assert_allclose(layers["score"], moved, atol=1e-5)
    np.testing.assert_allclose(layers["relative"], x - x.mean(), atol=1e-5)


def chances(rows, means, covariances, moves, start):
    """The filter of a hidden Markov model, with the densities written out."""
    now = np.array(start, dtype=float)
    for i, row in enumerate(rows):
        now = now @ np.array(moves) if i else now
        for k, (mean, spread) in enumerate(zip(means, covariances, strict=True)):
            away, spread = row - np.array(mean), np.atleast_2d(spread)
            size = np.exp(-0.5 * away @ np.linalg.inv(spread) @ away)
            now[k] *= size / np.sqrt(np.linalg.det(spread))
        now /= now.sum()
    return now


def test_states():
    given, layers = newest("states")
    rows = (by_symbol(given["m"])[0][-12:] - [0.1, -0.1]) / [1.2, 0.8]
    spreads = [[[0.5, 0.1], [0.1, 0.4]], [[1.5, -0.2], [-0.2, 0.9]]]
    moves = [[0.9, 0.1], [0.25, 0.75]]
    found = chances(rows, [[0.4, 0.0], [-0.6, 0.3]], spreads, moves, [0.5, 0.5])
    same([layers["calm"][0], layers["wild"][0]], found)
    moves = [[0.8, 0.2], [0.2, 0.8]]
    own = [
        chances(bars[-5:], [[-1], [1]], [1.0, 1.0], moves, [0.3, 0.7])[1]
        for bars in by_symbol(given["p"])
    ]
    same(layers["own"], own)


def test_custom_code():
    given, layers = newest("custom")
    x, y = given["p"]["x"], given["p"]["y"]
    same(layers["all_"], (x[-4:] + y[-4:]).sum(axis=0))
    same(layers["newest"], 2 * x[-1])


def test_trees():
    lightgbm = pytest.importorskip("lightgbm")
    text = (FOLDER.parent / "data" / "trees.txt").read_text()
    given, layers = newest("trees")
    p, q = ([bars[-1] for bars in by_symbol(given[name])] for name in "pq")
    # In the order of their names: r30, r5, wild, and rank5, spread, volume.
    features = np.array([[a[1], a[0], a[2], b[2], b[0], b[1]] for a, b in zip(p, q, strict=True)])
    booster = lightgbm.Booster(model_str=text)
    likely, total = booster.predict(features), booster.predict(features, raw_score=True)
    same(layers["score"], likely)
    same(layers["both"], (likely + total) / 2)


def test_results_of_32_bits():
    _, layers = newest("combined")
    for name in ("line", "calm"):
        assert (layers[name] == layers[name].astype(np.float32)).all()
    assert (layers["tree"] != layers["tree"].astype(np.float32)).any()
