"""Statistics and regimes, compared with the same calculations in NumPy on random data."""

import tomllib
from statistics import NormalDist

import numpy as np
import pytest
import strata

RNG = np.random.default_rng(3)
DAYS, SYMBOLS = 80, [f"S{i}" for i in range(12)]
X, Y, Z = (RNG.normal(size=(DAYS, len(SYMBOLS))) for _ in range(3))
Y += 0.5 * X
X[RNG.random(X.shape) < 0.05] = np.nan
X[-1, 3] = np.nan  # a symbol without a newest value
M, N = RNG.normal(size=(2, DAYS, 1))
M[70] = np.nan
SECTOR = np.tile(np.arange(12) % 3, (DAYS, 1)).astype(float)
PIPES = {"p": {"x": X, "y": Y, "z": Z, "sector": SECTOR}, "m": {"m": M, "n": N}}


def layer(definition: str, data=None, pipes=PIPES) -> np.ndarray:
    """The newest values of a layer ``v``. Everything else is used so that the recipe is valid."""
    every = 'every = "1D"\ngaps = "keep"\nif_missing = "blank"'
    recipe = f"""
        name = "t"
        decide = "daily at close+5m"
        output.weights = "w"
        [pipes.p]
        fields = ["x", "y", "z", "sector"]
        per = "symbol"
        {every}
        [pipes.m]
        fields = ["m", "n"]
        per = "market"
        {every}
        [layers]
        v = {{ {definition} }}
        w = {{ type = "weights", of = "all" }}
        [layers.all]
        type = "formula"
        of = ["v", "p.x", "p.y", "p.z", "p.sector", "m.m", "m.n"]
        value = "v + p.x + p.y + p.z + p.sector + m.m + m.n"
    """
    model = strata.build(tomllib.loads(recipe), universe=SYMBOLS, through="2024-06-28", data=data)
    model = strata.from_bytes(model.to_bytes())
    return model.layers(pipes)["v"]


def same(found, wanted, within=1e-10):
    np.testing.assert_allclose(found, wanted, rtol=within, atol=within)


def by_symbol(f, least):
    """f of each symbol's known values in the last 40 days, oldest first."""
    out = []
    for column in range(len(SYMBOLS)):
        known = ~np.isnan(X[-40:, column])
        x, y = X[-40:, column][known], Y[-40:, column][known]
        out.append(f(x, y) if len(x) >= least else np.nan)
    return np.array(out)


WINDOW = "window = 40, min_bars = 20"


def test_windows():
    same(
        layer(f'type = "rolling_quantile", of = "p.x", share = 0.9, {WINDOW}'),
        by_symbol(lambda x, _: np.quantile(x, 0.9), 20),
    )
    same(
        layer(f'type = "rolling_corr", of = ["p.x", "p.y"], {WINDOW}'),
        by_symbol(lambda x, y: np.corrcoef(x, y)[0, 1], 20),
    )
    same(layer(f'type = "rolling_count", of = "p.x", {WINDOW}'), (~np.isnan(X[-40:])).sum(axis=0))
    wanted = by_symbol(lambda x, _: np.mean(x <= x[-1]), 20)
    wanted[3] = np.nan
    same(layer(f'type = "rolling_rank", of = "p.x", {WINDOW}'), wanted)
    weights = 0.9 ** np.arange(39, -1, -1)[:, None] * ~np.isnan(X[-40:])
    same(
        layer('type = "ewm_mean", of = "p.x", window = 40, decay = 0.9'),
        (np.nan_to_num(X[-40:]) * weights).sum(axis=0) / weights.sum(axis=0),
    )


def test_two_pipes_with_the_same_bars_go_together():
    def slope(x):
        known = ~np.isnan(x)
        return np.polyfit(N[-40:, 0][known], x[known], 1)[0]

    wanted = [slope(x) for x in X[-40:].T]
    # Each pipe may bring as many bars as it likes; the newest ones are the same moment.
    pipes = {**PIPES, "m": {name: table[-45:] for name, table in PIPES["m"].items()}}
    found = layer(f'type = "rolling_beta", of = ["p.x", "m.n"], {WINDOW}', pipes=pipes)
    same(found, wanted)


def test_places_that_are_equal():
    x = X.copy()
    x[-5:, 0] = [1, 2, 2, 0, 2]
    pipes = {**PIPES, "p": {**PIPES["p"], "x": x}}
    found = layer('type = "rolling_rank", of = "p.x", window = 5', pipes=pipes)
    assert found[0] == pytest.approx(0.8)  # places 3, 4 and 5 of 5


def test_across_the_symbols():
    x, y, z = X[-1], Y[-1], Z[-1]
    known = ~np.isnan(x)
    score = (x - np.nanmean(x)) / np.nanstd(x)
    same(layer('type = "zscore", of = "p.x"'), score)
    same(layer('type = "zscore", of = "p.x", limit = 1.0'), np.clip(score, -1, 1))
    place = np.full(12, np.nan)
    place[known] = np.argsort(np.argsort(x[known])) + 1
    normal = [NormalDist().inv_cdf((p - 0.375) / 11.25) if p == p else np.nan for p in place]
    same(layer('type = "normal_rank", of = "p.x"'), normal)
    same(
        layer('type = "market_corr", of = ["p.x", "p.y"]'),
        [np.corrcoef(x[known], y[known])[0, 1]],
    )

    def left(rows):
        others = np.column_stack([np.ones(rows.sum()), y[rows], z[rows]])
        out = np.full(12, np.nan)
        out[rows] = x[rows] - others @ np.linalg.lstsq(others, x[rows], rcond=None)[0]
        return out

    same(layer('type = "residual", of = ["p.x", "p.y", "p.z"]'), left(known))
    # The same input twice, or one that is the same for all, changes nothing.
    same(
        layer('type = "residual", of = ["p.x", "p.y", "p.z", "p.y", "m.n"]'),
        left(known),
        within=1e-8,
    )
    in_sector = [left(known & (SECTOR[0] == s)) for s in range(3)]
    same(
        layer('type = "residual", of = ["p.x", "p.y", "p.z"], by = "p.sector"'),
        np.nanmax(in_sector, axis=0),
        within=1e-8,
    )
    few = layer('type = "residual", of = ["p.x", "p.y"], min_symbols = 12')
    assert np.isnan(few).all()


def test_all_the_same_is_an_average_place():
    pipes = {**PIPES, "p": {**PIPES["p"], "x": np.full_like(X, 2.0)}}
    same(layer('type = "zscore", of = "p.x"', pipes=pipes), np.zeros(12))
    same(layer('type = "normal_rank", of = "p.x"', pipes=pipes), np.zeros(12))
    assert np.isnan(layer('type = "market_corr", of = ["p.x", "p.y"]', pipes=pipes))


def test_how_unusual_today_is():
    rows = np.hstack([M, N])[-61:-1]
    rows = rows[~np.isnan(rows).any(axis=1)]
    away = np.array([M[-1, 0], N[-1, 0]]) - rows.mean(axis=0)
    for ridge in (0.0, 0.5):
        spread = np.cov(rows, rowvar=False) + ridge * np.eye(2)
        found = layer(
            f'type = "distance", of = ["m.m", "m.n"], window = 60, min_bars = 30, ridge = {ridge}'
        )
        same(found, [away @ np.linalg.inv(spread) @ away])
    assert np.isnan(layer('type = "distance", of = ["m.m", "m.n"], window = 60'))  # one is missing


def test_exposures_are_a_regression_on_several_symbols():
    known = ~np.isnan(M[-50:, 0])
    x, y = Y[-50:][known], M[-50:][known, 0]
    settings = "window = 50, min_bars = 30"
    same(
        layer(f'type = "exposures", of = ["m.m", "p.y"], {settings}'),
        np.linalg.lstsq(x, y, rcond=None)[0],
        within=1e-8,
    )
    # Drawn towards what it was told to begin with.
    pull = 3.0 * np.eye(12)
    same(
        layer(f'type = "exposures", of = ["m.m", "p.y", "p.z"], ridge = 3.0, {settings}'),
        np.linalg.solve(x.T @ x + pull, x.T @ y + 3.0 * Z[-1]),
    )
    # Which is all there is while too little is known.
    short = {name: {k: v[-10:] for k, v in fields.items()} for name, fields in PIPES.items()}
    found = layer(f'type = "exposures", of = ["m.m", "p.y", "p.z"], {settings}', pipes=short)
    same(found, Z[-1])
    found = layer(f'type = "exposures", of = ["m.m", "p.y"], {settings}', pipes=short)
    assert np.isnan(found).all()


MEANS = np.array([[0.0, 0.0], [1.0, -1.0], [-2.0, 0.5]])
SPREADS = np.array([np.eye(2), [[2.0, 0.6], [0.6, 1.0]], [[0.5, -0.1], [-0.1, 0.8]]])
MOVES = np.array([[0.9, 0.08, 0.02], [0.1, 0.8, 0.1], [0.0, 0.3, 0.7]])


def test_states_follow_a_hidden_markov_model():
    chances = np.ones(3) / 3
    rows = (np.hstack([M, N])[-60:] - [0.1, -0.2]) / [1.5, 0.5]
    for i, row in enumerate(rows):
        if i:
            chances = chances @ MOVES
        if np.isnan(row).any():
            continue
        for k in range(3):
            away = row - MEANS[k]
            quadratic = away @ np.linalg.inv(SPREADS[k]) @ away
            chances[k] *= np.exp(-0.5 * quadratic) / np.sqrt(np.linalg.det(SPREADS[k]))
        chances /= chances.sum()
    data = {
        "hmm": strata.states(
            ["m.m", "m.n"], MEANS, SPREADS, MOVES, mean=[0.1, -0.2], scale=[1.5, 0.5]
        )
    }
    text = 'type = "states", of = ["m.m", "m.n"], history = 60, data = "hmm", state = '
    same([layer(text + str(k), data)[0] for k in range(3)], chances)
    with pytest.raises(ValueError, match="has states 0 to 2"):
        layer(text + "3", data)


def test_states_that_make_no_sense_are_refused():
    def build(**changes):
        given = {"means": MEANS, "covariances": SPREADS, "transitions": MOVES, **changes}
        layer(
            'type = "states", of = ["m.m", "m.n"], history = 5, data = "hmm", state = 0',
            {"hmm": strata.states(["m.m", "m.n"], **given)},
        )

    build()
    for changes, message in (
        ({"transitions": MOVES * 0.9}, "add up to 1"),
        ({"covariances": -SPREADS}, "positive definite"),
        ({"covariances": SPREADS + [[0, 0.1], [0, 0]]}, "symmetric"),
        ({"means": MEANS[:2]}, "means should be 2 x 2"),
        ({"start": [1.0, 0.0]}, "start 3"),
        ({"scale": [1.0, 0.0]}, "above 0"),
    ):
        with pytest.raises(ValueError, match=message):
            build(**changes)


def test_inputs_have_to_make_sense():
    for text, message in (
        ('type = "residual", of = "p.x"', "at least one input"),
        ('type = "exposures", of = ["p.x", "p.y"], window = 9', "a series for the market"),
        ('type = "zscore", of = "p.x", limit = -1', "0 or more"),
        ('type = "zscore", of = "m.m"', "one value per symbol"),
    ):
        with pytest.raises(ValueError, match=message):
            layer(text)
