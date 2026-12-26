"""Portfolio construction, compared with SciPy and with plain calculations on random data."""

import tomllib

import numpy as np
import pytest
import strata

pytest.importorskip("scipy")
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402

RNG = np.random.default_rng(11)
DAYS, N = 90, 14
SYMBOLS = [f"S{i:02}" for i in range(N)]
COMMON = RNG.normal(size=(DAYS, 3)) * [0.012, 0.006, 0.004]
R = COMMON @ RNG.normal(size=(3, N)) + RNG.normal(size=(DAYS, N)) * RNG.uniform(0.005, 0.02, N)
R[:, 0] += 3 * R[:, 1:].mean(axis=1)  # so much like all others that it only adds risk
R[RNG.random(R.shape) < 0.03] = np.nan
R[-1] = np.nan_to_num(R[-1])
R[:80, 5] = np.nan  # listed ten days ago
SCORE = RNG.normal(size=(1, N)) * 0.02
HELD = np.where(RNG.random((1, N)) < 0.6, RNG.uniform(-0.1, 0.15, (1, N)), 0.0)
LABEL = (np.arange(N)[None] % 3).astype(float)
KNOWN = np.arange(N) != 5

RISK = 'risk = { type = "covariance", of = "p.r", window = 60, min_bars = 40 }'


def run(*layers: str, inputs=None) -> dict[str, np.ndarray]:
    """The newest values of the layers. Everything is used so that the recipe is valid."""
    every = {"score": SCORE, "held": HELD, "label": LABEL, **(inputs or {})}
    names = [layer.split(" = ")[0] for layer in layers]
    text = "\n".join(layers)
    unused = [n for n in names if f'"{n}"' not in text]
    values = [n for n in unused if f'{n} = {{ type = "' in text]
    fields = [f"t.{name}" for name in every]
    uses = [*values, *fields, "p.r"]
    recipe = f"""
        name = "t"
        decide = "daily at close+5m"
        output.weights = "out"
        [pipes.p]
        fields = ["r"]
        per = "symbol"
        every = "1D"
        gaps = "keep"
        if_missing = "blank"
        [pipes.t]
        fields = {list(every)}
        per = "symbol"
        every = "irregular"
        if_missing = "blank"
        [layers]
        {text}
        all = {{ type = "formula", of = {uses}, value = "{" + ".join(uses)}" }}
        out = {{ type = "weights", of = "all" }}
    """
    model = strata.build(tomllib.loads(recipe), universe=SYMBOLS, through="2024-06-28")
    model = strata.from_bytes(model.to_bytes())
    return model.layers({"p": {"r": R}, "t": every})


def filled(r):
    """Without their means, and 0 where a value is missing."""
    return np.nan_to_num(r - np.nanmean(r, axis=0))


def spread(window=60, weights=None):
    x = filled(R[-window:, KNOWN])
    return x.T @ x / window


def test_risk_of_a_portfolio():
    weights = np.where(KNOWN, SCORE[0], 0.0)[None]
    text = 'v = { type = "portfolio_risk", of = { weights = "t.w", risk = "risk" } }'
    out = run(RISK, text, inputs={"w": weights})
    w = weights[0, KNOWN]
    np.testing.assert_allclose(out["v"], np.sqrt(w @ spread() @ w))
    np.testing.assert_allclose(out["risk"][KNOWN], np.diag(spread()))
    assert np.isnan(out["risk"][5])
    # One that is held without a known risk makes the whole unknown.
    assert np.isnan(run(RISK, text, inputs={"w": SCORE})["v"])


def risk_with(settings: str, x_of) -> None:
    risk = f'risk = {{ type = "covariance", of = "p.r", window = 60, min_bars = 40, {settings} }}'
    weights = np.where(KNOWN, SCORE[0], 0.0)[None]
    text = 'v = { type = "portfolio_risk", of = { weights = "t.w", risk = "risk" } }'
    w = weights[0, KNOWN]
    found = run(risk, text, inputs={"w": weights})["v"][0]
    assert found == pytest.approx(np.sqrt(w @ x_of @ w), rel=1e-10)


def test_kinds_of_covariance():
    plain = spread()
    risk_with("shrink = 0.3", 0.7 * plain + 0.3 * np.diag(np.diag(plain)))
    deviation = np.sqrt(np.diag(plain))
    risk_with('unit = "correlation"', plain / np.outer(deviation, deviation))

    r, weights = R[-60:, KNOWN], 0.94 ** np.arange(59, -1, -1)[:, None]
    middle = np.nansum(r * weights, axis=0) / (weights * ~np.isnan(r)).sum(axis=0)
    x = np.nan_to_num(r - middle)
    risk_with("decay = 0.94", (x * weights).T @ x / weights.sum())

    # Ledoit and Wolf (2004), as they write it.
    x = filled(r)
    size = len(plain)
    mean = np.trace(plain) / size
    far = ((plain - mean * np.eye(size)) ** 2).sum()
    noise = sum(((np.outer(row, row) - plain) ** 2).sum() for row in x) / 60**2
    share = min(noise, far) / far
    assert 0.01 < share < 0.99
    risk_with('shrink = "ledoit_wolf"', (1 - share) * plain + share * mean * np.eye(size))


@pytest.mark.parametrize("window", [60, 12])  # more days than symbols, and fewer
def test_factors(window):
    count = (~np.isnan(R[-window:])).sum(axis=0)
    enough = count >= 11
    x = filled(R[-window:, enough])
    x = x / np.sqrt((x**2).sum(axis=0) / count[enough])
    parts = np.linalg.svd(x)[2][:3].T
    out = run(
        f'f = {{ type = "factors", of = "p.r", window = {window}, min_bars = 11, count = 3 }}',
        f'g = {{ type = "factors", of = "p.r", window = {window}, min_bars = 11, count = 2, skip = 1 }}',
        'v = { type = "without_factors", of = { values = "t.score", factors = "f" } }',
        'u = { type = "without_factors", of = { values = "t.score", factors = "g" } }',
    )
    score = SCORE[0, enough]
    first = parts[:, 0] * np.sign(parts[:, 0].sum()) * np.sqrt(len(score))
    np.testing.assert_allclose(out["f"][enough], first, atol=1e-9)
    np.testing.assert_allclose(out["v"][enough], score - parts @ (parts.T @ score), atol=1e-12)
    parts = parts[:, 1:]
    np.testing.assert_allclose(out["u"][enough], score - parts @ (parts.T @ score), atol=1e-12)
    assert np.isnan(out["v"][~enough]).all() and not enough[5]


def test_own_factors():
    out = run(
        'f = { type = "loadings", of = ["t.held", "t.label"] }',
        'v = { type = "without_factors", of = { values = "t.score", factors = "f" } }',
    )
    x = np.column_stack([HELD[0], LABEL[0]])
    left = SCORE[0] - x @ np.linalg.lstsq(x, SCORE[0], rcond=None)[0]
    np.testing.assert_allclose(out["v"], left, atol=1e-12)


def away(risk):
    deviation = np.sqrt(np.diag(risk))
    corr = np.clip(risk / np.outer(deviation, deviation), -1, 1)
    np.fill_diagonal(corr, 1)
    return np.sqrt(2 * (1 - corr))


def test_clusters():
    seen = set()
    distance = squareform(away(spread()), checks=False)
    for method, words in (("average", ""), ("single", ', linkage = "single"')):
        for corr in (0.2, 0.4, 0.6, 0.8):
            text = f'v = {{ type = "clusters", of = {{ risk = "risk" }}, corr = {corr}{words} }}'
            found = run(RISK, text)["v"]
            assert np.isnan(found[5])
            wanted = fcluster(linkage(distance, method), np.sqrt(2 * (1 - corr)), "distance")
            pairs = lambda c: c[:, None] == c[None]  # noqa: E731
            np.testing.assert_array_equal(pairs(found[KNOWN]), pairs(wanted))
            seen.add(len(set(wanted)))
    assert len(seen) > 2  # the thresholds made a difference


def test_shares_of_risk():
    budget = np.abs(SCORE) + 0.001
    out = run(
        RISK,
        'v = { type = "risk_parity", of = { risk = "risk" } }',
        'u = { type = "risk_parity", of = { risk = "risk", budget = "t.budget" } }',
        inputs={"budget": budget},
    )
    for name, share in (("v", np.ones(N - 1)), ("u", budget[0, KNOWN])):
        w = out[name][KNOWN]
        assert w.sum() == pytest.approx(1) and (w > 0).all()
        part = w * (spread() @ w)
        np.testing.assert_allclose(part / part.sum(), share / share.sum(), rtol=1e-8)


def test_hierarchical():
    risk = spread()
    tree = linkage(squareform(away(risk), checks=False), "single")
    members = {i: [i] for i in range(N - 1)}
    for i, (a, b, *_) in enumerate(tree):
        members[N - 1 + i] = members[int(a)] + members[int(b)]

    def within(own):
        part = risk[np.ix_(own, own)]
        w = 1 / np.diag(part)
        w /= w.sum()
        return w @ part @ w

    w = np.ones(N - 1)
    for a, b, *_ in tree:
        left, right = members[int(a)], members[int(b)]
        share = 1 - within(left) / (within(left) + within(right))
        w[left] *= share
        w[right] *= 1 - share
    found = run(RISK, 'v = { type = "hierarchical", of = { risk = "risk" } }')["v"]
    np.testing.assert_allclose(found[KNOWN], w)
    assert found[KNOWN].sum() == pytest.approx(1)


VARIANCE = np.where(KNOWN, np.nanvar(R[-60:], axis=0), np.nan)[None] * 5
COST = RNG.uniform(0.0005, 0.004, (1, N))


def optimum(score, square, cost, held, cap, short_cap, long, short):
    """The same problem for a general solver, with buys and sells apart so that it is smooth."""
    n = len(score)
    half = [np.maximum(held, 0).clip(0, cap), np.maximum(-held, 0).clip(0, short_cap)]
    start = np.concatenate(half)

    def value(x):
        trade = x[: 2 * n] - x[2 * n :]
        w = start + trade
        both = w[:n] - w[n:]
        own = (square[1] * (w[:n] ** 2 + w[n:] ** 2)).sum()
        cross = both @ square[0] @ both
        return 0.5 * (own + cross) - score @ both + np.tile(cost, 2) @ (x[: 2 * n] + x[2 * n :])

    def slope(x):
        w = start + x[: 2 * n] - x[2 * n :]
        both = w[:n] - w[n:]
        shared = square[0] @ both - score
        by = np.concatenate([square[1] * w[:n] + shared, square[1] * w[n:] - shared])
        return np.concatenate([by + np.tile(cost, 2), -by + np.tile(cost, 2)])

    total = lambda x, i: (start + x[: 2 * n] - x[2 * n :])[i * n : i * n + n].sum()  # noqa: E731
    top = np.concatenate([cap, short_cap])
    limits = [
        {"type": "eq", "fun": lambda x: total(x, 0) - long},
        {"type": "eq", "fun": lambda x: total(x, 1) - short},
    ]
    sides = np.concatenate([np.full(n, long / n), np.full(n, short / n)]) - start
    x0 = np.concatenate([np.maximum(sides, 0), np.maximum(-sides, 0)])
    bounds = [(0, t) for t in np.concatenate([top - start, start])]
    options = {"maxiter": 2000, "ftol": 1e-15}
    best = minimize(
        value, x0, jac=slope, bounds=bounds, constraints=limits, method="SLSQP", options=options
    )
    assert best.success, best.message
    w = start + best.x[: 2 * n] - best.x[2 * n :]
    return w[:n] - w[n:], (w[:n] * w[n:]).max()


SHAPES = {
    "long only": (1.0, 0.0),
    "long and short": (1.0, 0.4),
}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("terms", ["variance", "risk", "factors", "risk factors"])
def test_optimize(shape, terms):
    long, short = SHAPES[shape]
    extra = {
        "risk": 'risk = "risk", risk_aversion = 8',
        "factors": 'factors = "f", factor_aversion = 0.05',
    }
    given = ", ".join(extra[t] for t in terms.split() if t in extra)
    layers = [RISK] if "risk" in terms else []
    if "factors" in terms:
        layers.append('f = { type = "factors", of = "p.r", window = 60, min_bars = 40, count = 2 }')
    text = (
        'v = { type = "optimize", of = { score = "t.score", variance = "t.variance", '
        f'cost = "t.cost", held = "t.held", cap = 0.2, short_cap = 0.1, long = {long}, '
        f"short = {short}{', ' if given else ''}{given} }} }}"
    )
    found = run(*layers, text, inputs={"variance": VARIANCE, "cost": COST})["v"]
    assert found[5] == 0  # nothing is known about it

    cross = np.zeros((N - 1, N - 1))
    if "risk" in terms:
        cross += 8 * spread()
    if "factors" in terms:
        x = filled(R[-60:, KNOWN])
        x = x / np.sqrt((x**2).sum(axis=0) / (~np.isnan(R[-60:, KNOWN])).sum(axis=0))
        f = np.linalg.svd(x)[2][:2].T * np.sqrt(N - 1)
        cross += 0.05 * f @ f.T
    s, v, c, h = (a[0, KNOWN] for a in (SCORE, VARIANCE, COST, HELD))
    caps = np.full(N - 1, 0.2), np.full(N - 1, 0.1)
    wanted, both = optimum(s, (cross, v), c, h, *caps, long, short)
    assert both < 1e-9  # so that the best answer has no symbol on both sides
    np.testing.assert_allclose(found[KNOWN], wanted, atol=2e-5)
    w = found[KNOWN]
    assert w[w > 0].sum() == pytest.approx(long) and -w[w < 0].sum() == pytest.approx(short)


def test_least_risk():
    text = 'v = { type = "optimize", of = { score = 0, cap = 1, risk = "risk" } }'
    found = run(RISK, text)["v"][KNOWN]
    risk = spread()
    slope = risk @ found
    held = found > 1e-7
    # What is held adds the same risk for more of it, and what is not would add more.
    np.testing.assert_allclose(slope[held], slope[held].mean(), rtol=1e-5)
    assert (slope[~held] >= slope[held].mean() * (1 - 1e-6)).all()
    assert found.sum() == pytest.approx(1) and 1 < held.sum() < N - 1


def test_an_unknown_aversion_to_risk_is_not_none_at_all():
    text = (
        'none = { type = "market_sum", of = "t.nothing" }',
        'v = { type = "optimize", of = { score = "t.score", cap = 1, risk = "risk", '
        'risk_aversion = "none" } }',
    )
    found = run(RISK, *text, inputs={"nothing": np.full((1, N), np.nan)})["v"]
    np.testing.assert_array_equal(found, 0)


def test_each_side_can_have_its_own_score():
    other = RNG.normal(size=(1, N))
    other[0, [3, 4]] = 99, -99
    score = SCORE.copy()
    score[0, 4] = 99
    known = '{{ type = "formula", of = "t.{0}", value = "if(t.{0} > 90, nan, t.{0})" }}'
    text = (
        'v = { type = "optimize", of = { score = "own", short_score = "against", '
        "cap = 0.25, short_cap = 0.1, long = 1, short = 0.4 } }"
    )
    scores = f"own = {known.format('score')}", f"against = {known.format('other')}"
    found = run(*scores, text, inputs={"score": score, "other": other})["v"]
    longs = np.argsort(np.where(score[0] > 90, np.inf, -score[0]))[:4]
    rest = other[0].copy()
    rest[longs] = np.inf  # as much of one side as of the other, so it is long
    wanted = np.zeros(N)
    wanted[longs] = 0.25
    wanted[np.argsort(rest)[:4]] = -0.1
    np.testing.assert_allclose(found, wanted, atol=1e-7)


@pytest.mark.parametrize("extra", ["", ', risk = "risk", risk_aversion = 3'])
def test_both_sides_reach_their_totals(extra):
    # So much is long that symbols are wanted on both sides.
    text = (
        'v = { type = "optimize", of = { score = "t.score", variance = 1, cap = 0.12, '
        f"long = 0.9, short = 0.3{extra} }} }}"
    )
    found = run(*([RISK] if extra else []), text)["v"]
    assert found[found > 0].sum() == pytest.approx(0.9)
    assert -found[found < 0].sum() == pytest.approx(0.3)


def test_limits_of_the_optimizer():
    allowed = (np.arange(N)[None] % 2).astype(float)
    text = (
        'v = {{ type = "optimize", of = {{ score = "t.score", variance = 0.1, cap = {cap}, '
        'can_long = "t.allowed", held = "t.held", cost = {cost} }} }}'
    )
    found = run(text.format(cap=0.1, cost=0), inputs={"allowed": allowed})["v"]
    # Seven symbols of at most 0.1: the rest stays in cash.
    np.testing.assert_allclose(found, 0.1 * allowed[0])
    # Trading that costs more than it can bring does not happen.
    held = np.where(allowed == 1, 1 / 7, 0.0)
    given = {"allowed": allowed, "held": held}
    found = run(text.format(cap=0.5, cost=1), inputs=given)["v"]
    np.testing.assert_allclose(found, held[0])


def test_limits_on_groups():
    raw = np.abs(SCORE) + 0.001
    text = 'v = {{ type = "capped", of = "t.raw", cap = 0.2, by = "t.label", group_cap = {} }}'
    label = np.array([0] * 6 + [1] * 5 + [2] * 3)[None].astype(float)
    raw[0, :6] *= 3
    inputs = {"raw": raw, "label": label}
    free = run(text.format(1.0), inputs=inputs)["v"]
    held = run(text.format(0.4), inputs=inputs)["v"]
    sums = [held[label[0] == i].sum() for i in range(3)]
    assert free[:6].sum() > 0.4
    assert sums[0] == pytest.approx(0.4) and max(sums) < 0.4 + 1e-9
    assert held.sum() == pytest.approx(1) and held.max() < 0.2 + 1e-12
    np.testing.assert_allclose(held[:6] / held[:6].sum(), free[:6] / free[:6].sum())
    # Three groups cannot hold everything with 0.1 each, so each gets a third.
    held = run(text.format(0.1), inputs=inputs)["v"]
    np.testing.assert_allclose([held[label[0] == i].sum() for i in range(3)], 1 / 3)


def test_mistakes_are_explained():
    optimize = 'v = {{ type = "optimize", of = {} }}'
    for layers, message in (
        ([optimize.format('["t.score"]')], "takes inputs by name"),
        ([optimize.format('{ score = "t.score" }')], 'needs the input "cap"'),
        ([optimize.format("{ score = 0, cap = 1, luck = 1 }")], 'no input "luck"; it has score'),
        ([optimize.format('{ score = "t.score", cap = 1, cost = 1 }')], "changes from held"),
        ([optimize.format('{ score = "t.score", cap = 1, long = "t.held" }')], "for the market"),
        ([optimize.format('{ score = "t.score", cap = 1, risk = "t.held" }')], "type covariance"),
        ([RISK, 'v = { type = "rank", of = "risk" }'], "several values per symbol"),
        ([RISK, optimize.format('{ score = "risk", cap = 1 }')], "several values per symbol"),
        (['v = { type = "rank", of = { score = "t.score" } }'], "takes a list"),
        (['v = { type = "capped", of = "t.score", cap = 1, group_cap = 0.1 }'], "go together"),
    ):
        with pytest.raises(ValueError, match=message):
            run(*layers)
