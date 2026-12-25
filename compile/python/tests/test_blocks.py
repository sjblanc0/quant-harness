"""Blocks give the same model as writing out their layers."""

import numpy as np
import pytest
import strata

SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]
X = np.random.default_rng(5).normal(size=(60, 4))
HEAD = """
name = "t"
decide = "daily at close+5m"
[pipes.p]
fields = ["x"]
per = "symbol"
every = "1D"
gaps = "keep"
if_missing = "blank"
"""
BLOCK = """
[blocks.trend]
needs = ["returns"]
defaults = { fast = 3, slow = 12, power = 1.0, least = -0.1 }
output = "score"

[blocks.trend.layers]
quick = { type = "rolling_mean", of = "$returns", window = "$fast" }
long  = { type = "rolling_mean", of = "$returns", window = "$slow" }
kept  = { type = "formula", of = "memory.last", value = "first(memory.last, 0)" }

[blocks.trend.layers.score]
type = "formula"
of = ["quick", "long", "$returns", "kept"]
value = "max((quick - long) * $power, $least) + 0 * $returns + 0.5 * kept"

[blocks.trend.memory]
last = { layer = "score", per = "symbol" }
"""
USES = """
[layers]
plain = { type = "formula", of = "p.x", value = "p.x / 10" }
near  = { block = "trend", returns = "p.x" }
far   = { block = "trend", returns = "plain", fast = 5, slow = 40, least = -3, power = -2 }
sum   = { type = "formula", of = ["near", "far", "far.quick"], value = "near + far + far.quick" }
book  = { type = "weights", of = "sum" }
[output]
weights = "book"
"""
BY_HAND = """
[layers]
plain = { type = "formula", of = "p.x", value = "p.x / 10" }
q1 = { type = "rolling_mean", of = "p.x", window = 3 }
l1 = { type = "rolling_mean", of = "p.x", window = 12 }
q2 = { type = "rolling_mean", of = "plain", window = 5 }
l2 = { type = "rolling_mean", of = "plain", window = 40 }
near = { type = "formula", of = ["q1", "l1", "memory.a"], value = "max(q1 - l1, -0.1) + 0.5 * first(memory.a, 0)" }
far = { type = "formula", of = ["q2", "l2", "memory.b"], value = "max((q2 - l2) * -2, -3) + 0.5 * first(memory.b, 0)" }
sum  = { type = "formula", of = ["near", "far", "q2"], value = "near + far + q2" }
book = { type = "weights", of = "sum" }
[memory]
a = { layer = "near", per = "symbol" }
b = { layer = "far", per = "symbol" }
[output]
weights = "book"
"""


def build(text, **more):
    return strata.build(HEAD + text, universe=SYMBOLS, through="2024-06-28", **more)


def decisions(model):
    memory, out = None, []
    for last in (58, 59, 60):
        weights, memory = model.step({"p": {"x": X[:last]}}, memory)
        out.append([weights[s] for s in SYMBOLS])
    return np.array(out)


def test_blocks_are_the_same_as_their_layers():
    model = build(BLOCK + USES)
    np.testing.assert_allclose(decisions(model), decisions(build(BY_HAND)), rtol=1e-14)
    # A file has nothing but the layers.
    again = strata.from_bytes(model.to_bytes())
    assert again.to_bytes() == model.to_bytes()
    names = again.layers({"p": {"x": X}}).keys()
    assert names == {
        *("plain", "sum", "book"),
        *("near", "near.quick", "near.long", "near.kept"),
        *("far", "far.quick", "far.long", "far.kept"),
    }


def test_blocks_can_use_blocks():
    outer = """
[blocks.pair]
needs = ["input", "slow"]
output = "mean"
[blocks.pair.layers]
quick = { type = "formula", of = "$input", value = "2 * $input" }
one = { block = "trend", returns = "quick", slow = "$slow" }
two = { block = "trend", returns = "$input", slow = "$slow" }
mean = { type = "formula", of = ["one", "two.score", "two.long"], value = "one + two.score + two.long" }
[layers]
quick = { type = "formula", of = "p.x", value = "p.x + 1" }
both = { block = "pair", input = "quick", slow = 20 }
book = { type = "weights", of = "both" }
[output]
weights = "book"
"""
    recipe = strata.expand(HEAD + BLOCK + outer)
    layers = recipe["layers"]
    # The outer "quick" and the one inside the block are different layers.
    assert layers["both.quick"]["of"] == "quick"
    assert layers["both.one.quick"]["of"] == "both.quick"
    assert layers["both.two.quick"]["of"] == "quick"
    assert layers["both"]["value"] == "both.one + both.two + both.two.long"
    assert layers["both.two.long"]["window"] == 20
    assert recipe["memory"]["both.two.last"] == {"layer": "both.two", "per": "symbol"}
    x = build(BLOCK + outer).layers({"p": {"x": X}})

    def trend(r):
        return np.maximum(r[-3:].mean(axis=0) - r[-20:].mean(axis=0), -0.1)

    outside = X + 1
    wanted = trend(2 * outside) + trend(outside) + outside[-20:].mean(axis=0)
    np.testing.assert_allclose(x["both"], wanted)


def test_a_library_may_have_more_blocks_than_a_model_uses():
    more = """
[blocks.other]
layers.a = { type = "rank", of = "p.x" }
"""
    assert build(more + BLOCK + USES).to_bytes() == build(BLOCK + USES).to_bytes()


def test_blocks_can_be_trained():
    block = """
[blocks.model]
needs = ["trained", "inputs"]
output = "score"
[blocks.model.layers]
score = { type = "linear", of = "$inputs", data = "$trained" }
[layers]
lag = { type = "lag", of = "p.x", bars = 1 }
one = { block = "model", trained = "first", inputs = ["p.x", "lag"] }
two = { block = "model", trained = "second", inputs = ["p.x", "one"] }
book = { type = "weights", of = "two" }
[output]
weights = "book"
"""
    data = {
        "first": strata.linear(["p.x", "lag"], [2.0, -1.0]),
        "second": strata.linear(["p.x", "one"], [0.5, 3.0]),
    }
    found = build(block, data=data, width={"one": 64}).layers({"p": {"x": X}})["book"]
    np.testing.assert_allclose(found, 0.5 * X[-1] + 3 * (2 * X[-1] - X[-2]))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('block = "trend", returns = "p.x" }', 'block = "tend", returns = "p.x" }', "no block"),
        (
            '"trend", returns = "p.x" }',
            '"trend" }',
            r'layer "near": block "trend" needs \["returns"\]',
        ),
        ("fast = 5", "quick = 5", 'no setting "quick"; it has returns, fast'),
        ('window = "$fast"', 'window = "$fats"', '"\\$fats" is neither in needs nor'),
        ("fast = 5", "fast = 0", 'layer "far.quick": window'),
        ('output = "score"', 'output = "scores"', 'no layer "scores"'),
        ("least = -0.1", "least = -0.1, idle = 2", 'no layer uses its setting "\\$idle"'),
        ("near  =", '"ne-ar" =', "'-' means minus"),
        ("near  =", "p =", "a layer has the same name"),
        (
            'type = "rolling_mean", of = "$returns"',
            'block = "trend", returns = "$returns"',
            "inside",
        ),
        ('type = "rolling_mean", of = "$returns", window = "$fast"', 'of = "$fast"', "of takes an"),
    ],
)
def test_mistakes_say_where_they_are(old, new, message):
    text = BLOCK + USES
    assert old in text
    with pytest.raises(ValueError, match=message):
        build(text.replace(old, new, 1))
