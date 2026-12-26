"""The example of a custom layer, built and compared with the same filter in Python."""

import shutil
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pytest
import strata

SOURCE = Path(__file__).parents[3] / "examples" / "custom-layer" / "kalman.rs"
TARGET = "wasm32-unknown-unknown"
RECIPE = """
name = "t"
decide = "daily at close+5m"
[pipes.p]
fields = ["price"]
per = "symbol"
every = "1D"
gaps = "keep"
[layers]
noise = { type = "formula", of = "p.price", value = "2 + 0 * first(p.price, 0)" }
level = { type = "custom", of = ["p.price", "noise"], history = 40, data = "kalman" }
book = { type = "weights", of = "level" }
[output]
weights = "book"
"""


@pytest.fixture(scope="module")
def code(tmp_path_factory):
    rustc = shutil.which("rustc")
    out = tmp_path_factory.mktemp("code") / "kalman.wasm"
    asked = [rustc, "--target", TARGET, "--crate-type", "cdylib", "-O", SOURCE, "-o", out]
    done = rustc and subprocess.run(asked, capture_output=True, text=True)
    if not done or (
        done.returncode and TARGET in done.stderr and "not be installed" in done.stderr
    ):
        pytest.skip(f"needs rustc with the target {TARGET}")
    assert done.returncode == 0, done.stderr
    return out


def filtered(prices):
    level, doubt = np.nan, 1.0
    for price in prices[~np.isnan(prices)]:
        if np.isnan(level):
            level = price
            continue
        doubt += 1
        gain = doubt / (doubt + 2)
        level += gain * (price - level)
        doubt *= 1 - gain
    return level


def test_the_example(code):
    rng = np.random.default_rng(2)
    prices = 100 + rng.normal(size=(70, 3)).cumsum(axis=0)
    prices[rng.random(prices.shape) < 0.1] = np.nan
    prices[-1] = [101.0, 99.0, np.nan]
    given = {"p": {"price": prices}}
    model = strata.build(
        tomllib.loads(RECIPE),
        universe=["AAA", "BBB", "CCC"],
        through="2024-06-28",
        data={"kalman": code},
    )
    wanted = [filtered(prices[-40:, i]) for i in range(3)]
    found = strata.from_bytes(model.to_bytes()).layers(given)["level"]
    np.testing.assert_allclose(found, wanted, rtol=1e-12)
    # With fewer bars than it asks for, the first ones are missing.
    short = model.layers({"p": {"price": prices[-9:]}})["level"]
    np.testing.assert_allclose(short, [filtered(prices[-9:, i]) for i in range(3)], rtol=1e-12)
