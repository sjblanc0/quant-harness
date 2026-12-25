"""The examples and the README have to keep working."""

import tomllib
from pathlib import Path

import pytest

from strata_harness import backtest
from strata_harness.config import Deployment, Workspace

ROOT = Path(__file__).parents[2]
EXAMPLES = Workspace(ROOT / "examples")


@pytest.mark.parametrize("name", [d.name for d in EXAMPLES.deployments()])
def test_example(name):
    d = EXAMPLES.deployment(name)
    model = d.build_model()
    result = backtest(
        model, d.build_market(model.window), "2024-06-20", "2024-07-10",
        limits=d.build_limits(), stress=(),
    )  # fmt: skip
    assert result.fills and not result.halted


def test_the_day_trader_is_flat_overnight_even_after_a_half_day():
    d = EXAMPLES.deployment("intraday-trend")
    seen = {}

    class Watched(type(d.build_model())):
        def decide(self, ctx):
            seen[ctx.now] = dict(ctx.account.positions)
            return super().decide(ctx)

    market = d.build_market(Watched.window)
    backtest(Watched(), market, "2024-07-02", "2024-07-05", stress=())
    first = [at for at in seen if at == min(t for t in seen if t.date() == at.date())]
    assert len(first) == 3 and all(not seen[at] for at in first)
    assert any(seen.values())


def test_the_documented_deployment_is_valid(tmp_path):
    text = (ROOT / "docs" / "configuration.md").read_text()
    text = text.split("## Deployment files")[1].split("```toml\n")[1].split("```")[0]
    (tmp_path / "d.toml").write_text(text)
    d = Deployment.read(tmp_path / "d.toml")
    assert d.build_limits().max_weight == 0.3
    assert tomllib.loads(text)["broker"]["use"] == "alpaca"


def test_the_first_model_guide_works(tmp_path):
    text = (ROOT / "docs" / "writing-models.md").read_text()
    for block, name in (("```python\n", "momentum.py"), ("```toml\n", "momentum.toml")):
        (tmp_path / name).write_text(text.split(block)[1].split("```")[0])
    d = Deployment.read(tmp_path / "momentum.toml")
    d.model = d.model.removeprefix("models.")
    model = d.build_model()
    result = backtest(model, d.build_market(model.window), "2024-01-02", "2024-03-28", stress=())
    assert result.fills
