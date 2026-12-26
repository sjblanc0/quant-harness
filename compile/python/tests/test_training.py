"""From a model in memory to a compiled one: no file in between, and the same numbers out."""

import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import strata
from scripts import follow_the_guide

SYMBOLS = [f"S{i}" for i in range(12)]
BARS = 8


def recipe(**score):
    """As a dictionary, which is all a recipe is."""
    return {
        "name": "m",
        "decide": "every 5m",
        "pipes": {"bars": {"fields": ["x", "y", "z"], "per": "symbol", "every": "1m"}},
        "layers": {
            "score": {"of": ["bars.x", "bars.y", "bars.z"], "data": "it", **score},
            "book": {"type": "long_short", "of": "score", "fraction": 0.25},
        },
        "output": {"weights": "book"},
    }


def compile(score, it, universe=SYMBOLS):
    return strata.build(score, universe=universe, through="2024-06-28", data={"it": it})


@pytest.fixture
def values():
    return np.random.default_rng(1).normal(size=(BARS, len(SYMBOLS), 3))


def scores(model, values):
    pipes = {"bars": dict(zip("xyz", np.moveaxis(values, 2, 0), strict=True))}
    return model.layers(pipes)["score"]


def test_a_linear_model(values):
    weights, mean, scale = np.array([1.0, -2, 0.5]), np.array([0.1, 0, 0]), np.array([1, 2, 3])
    it = strata.linear(["a", "b", "c"], weights, 0.3, mean=mean, scale=scale, sigmoid=True)
    found = scores(compile(recipe(type="linear"), it), values)
    wanted = 1 / (1 + np.exp(-((values[-1] - mean) / scale @ weights + 0.3)))
    np.testing.assert_allclose(found, wanted, rtol=1e-12)


def test_lightgbm_as_it_comes_out_of_training(values):
    lightgbm = pytest.importorskip("lightgbm", exc_type=(ImportError, OSError))
    x = np.random.default_rng(2).normal(size=(400, 3))
    data = lightgbm.Dataset(x, (x[:, 0] - x[:, 1] ** 2 > 0).astype(int))
    booster = lightgbm.train({"objective": "binary", "verbose": -1}, data, 5)
    wanted = booster.predict(values[-1])
    learner = SimpleNamespace(booster_=booster)  # as its scikit-learn classes have
    for it in (booster, learner):
        np.testing.assert_allclose(scores(compile(recipe(type="trees"), it), values), wanted)


def test_what_cannot_be_compiled():
    with pytest.raises(TypeError, match="not list"):
        compile(recipe(type="linear"), [1, 2])
    with pytest.raises(ValueError, match='layer of type "linear", not "trees"'):
        compile(recipe(type="trees"), strata.linear(["a", "b", "c"], [1, 2, 3]))
    with pytest.raises(ValueError, match="recipe: missing field"):
        strata.build({"name": "m"}, universe=SYMBOLS, through="2024-06-28")
    for toml in ("name = 'm'", "day.toml", Path("day.toml")):
        with pytest.raises(ValueError, match="end in .strata"):
            strata.build(toml, universe=SYMBOLS, through="2024-06-28")


def networks():
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    nn = torch.nn

    class Recurrent(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm, self.rnn = nn.BatchNorm1d(BARS), nn.LSTM(3, 16, 2, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(16, 1))

        def forward(self, x):
            return self.head(self.rnn(self.norm(x))[0][:, -1])

    class Attention(nn.Module):
        """Over bars, then over symbols."""

        def __init__(self):
            super().__init__()
            self.enter, self.head = nn.Linear(3, 16), nn.Linear(16, 1)
            layer = nn.TransformerEncoderLayer(16, 2, 32, 0.1, "gelu", batch_first=True)
            self.bars = nn.TransformerEncoder(layer, 1)
            self.symbols = nn.MultiheadAttention(16, 2, batch_first=True)

        def forward(self, x, mask):
            batch, symbols, bars, features = x.shape
            h = self.bars(self.enter(x).view(batch * symbols, bars, 16))[:, -1]
            h = h.view(batch, symbols, 16)
            return self.head(h + self.symbols(h, h, h, key_padding_mask=~mask)[0]).squeeze(-1)

    class Convolution(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv, self.head = nn.Conv1d(3, 8, 3, dilation=2), nn.Linear(8, 1)

        def forward(self, x):
            h = nn.functional.pad(x.transpose(1, 2), (4, 0))
            return self.head(nn.functional.gelu(self.conv(h))[:, :, -1])

    torch.manual_seed(0)
    return torch, {"recurrent": Recurrent(), "attention": Attention(), "conv": Convolution()}


@pytest.mark.parametrize("kind", ["recurrent", "attention", "conv"])
def test_a_pytorch_module_gives_the_same_numbers(kind, values, capfd):
    torch, modules = networks()
    module, together = modules[kind], kind == "attention"
    score = recipe(type="network", history=BARS, **({"symbols": "together"} if together else {}))
    model = compile(score, module)
    assert module.training and capfd.readouterr() == ("", "")  # left as it was, and no chatter
    values[2, 3] = values[-1, 7] = np.nan  # one symbol with a bar too few, and one not there
    there = np.array([i not in (3, 7) for i in range(len(SYMBOLS))])
    x = torch.tensor(np.where(there[:, None, None], np.moveaxis(values, 0, 1), 0)).float()
    with torch.no_grad():
        module.eval()
        wanted = module(x[None], torch.tensor(there)[None])[0] if together else module(x)[:, 0]
    wanted = np.where(there, wanted.numpy(), np.nan)
    np.testing.assert_allclose(scores(model, values), wanted, atol=1e-5)
    again = strata.from_bytes(model.to_bytes())
    np.testing.assert_array_equal(scores(again, values), scores(model, values))
    assert b"test_training" not in model.to_bytes()


def test_networks_that_cannot_be_compiled():
    torch, modules = networks()
    score = recipe(type="network", history=BARS)
    with pytest.raises(ValueError, match="one number per symbol, not"):
        compile(score, torch.nn.Linear(3, 1))
    with pytest.raises(ValueError, match="no layer of type 'network'"):
        compile(recipe(type="trees"), modules["conv"])
    onnx = io.BytesIO()
    torch.onnx.export(modules["conv"], (torch.randn(5, BARS, 3),), onnx, dynamo=False)
    with pytest.raises(ValueError, match="exported for 5 symbols, not 12"):
        compile(score, onnx.getvalue())


def test_the_guide_works(tmp_path, monkeypatch):
    guide = (Path(__file__).parents[3] / "docs" / "compiling-models.md").read_text()
    monkeypatch.chdir(tmp_path)
    [network] = follow_the_guide(guide, tmp_path)
    assert strata.load("day-1.sco").name == "day-1"

    torch, _ = networks()

    class Module(torch.nn.Module):
        def forward(self, x):
            assert tuple(x.shape) == (4, 60, 2)
            return x[:, -1].sum(1)

    imported, layers = network.split("\n\n", 1)
    head = """
model(name="t", decide="every 30m", universe=["A", "B", "C", "D"], through="2024-05-31")
bars = pipe("close", "volume", per="symbol", every="5m")
"""
    path = tmp_path / "network.strata"
    path.write_text(f"{imported}\n{head}{layers}output(weights=weights(score))\n")
    model = strata.build(path, data={"net": Module()})
    assert "score" in json.loads(model.describe())["recipe"]["layers"]
