# Compiling models

This guide exports a trained model to a `.sco` file. The file contains the model's inputs,
features, trained parameters, symbols and schedule. The harness runs it without the original project.

## Install the compiler

Install the `strata` package in the project that trains the model. It is built from source and
requires [Rust](https://rustup.rs):

```sh
pip install "strata-compile @ git+https://github.com/sjblanc0/strata-harness#subdirectory=compile/python"
```

To compile PyTorch networks, install `strata-compile[torch]` instead.

## Define the recipe

A recipe describes the model as [pipes](strata-format.md#pipes), its inputs, and
[layers](strata-format.md#layers), which compute features, a score and target weights:

```python
recipe = {
    "name": "day-1",
    "decide": "every 30m from open+30m to close-10m",
    "flat_from": "close-10m",
    "pipes": {
        "bars": {"fields": ["close", "volume"], "per": "symbol", "every": "5m"},
    },
    "layers": {
        "r1": {"type": "return", "of": "bars.close", "bars": 1},
        "r6": {"type": "return", "of": "bars.close", "bars": 6},
        "volume": {"type": "log1p", "of": "bars.volume"},
        "busy": {"type": "rank", "of": "volume"},
        "score": {"type": "linear", "of": ["r1", "r6", "busy"], "data": "model"},
        "book": {"type": "long_short", "of": "score", "fraction": 0.25},
    },
    "output": {"weights": "book"},
}
```

The layers must reproduce the features used in training. See [Layer types](strata-format.md#layer-types)
for the available layers. Recipes can also be written in TOML, and models in the
[Strata language](language.md).

## Build the model

Pass the trained model in `data`, under the name used in the recipe. This example fits a linear model
with NumPy:

```python
import numpy as np
import strata

symbols = ["AAA", "BBB", "CCC", "DDD"]
features = np.random.default_rng(0).normal(size=(500, 3))  # replace with r1, r6 and busy
target = features @ [-1.0, -0.5, 0.1]  # replace with your target
weights = np.linalg.lstsq(features, target)[0]

model = strata.build(
    recipe,
    universe=symbols,
    through="2024-05-31",  # last day of training data
    data={"model": strata.linear(["r1", "r6", "busy"], weights)},
)
```

| Trained with | Layer type | Value for `data` |
|---|---|---|
| LightGBM | `trees` | The booster |
| PyTorch | `network` | The module |
| Linear or logistic regression | `linear` | `strata.linear(features, weights, offset, mean=, scale=, sigmoid=)` |
| Hidden Markov model with normal distributions | `states` | `strata.states(features, means, covariances, transitions, start=, mean=, scale=)` |
| Your own code | `custom` | Path to a WebAssembly file. See [Custom layers](strata-format.md#custom-layers) |

To average several models, list them all in the recipe: `"data": ["a", "b"]`.

`build` raises a `ValueError` listing all problems it finds in a recipe.

### From the command line

`strata compile` builds the same file from a TOML recipe and
[trained data files](strata-format.md#trained-data):

```sh
strata compile day-1.toml --data model=model.json --universe symbols.txt --through 2024-05-31
```

See [`strata compile`](cli.md#strata-compile-file) for all options.

## Verify the model

`model.run` returns the target weights, and `model.layers` returns the latest value of every layer.
Inputs are arrays of bars by symbols, oldest bar first:

```python
close = 100 + np.cumsum(np.random.default_rng(1).normal(size=(7, 4)), axis=0)
volume = np.full((7, 4), 1e6)
pipes = {"bars": {"close": close, "volume": volume}}

np.testing.assert_allclose(model.layers(pipes)["r6"], close[-1] / close[0] - 1)
assert sum(model.run(pipes).values()) == 0
```

Before deploying a model, compare its features, scores and weights with those of the original code on
historical decisions.

## Save and install

```python
model.save("day-1.sco")
```

```sh
strata install day-1.sco
```

See [Deploying Strata models](deploying-models.md) for the next steps. To update the model, repeat the
build with newer data and install the result.

To backtest a model without deploying it, or several versions of it in a walk-forward test, see
[Backtest from Python](backtesting.md#backtest-from-python).

## PyTorch networks

A `network` layer passes 32-bit float tensors to the module. The shapes depend on the layer settings:

| Settings | Input | Output |
|---|---|---|
| none | `x`: symbols x features | One value per symbol |
| `history = 60` | `x`: symbols x bars x features | One value per symbol |
| `symbols = "together"` | `x`: 1 x symbols x features; `mask`: 1 x symbols | 1 x symbols |
| both | `x`: 1 x symbols x bars x features; `mask`: 1 x symbols | 1 x symbols |

```python
recipe["layers"] = {
    "r1": {"type": "return", "of": "bars.close", "bars": 1},
    "volume": {"type": "log1p", "of": "bars.volume"},
    "score": {"type": "network", "of": ["r1", "volume"], "history": 60, "data": "net"},
    "book": {"type": "long_short", "of": "score", "fraction": 0.25},
}
model = strata.build(recipe, universe=symbols, through="2024-05-31", data={"net": module})
```

Requirements and behavior:

- Without `symbols = "together"`, each symbol must be scored independently. `build` rejects modules
  in which one symbol affects the score of another.
- With `symbols = "together"`, `mask` is true for participating symbols. Other symbols are zero in
  `x`, and their outputs are discarded.
- With `history`, all inputs must come from the same pipe. Cross-sectional layers, such as `rank`, and
  session totals have no history and cannot be used as inputs.
- Include input scaling in the module, for example as buffers.
- Symbols with missing inputs are excluded. To substitute a value, add a `fill` layer.
- `build` compares the exported network with the module and fails if the relative difference exceeds
  0.0001.
- Source code and file paths are removed from the export.

LSTM, convolutional, transformer and set-attention networks have been tested. Operations that the
runtime does not support are reported by `build`.

## Limitations

- Python code is not translated. Each step needs a corresponding layer type. See
  [Adding a layer type](../CONTRIBUTING.md#adding-a-layer-type), or run the model as a
  [Python class](writing-models.md).
- Models that learn during trading are not supported. Refit them on a schedule instead.
