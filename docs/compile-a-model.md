# Compile a model

Your research project trains a model. **Compiling** turns it into one `.strata` file with everything
it needs to run: inputs, features, trained numbers, symbols and schedule. The harness runs that file
without any of the research code.

It takes one function, `strata.build`, called where you train. It works from memory: there is no
recipe file or model dump to manage.

## 1. Install the compiler

Add it to the research project. It is not on PyPI yet, so it is built on your machine, which needs
[Rust](https://rustup.rs) and takes a few minutes the first time:

```sh
pip install "strata-compile @ git+https://github.com/sjblanc0/strata-harness#subdirectory=compile/python"
```

For PyTorch networks, write `strata-compile[torch] @ ...` instead. While the repository is private, use
`git+ssh://git@github.com/sjblanc0/strata-harness`.

## 2. Describe the model

The description is called a **recipe**. **Pipes** are the inputs it needs. **Layers** turn them into
features, a score and target weights. A plain dictionary is enough:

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

The layers have to compute the features exactly as your training code did.
[All layer types](../compile/README.md#layers-where-the-pipes-are-consumed) are listed with
their settings. The same recipe can be written as TOML text, if you prefer that.

## 3. Build it from the trained model

`data` gives each trained layer its model, under the name the recipe uses. Here, a linear model
fitted with NumPy:

```python
import numpy as np
import strata

symbols = ["AAA", "BBB", "CCC", "DDD"]
features = np.random.default_rng(0).normal(size=(500, 3))  # yours: r1, r6 and busy
target = features @ [-1.0, -0.5, 0.1]  # yours: what came after
weights = np.linalg.lstsq(features, target)[0]

model = strata.build(
    recipe,
    universe=symbols,
    through="2024-05-31",  # the last day of data it was trained on
    data={"model": strata.linear(["r1", "r6", "busy"], weights)},
)
```

| Trained with | Layer type | Pass as `data` |
|---|---|---|
| LightGBM | `trees` | the trained model itself |
| PyTorch | `network` | the module itself |
| Linear or logistic regression | `linear` | `strata.linear(features, weights, offset, mean=, scale=, sigmoid=)` |

For several models whose predictions are averaged, such as different seeds, name them all:
`"data": ["a", "b"]`.

If something does not fit, `build` raises a `ValueError` that lists every problem and names the
layer.

## 4. Compare it with your research code

Do this for every export. `model.run` takes arrays of bars x symbols, oldest bar first, and gives
the target weights. `model.layers` gives the newest value of every layer:

```python
close = 100 + np.cumsum(np.random.default_rng(1).normal(size=(7, 4)), axis=0)
volume = np.full((7, 4), 1e6)
pipes = {"bars": {"close": close, "volume": volume}}

np.testing.assert_allclose(model.layers(pipes)["r6"], close[-1] / close[0] - 1)
assert sum(model.run(pipes).values()) == 0  # as much long as short
```

Compare on real decisions from your backtest: first the features, then the score, then the weights.

## 5. Install it

```python
model.save("day-1.strata")
```

```sh
strata install day-1.strata      # for yourself; with sudo, for the whole system
```

Then [deploy it](strata-models.md#2-deploy-the-folder) with `model = "day-1"`. To refit, run the same
steps on newer data and install the new file: deployments pick it up, and keep the older ones for a
while.

If you want to backtest across refits, save every version into one folder instead, named after its
last training day: `model.save(f"models/day-1/{model.through}.strata")`.

## PyTorch networks

A `network` layer calls your module with a tensor of 32-bit floats:

| Settings | Your module gets | and returns |
|---|---|---|
| none | `x`: symbols x features | one number per symbol |
| `history = 60` | `x`: symbols x bars x features, oldest bar first | one number per symbol |
| `symbols = "together"` | `x`: 1 x symbols x features, `mask`: 1 x symbols | 1 x symbols |
| both | `x`: 1 x symbols x bars x features, and `mask` | 1 x symbols |

```python
recipe["layers"] = {
    "r1": {"type": "return", "of": "bars.close", "bars": 1},
    "volume": {"type": "log1p", "of": "bars.volume"},
    "score": {"type": "network", "of": ["r1", "volume"], "history": 60, "data": "net"},
    "book": {"type": "long_short", "of": "score", "fraction": 0.25},
}
model = strata.build(recipe, universe=symbols, through="2024-05-31", data={"net": module})
```

- **Without `together`** each symbol is scored by itself. A module that lets one symbol change
  another's score is refused.
- **With `together`** the module can compare symbols, as attention does. `mask` is true for the
  symbols that take part; the others have zeros in `x`, and what comes out for them is dropped.
- **With `history`** all inputs come from the same pipe. Layers that compare symbols, such as `rank`,
  and those that sum up a session only have a newest value, so they cannot be inputs.
- **Scaling belongs in the module**, for example as buffers for the mean and standard deviation, so
  that it can never differ from training.
- **Missing values** never reach a network. A symbol with any value missing is left out. Use a `fill`
  layer first if your network was trained with, say, zeros instead.
- `build` exports a copy in evaluation mode and compares it with your module. It refuses a
  difference above 0.0001 of the result, or of 1 for small results. The usual difference is about
  0.000001.
- Source code and file paths that PyTorch writes into its exports are removed.

LSTM, convolution, transformer and set-attention networks have been tried. An operation that the
engine lacks is reported by `build`, not in live trading. Models that learn while they trade cannot
be compiled; refit those on a schedule instead.

## What cannot be compiled

Strata does not translate Python. A step without a matching layer type has to be added to Strata
first, in [`layers.rs`](../compile/src/layers.rs) and
[`run.rs`](../compile/src/run.rs). Until then, the harness can run such a model as
[a Python class](your-first-model.md).
