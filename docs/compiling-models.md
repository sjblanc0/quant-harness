# Compiling models

This guide turns a trained model into a `.sco` file. The file contains the model's inputs, features, trained
parameters, symbols and schedule. The harness runs it without the original project.

A model consists of two files:

| File | Contents |
|---|---|
| `day-1.strata` | The model: inputs, features, score and portfolio, in the [Strata language](language.md) |
| `training.py` | Python that trains the model, or loads the result of a training |

## Install the compiler

Install the `strata` package in the project that trains the model. It is built from source and
requires [Rust](https://rustup.rs):

```sh
pip install "strata-compile @ git+https://github.com/sjblanc0/strata-harness#subdirectory=compile/python"
```

To compile PyTorch networks, install `strata-compile[torch]` instead.

The harness includes the compiler as `strata compile`. Installing it in the project as well lets `training.py` use the
libraries of the project.

## Write the model

```python
# day-1.strata
from training import scorer, symbols, through

model(
    name="day-1",
    decide="every 30m from open+30m to close-10m",
    flat_from="close-10m",
    universe=symbols,
    through=through,
)

bars = pipe("close", "volume", per="symbol", every="5m")

r1 = change(bars.close, 1)
r6 = change(bars.close, 6)
busy = rank(log1p(bars.volume))

score = scorer(r1, r6, busy)
output(weights=long_short(score, 0.25))
```

`r1`, `r6` and `busy` must reproduce the features used in training. See the [Functions reference](functions.md) for
what is available.

Check the script at any time. This does not run the training:

```sh
strata check day-1.strata
```

## Train or load the model

This example fits a linear model with NumPy:

```python
# training.py
import numpy as np
import strata

symbols = ["AAA", "BBB", "CCC", "DDD"]
through = "2024-05-31"  # last day of training data

features = np.random.default_rng(0).normal(size=(500, 3))  # replace with r1, r6 and busy
target = features @ [-1.0, -0.5, 0.1]  # replace with your target
weights = np.linalg.lstsq(features, target)[0]
scorer = strata.linear(["r1", "r6", "busy"], weights)
```

| Trained with | Value in `training.py` |
|---|---|
| LightGBM | The booster, or the `Path` of its text file |
| PyTorch | The module. See [PyTorch networks](#pytorch-networks) |
| Linear or logistic regression | `strata.linear(features, weights, offset, mean=, scale=, sigmoid=)` |
| Hidden Markov model with normal distributions | `strata.states(features, means, covariances, transitions, start=, mean=, scale=)` |
| Your own code | The `Path` of a WebAssembly file. See [Custom layers](functions.md#custom-layers) |

A list of models of the same type is averaged.

`training.py` runs every time the model is compiled. If training takes long, save the result and load it here. See
[Python modules](language.md#python-modules) for the details.

## Compile

```sh
strata compile day-1.strata
```

This writes `day-1.sco`. All problems in the script are reported at once. Run it in the environment that has the
libraries of `training.py`. If the harness is not installed there, use `python -m strata compile day-1.strata`.

### From Python

`strata.build` returns the compiled model. Its arguments replace what the script imports or says, for example to
compile one model for each period of a [walk-forward test](backtesting.md#walk-forward-tests):

```python
from pathlib import Path

import strata

earlier = strata.build(
    Path("day-1.strata"),
    through="2024-02-29",
    data={"scorer": strata.linear(["r1", "r6", "busy"], [-0.9, -0.4, 0.1])},
)
```

## Verify the model

`model.run` returns the target weights, and `model.layers` returns the latest value of every name in the script.
Inputs are arrays of bars by symbols, oldest bar first:

```python
import numpy as np

model = strata.load("day-1.sco")
close = 100 + np.cumsum(np.random.default_rng(1).normal(size=(7, 4)), axis=0)
volume = np.full((7, 4), 1e6)
pipes = {"bars": {"close": close, "volume": volume}}

np.testing.assert_allclose(model.layers(pipes)["r6"], close[-1] / close[0] - 1)
assert sum(model.run(pipes).values()) == 0
```

Before deploying a model, compare its features, scores and weights with those of the original code on
historical decisions.

## Install

```sh
strata install day-1.sco
```

See [Deploying Strata models](deploying-models.md) for the next steps. To update the model, compile it again with
newer data and install the result, or let the harness [retrain it on a schedule](refitting.md#strata-models).

To backtest a model without deploying it, see [Backtest from Python](backtesting.md#backtest-from-python).

## PyTorch networks

A network receives 32-bit float tensors. The shapes depend on the arguments of the call:

| Settings | Input | Output |
|---|---|---|
| none | `x`: symbols x features | One value per symbol |
| `history=60` | `x`: symbols x bars x features | One value per symbol |
| `symbols="together"` | `x`: 1 x symbols x features; `mask`: 1 x symbols | 1 x symbols |
| both | `x`: 1 x symbols x bars x features; `mask`: 1 x symbols | 1 x symbols |

```python
# day-1.strata
from training import net

r1 = change(bars.close, 1)
volume = log1p(bars.volume)
score = net(r1, volume, history=60)
```

`net` is a module in `training.py`, or passed with `strata.build(..., data={"net": module})`.

Requirements and behavior:

- Without `symbols="together"`, each symbol must be scored independently. The compiler rejects modules
  in which one symbol affects the score of another.
- With `symbols="together"`, `mask` is true for participating symbols. Other symbols are zero in
  `x`, and their outputs are discarded.
- With `history`, all inputs must come from the same pipe. Cross-sectional functions, such as `rank`, and
  session totals have no history and cannot be used as inputs.
- Include input scaling in the module, for example as buffers.
- Symbols with missing inputs are excluded. To substitute a value, use `first(x, 0)`.
- The compiler compares the exported network with the module and fails if the relative difference exceeds
  0.0001.
- Source code and file paths are removed from the export.

LSTM, convolutional, transformer and set-attention networks have been tested. Operations that the
runtime does not support are reported.

## Limitations

- Python code of a model is not translated. Each step needs a corresponding [function](functions.md). For other
  calculations, write a [custom layer](functions.md#custom-layers), or run the model as a
  [Python class](writing-models.md).
- Models that learn during trading are not supported. Refit them on a schedule instead.
