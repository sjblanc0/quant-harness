# Run a model trained in another project

A **bundle** is one file holding a trained model: its parameters, its feature list, the symbols it
trades, and the name of the class that runs it. Your research project exports one each time it
trains. The harness loads it and runs it on fresh prices, as often as its schedule says, down to
every minute.

```
research project                              harness
history → features → training ──> bundles/day-1/2024-06-28.bundle ──> decide() on every bar
```

The harness always runs the model. It does not trade lists of weights decided elsewhere.

## 1. Write the class that runs it

It belongs in your research project, beside the code that computes the features, so training and
trading use the same code. It is an ordinary harness model with a `load`:

```python
# research/serving.py
import lightgbm

from strata_harness import Model, intraday


class DayTrader(Model):
    when = intraday("5m", start="open+30m", end="close-10m")
    window = "5D"

    def load(self, bundle):  # once per version, not per decision
        booster = lightgbm.Booster(model_str=bundle.text("trees.txt"))
        bundle.verify(booster.predict)  # refuse it if it predicts differently here
        return booster, bundle.features

    def decide(self, ctx):
        booster, features = ctx.fitted
        scores = booster.predict(my_features(ctx.history("close"))[features])
        return my_weights(scores, ctx.symbols)
```

## 2. Export each trained version

```python
from strata_harness import Bundle

Bundle(
    "day-1",
    model="research.serving:DayTrader",
    through="2024-06-28",  # last day of data it was trained on
    universe=symbols,
    features=["r1", "r5", "volume"],  # in the order the model expects
    params={"horizon": 30},
    files={
        "trees.txt": booster.model_to_string(),  # the library's own format
        "scale.npy": scale,  # numpy arrays
        "check_inputs.npy": x[:100],  # a few inputs, and what the model says
        "check_outputs.npy": booster.predict(x[:100]),
    },
).publish("/path/to/my-desk/bundles/day-1")  # writes 2024-06-28.bundle
```

Save tree models as their library's text and networks as `safetensors` bytes. Do not put pickles in
a bundle: they can run code when opened, and break when a library is upgraded.

## 3. Deploy the folder

```toml
# deployments/day-1.toml
model = "bundles/day-1"     # the class and the symbols come from the newest bundle

[data]
use = "alpaca"
freq = "1min"

[refit]                     # optional; these are the defaults
at = "open-45m"             # when to look for a new version each day
keep = 5
```

Install the research project where the harness runs (`uv pip install -e ~/research`), because the
class and its libraries are needed there. Nothing about them is needed in this repository.

## New versions

Copy a new bundle into the folder and it takes charge at the next look. Everything in
[refitting.md](refitting.md) applies: `keep` older versions stay, and `harness models`, `rollback`
and `refit` work.

- **A version that is damaged or does not load** is refused, and the current model stays.
- **Nothing new in the folder** changes nothing, so a rollback stands until a newer bundle arrives.
- **In a backtest** each day gets the newest version trained only on days before it. Publish older
  versions too if you want to backtest further back.
- **Changed code or symbols** need a restart of the daemon. Upgrading the research project can also
  change how older versions behave.

## What is inside

```sh
harness bundle bundles/day-1/2024-06-28.bundle
```

A zip file holding `manifest.json` and the files it lists, each with its SHA-256, so any language
can read it. The fields are described in [`bundle.py`](../harness/src/strata_harness/bundle.py).
