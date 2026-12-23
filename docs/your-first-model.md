# Write, test and deploy a model

## 1. Write it

In your workspace, `models/momentum.py`:

```python
from dataclasses import dataclass

from quant_harness import Model, weekly


@dataclass
class Momentum(Model):
    lookback: int = 60
    hold: int = 2

    when = weekly(at="close+5m")
    window = "200D"

    def decide(self, ctx):
        close = ctx.history("close", self.lookback)
        best = (close.iloc[-1] / close.iloc[0]).nlargest(self.hold).index
        return {symbol: 1 / self.hold for symbol in best}
```

`window` is in calendar days: make it comfortably longer than the lookback in sessions.

## 2. Describe the deployment

`deployments/momentum.toml`:

```toml
model = "models.momentum:Momentum"
symbols = ["AAA", "BBB", "CCC", "DDD"]

[params]
lookback = 60

[limits]
max_drawdown = 0.2
```

To run a variant, copy the file and change `[params]`. The file's name is the deployment's name.

## 3. Backtest, then paper trade

```sh
harness backtest momentum --start 2018-01-01
harness up -d
```

The synthetic prices contain patterns that are easy to learn, so good results on them mean nothing.
Use them to check the code, then point `[data]` at real prices.

## Models that learn

Add `refit` and `fit`. What `fit` returns is saved, survives restarts, and arrives as `ctx.fitted`:

```python
refit = monthly(at="close+5m")


def fit(self, ctx):
    return train(ctx.history("close"))


def decide(self, ctx):
    return ctx.fitted.predict(...)
```

See [refitting.md](refitting.md) for separate trainers, slow training, and going back to an older
model.

## Bringing an existing model

| You have | Do this |
|---|---|
| A function from prices to weights | call it from `decide` with `ctx.history(...)` |
| A project that already computes daily weights | export a [signal file](signals.md); no code moves |
| A trained file on disk | load it in the constructor; leave out `refit` |
| Code in another package | install it beside the harness (`uv tool install --with ../my-package ...`), or import it from the workspace |
| Extra inputs (fundamentals, signals) | a `[tables.NAME]` section and `ctx.table("NAME")` |
| Memory between decisions | `ctx.state`, a dictionary of JSON values |
| A combination of models | call the others' logic from one model's `decide` and blend the weights |

Then compare the harness's backtest with your own for the same dates. Differences usually come from
fill prices (the harness trades at the *next* open) or costs.
