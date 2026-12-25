# Writing models

A model is a subclass of `strata_harness.Model` with a `decide` method that returns target weights.

## Implement the model

Create `models/momentum.py` in your workspace:

```python
from dataclasses import dataclass

from strata_harness import Model, weekly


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

| Attribute | Default | Description |
|---|---|---|
| `when` | `daily(at="close+5m")` | Schedule for `decide` |
| `refit` | `None` | Schedule for `fit`, for models that are trained |
| `window` | `"400D"` | History available to the model, in calendar days |

Constructor arguments are the model's parameters. They are set in the `[params]` table of the
deployment.

`window` must cover the longest lookback. Allow for weekends and holidays: 60 sessions span about 90
calendar days.

## Return values

| `decide` returns | Effect |
|---|---|
| A mapping or Series of symbol to weight | Trade to these weights, as fractions of equity |
| `{}` | Close all positions |
| `None` | Keep current positions |

## The context object

`decide` and `fit` receive a context, `ctx`, containing only data available at the time of the call.

| Member | Description |
|---|---|
| `ctx.now` | Time of the decision |
| `ctx.symbols` | Symbols of the deployment |
| `ctx.history(field, n)` | Last `n` completed bars as a DataFrame of time by symbol. `field` is `open`, `high`, `low`, `close` or `volume` |
| `ctx.table(name)` | Rows of an [additional table](extending.md#tables) known by `ctx.now` |
| `ctx.fitted` | Result of the most recent `fit` |
| `ctx.weights` | Current positions as fractions of equity |
| `ctx.account` | Current account. `None` during `fit` |
| `ctx.closes_at` | Close of the current or latest session |
| `ctx.state` | JSON-serializable dictionary that persists between decisions |

## Schedules

Times are relative to the exchange session and follow its calendar.

| Schedule | Runs |
|---|---|
| `daily(at="close+5m")` | After every session |
| `daily(every=5)` | Every fifth session |
| `weekly(at="close", on="last")` | On the last session of the week |
| `monthly(on="first")` | On the first session of the month |
| `intraday("5m", start="open+30m", end="close-10m")` | Every five minutes within the given range |
| `daily(at="09:45") \| daily(at="close")` | On both schedules |

A decision must fall on a bar boundary or outside the session. For example, deciding at `close-10m`
requires bars of 10 minutes or shorter.

## Create a deployment

Create `deployments/momentum.toml`:

```toml
model = "models.momentum:Momentum"
symbols = ["AAA", "BBB", "CCC", "DDD"]

[params]
lookback = 60

[limits]
max_drawdown = 0.2
```

The file name is the deployment name. To run a variant, copy the file and change `[params]`. See
[Deployment files](configuration.md#deployment-files) for all settings.

## Backtest and run

```sh
strata backtest momentum --start 2018-01-01
strata up -d
```

Orders fill at the open of the next bar, in backtests and in simulated paper trading. See
[Backtesting](backtesting.md).

> [!NOTE]
> Synthetic prices contain artificial patterns. Use them to test code, not to evaluate a model.

## Models that are trained

Define `refit` and `fit`. The value returned by `fit` is stored and passed to `decide` as
`ctx.fitted`:

```python
refit = monthly(at="close+5m")


def fit(self, ctx):
    return train(ctx.history("close"))


def decide(self, ctx):
    return ctx.fitted.predict(...)
```

See [Refitting](refitting.md) for trainers, long-running fits and rollback.

## Porting an existing model

| Existing model | Approach |
|---|---|
| Function from prices to weights | Call it from `decide` with `ctx.history(...)` |
| Trained file on disk | Load it in the constructor and omit `refit` |
| Code in another package | Install it with `uv tool install --with`, or import it from the workspace |
| Model trained in another project | [Compile it](compiling-models.md) to a `.strata` file |
| Additional inputs | Add a `[tables.NAME]` section and read it with `ctx.table("NAME")` |
| State between decisions | Store it in `ctx.state` |
| Combination of models | Call each model from one `decide` method and blend the weights |

After porting, compare the backtest with your own over the same dates. The most common sources of
differences are fill prices and costs.
