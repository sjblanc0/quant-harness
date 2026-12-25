# Refitting

Models can be retrained on a schedule. The harness runs the fit, activates the result and keeps
earlier versions for rollback.

This page covers Python models. For compiled models, see
[Updating a model](deploying-models.md#updating-a-model).

## Training within the model

Define a `refit` schedule and a `fit` method:

```python
from strata_harness import Model, daily, monthly


class MyModel(Model):
    when = daily(at="close+10m")
    refit = monthly(at="close+5m")
    window = "1500D"  # history that fit() and decide() can see

    def fit(self, ctx):
        return train(ctx.history("close"))  # anything Python can pickle

    def decide(self, ctx):
        return weights_from(ctx.fitted, ctx.history("close", 60))
```

`fit` can access prices and tables up to `ctx.now`, but not the portfolio. It can return any object
that Python can pickle.

If the result is expensive to unpack, define `load`. It runs once when a version is activated, and its
return value becomes `ctx.fitted`:

```python
    def load(self, fitted):
        return parse(fitted)
```

## Using a separate trainer

A trainer is a class with a `fit` method, selected in the deployment:

```python
# models/train.py
from strata_harness import monthly


class Trainer:
    when = monthly(at="close+5m")  # optional: overrides the model's `refit`

    def __init__(self, years=5):
        self.years = years

    def fit(self, ctx):
        ...
        return new_model
```

```toml
[refit]
use = "models.train:Trainer"
keep = 5            # how many fitted models to hold on to (5 is the default)
years = 8           # everything else goes to the trainer
```

A trainer can also start a remote job or download a result. Backtests call the trainer on the same
schedule.

## Execution

1. The fit starts in the background, using data available at that time.
2. A decision due during the fit waits for it, for up to `grace`.
3. If the fit takes longer, the decision uses the current version. The new version is activated when it
   is ready.
4. If the fit fails, the current version stays active and the error is logged.

A new deployment fits once at startup and does not trade until the fit succeeds.

Backtests assume that a fit completes instantly. If a fit takes an hour, schedule it at least an hour
before the decision that depends on it.

## Validating a fit

To reject a result, raise an exception in `fit`. The current version stays active:

```python
    def fit(self, ctx):
        model = train(...)
        if score(model, recent) < 0:
            raise ValueError("validation failed")
        return model
```

## Versions and rollback

```sh
strata versions NAME
strata rollback NAME
strata refit NAME
```

`rollback` activates the previous version, or the one given with `--to`. It takes effect at the next
decision and lasts until a refit produces a new version.

The number of versions is set by `keep` in `[refit]`. Versions are stored in `strata.db`.

## Different schedules for components

A deployment has one refit schedule. To train components at different intervals, schedule the most
frequent one and reuse the others:

```python
class LayeredTrainer:
    when = weekly(at="close+5m")

    def __init__(self):
        self.regime, self.month = None, None

    def fit(self, ctx):
        if self.month != (ctx.now.year, ctx.now.month):  # slow layer: monthly
            self.regime = train_regime(ctx)
            self.month = (ctx.now.year, ctx.now.month)
        return {"regime": self.regime, "ranker": train_ranker(ctx)}  # fast layer: weekly
```

The state of a trainer is not saved. After a restart, all components are trained again.
