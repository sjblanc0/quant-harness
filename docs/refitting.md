# Refitting

Some models have to be trained again as the market moves. In the harness, training is a part you
plug in: something with a `fit` method that looks at the data and returns a new model. The harness
decides when to call it, puts the result in charge, and keeps the old ones for a while.

```
schedule ──> fit(ctx) ──> new fitted model ──> in charge from the next decision
                              └─ the last few are kept, older ones are deleted
```

## The simple way: the model trains itself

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

`fit` sees prices and tables up to `ctx.now`, and never the portfolio. Return what `decide` needs:
coefficients, a tree model, a dictionary of several models, or a network's weights as bytes.

If the result is slow to unpack, such as a large tree model, do that in `load`. It runs once when a
model takes charge, and what it returns becomes `ctx.fitted`:

```python
    def load(self, fitted):
        return parse(fitted)
```

## Plugging in a trainer

Keep training apart from trading, and swap it in the settings without touching the model:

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

A trainer can do anything that ends in an object: train here, start a job on a bigger machine and
wait for it, or download the result. Backtests call the same trainer on the same schedule.

## What happens on refit day

1. The fit starts in the background with the data known at that moment.
2. A decision due soon after waits for it, for up to `grace` (10 minutes unless you change it).
3. If training takes longer, the decision goes ahead with the current model. The new one takes over
   when it is ready. Training never costs you a decision.
4. If training fails, the current model stays in charge and the failure is in `harness log`.

A backtest assumes that the new model is ready at once. If yours trains for an hour, schedule
`refit` that much earlier than the decision that should use it, so that both tell the same story.

To refuse a bad model, check it in `fit` and raise an error:

```python
    def fit(self, ctx):
        model = train(...)
        if score(model, recent) < 0:
            raise ValueError("worse than nothing on recent data; keeping the current model")
        return model
```

A new deployment trains once when it first starts, and does not trade before that succeeds.

## Old models

```sh
harness models NAME        # every version kept, and which is in charge
harness rollback NAME      # go back to the one before (or --to VERSION)
harness refit NAME         # train now, outside the schedule
```

A rollback takes effect at the next decision and lasts until a refit brings a model
that differs from the newest one. Raise `keep` for a
longer history. Models are stored in `.harness/harness.db`, so many large ones make it grow.

## Several layers with their own schedules

One deployment has one refit schedule. For layers that retrain at different times, let one trainer
run on the most frequent schedule and keep the slower layers from last time:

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

After a restart the slow layer is trained again, since the trainer itself is not saved.

## Models trained somewhere else

If a research project already trains the model on its own schedule, do not move the training here.
Export each trained version as a [`.strata` file](strata-models.md); the harness picks up the newest and
runs it.
