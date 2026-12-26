# Refitting

Models can be retrained on a schedule. The harness runs the fit, activates the result and keeps
earlier versions for rollback.

| Model | How it is retrained |
|---|---|
| Strata model | [A command](#strata-models) that gets the collected data and saves a new `.sco` file |
| Python model | [A `fit` method](#training-within-the-model) or [a trainer](#using-a-separate-trainer) |

[Execution](#execution) and [versions](#versions-and-rollback) are the same for both. Strata models can also be
trained elsewhere and [installed as a new file](deploying-models.md#updating-a-model).

## Strata models

The harness starts a command of yours, gives it the [data it collected](collected-data.md) and activates the
model that the command saves. It knows nothing else about the training. The command can use any language,
library or Python environment.

```toml
# deployments/day-1.toml
model = "day-1"

[refit]
run = "/home/me/research/.venv/bin/python train.py"
when = "monthly at close+2h"
keep = 5
rounds = 300        # any other key is passed on to the training
```

```python
# train.py, in the workspace
from pathlib import Path

import lightgbm as lgb
import strata

job = strata.job()
bars = job.read("bars")  # a DataFrame: time, symbol, known_at and the fields
features, target = prepare(bars)  # your code
ranker = lgb.train(
    {"objective": "regression"},
    lgb.Dataset(features, target),
    num_boost_round=job.options["rounds"],
)

job.save(
    strata.build(
        Path("recipe.toml").read_text(),
        universe=job.symbols,
        through=job.through,
        data={"ranker": ranker},
    )
)
```

If the model is a [script](language.md), the training can be in the module that it imports, which uses
`strata.job()` in the same way. The command then only compiles the script:

```python
# train.py
from pathlib import Path

import strata

strata.job().save(strata.build(Path("day-1.strata")))
```

```python
# training.py, imported by day-1.strata: from training import ranker, symbols, through
import strata

job = strata.job()
symbols, through = job.symbols, job.through
ranker = fit(job.read("bars"))  # your code
```

### Settings

| Key in `[refit]` | Default | Description |
|---|---|---|
| `run` | required | The command, as text or a list. It is not run in a shell. The working directory is the workspace |
| `when` | required | `"daily at TIME"`, `"weekly at TIME"`, `"monthly at TIME"` or `"every N sessions at TIME"`. Weekly and monthly mean the last session of the period. `TIME` is relative to the session, such as `close+2h`, or a time at the exchange, such as `18:00` |
| `history` | everything collected | How far back the data goes, such as `"1500D"` |
| `timeout` | `"12h"` | Stops a training that takes longer |
| `keep` | `5` | Number of versions to keep |
| `at` | `"open-45m"` | When to look for a [new file](#a-new-file) each day |
| Other keys | | Passed on as `job.options` |

### The job

`strata.job()` returns the current training. It is part of the `strata` package, and `read` also needs pandas and
pyarrow.

| Name | Description |
|---|---|
| `job.read(pipe, columns=None)` | Data of a pipe as a DataFrame, sorted by time and symbol |
| `job.files(pipe)` | Its Parquet files, oldest first, for data that does not fit in memory |
| `job.pipes` | Names of the pipes |
| `job.symbols` | Symbols of the current model |
| `job.through` | Last completed session, for `strata.build` |
| `job.options` | Other keys of `[refit]` |
| `job.current()` | The model in charge |
| `job.save(model)` | Hands over the new model |

The data contains only what was known when the training was due. It has all fields of the feed, under the names that
the pipe uses. `time` is in UTC. For daily bars it is the open of the session.

Commands in other languages read the file that the environment variable `STRATA_JOB` points to. It is a JSON file
with the same information. Paths in it are relative to its directory. The new model is written to `output`.

### Results

| The command | Result |
|---|---|
| Saves a model | The model is checked and activated |
| Ends without saving one | The current model stays active. Use this if a new model is not good enough |
| Fails, or takes longer than `timeout` | The current model stays active, and the error is recorded |

A model is rejected if it is damaged, does not match the feeds, has symbols that the deployment does not trade, or
claims to be trained on later data than it was given.

`strata log NAME` shows the result of each training. The output of the latest one is in
`training/NAME@MODE.log` in the data directory.

### Trying it out

```sh
strata collect day-1 --since 2020-01-01     # get the history that the feeds have
strata train day-1 --inputs job             # write what a training would get to ./job
strata train day-1 --out new.sco            # train now and only save the result
strata refit day-1                          # train now and activate the result
```

With the directory from `--inputs`, the script can be developed in a notebook: `strata.job("job")`.

### A new file

A deployment starts with the file that `model` refers to. If the file is replaced later, for example with
`strata install`, the new file is activated at the next daily check or refit, and replaces the version trained here.
Do this after changing the recipe or the symbols.

### Backtests

A backtest runs the command at every date on which it would have been due, with the data known at that time. The first
model is the file if it had been trained by then. Otherwise, the command trains the first model too. Backtests need
[collected history](collected-data.md#collecting-history).

### Resources

The command runs in its own process with low priority, and stops when the daemon stops. A training that was interrupted
starts again with the daemon. During the training, its inputs need additional disk space, up to the size of the
collected data of its pipes. The keys of the live account are not passed on to the command.

## Training within the model

This section and the next are about Python models.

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

`fit` can access prices and tables up to `ctx.now` and the active model as `ctx.fitted`, but not the portfolio. It can return any object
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

To keep the current version without recording an error, raise `strata_harness.NoNewModel`.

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
