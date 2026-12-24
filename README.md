# strata-harness

Run any trading model on a schedule. You write one class; the harness backtests it, paper trades
it and trades it live, all with the same code.

```python
from strata_harness import Model, daily, weekly


class MyModel(Model):
    when = daily(at="close+10m")  # when to decide
    refit = weekly(at="close+5m")  # when to retrain (leave out if there is nothing to fit)
    window = "500D"  # how much history it sees

    def fit(self, ctx):
        return train(ctx.history("close"))

    def decide(self, ctx):
        return {"SPY": 0.6, "TLT": 0.4}  # target weights
```

The harness turns the weights into orders, records everything, and shows it on a local web page.

![The overview page, with made-up prices](docs/overview.png)

## Start

```sh
git clone https://github.com/sjblanc0/strata-harness && cd strata-harness
uv tool install ./harness --with ./compile/python   # needs Rust; without --with, no compiler
cd ..
strata new my-desk && cd my-desk

strata backtest example    # history, by year, and again at twice the costs
strata up -d               # start the daemon: paper trading, on made-up prices
strata status              # "minute" trades within a minute; "example" after the close
strata log example         # what it did
strata ui                  # http://127.0.0.1:8788
strata down
```

`my-desk` is a **workspace**: your models, their settings and their records. It is a separate,
private folder. Nothing in it belongs in this repository.

```
my-desk/
  models/example.py          your code
  deployments/*.toml         what to run, on which symbols, with which limits
  .strata/                   records (SQLite), log and lock
```

You can also keep all of this in your own `~/.config/strata`, or install it on a server under
`/etc/strata`. See [where things live](docs/installing.md).

## One command

| | |
|---|---|
| `strata compile`, `layers`, `show` | make a `.strata` model, and look inside one |
| `strata install`, `uninstall`, `models` | installed models, for you or, with `sudo`, for everyone |
| `strata new`, `init` | set up a workspace, or your own folders |
| `strata backtest` | replay history |
| `strata up`, `down`, `tick` | the daemon, or one round from cron |
| `strata status`, `log`, `replay`, `ui` | what happened, and why |
| `strata halt`, `resume` | stop and restart trading |
| `strata refit`, `versions`, `rollback` | newer and older models |

## How-tos

- [Try the command line and the web page](docs/try-it.md)
- [Write, test and deploy a model](docs/your-first-model.md)
- [Compile a model from your research project](docs/compile-a-model.md): LightGBM, PyTorch, linear
- [Install it: for yourself, for a server, or in a folder](docs/installing.md)
- [Run compiled models](docs/strata-models.md)
- [Refit models: trainers, versions, rolling back](docs/refitting.md)
- [Run it for real: paper account, live, servers, trouble](docs/operating.md)
- [Write a feed: your own data for a Strata model](docs/your-own-feed.md)
- [Add a data source, broker or dataset](docs/extending.md)

## This repository

- [`harness/`](harness) is the Python package: schedules, data, brokers, records, command line.
- [`compile/`](compile) is **Strata**, a file format and compiler for layered models, in
  Rust. The harness runs the [files it makes](compile/README.md).
- [`packaging/`](packaging) has the systemd units for a server.

## Schedules

Times follow the exchange calendar, so holidays, half days and daylight saving are handled.

| | |
|---|---|
| `daily(at="close+5m")` | after every session |
| `daily(every=5)` | every fifth session |
| `weekly(at="close", on="last")`, `monthly(on="first")` | first or last session of the period |
| `intraday("5m", start="open+30m", end="close-10m")` | day trading |
| `daily(at="09:45") \| daily(at="close")` | both |

Decisions must fall where a bar ends or outside the session: to act at `close-10m`, use 10-minute
bars or shorter. Orders fill at the next bar's open in backtests and simulated paper trading.

## What a model sees

`ctx.history("close", 20)` is a time by symbol table of finished bars. `ctx.table("name")` is any
other dataset, cut off at what was known. There are also `ctx.fitted`, `ctx.weights`,
`ctx.account`, `ctx.closes_at`, and `ctx.state`, a small dictionary that survives restarts.
Return `None` to hold, or `{}` to go flat.

See [`examples/`](examples) for a monthly rebalance, a model that retrains weekly, and a day trader.

## A deployment

```toml
model = "models.mine:MyModel"   # or an installed model, such as "day-1"
symbols = ["SPY", "TLT"]
mode = "paper"            # or "live"
calendar = "XNYS"         # any exchange_calendars name; "24/7" for crypto
grace = "10m"             # a decision later than this is skipped, not traded
record = 200              # decisions of a compiled model to keep for `strata replay`

[params]                  # constructor arguments of the model
lookback = 60

[data]
use = "alpaca"            # or "synthetic", "parquet", "package.module:YourSource"
freq = "1D"               # or "5m", ...

[broker]
use = "alpaca"            # or "sim" (the default), "package.module:YourBroker"

[limits]
max_gross = 1.0           # total exposure; a decision above it is rejected
max_weight = 0.3          # per symbol
max_drawdown = 0.15       # halt when equity falls this far from its peak

[refit]                   # only for models that learn
keep = 5                  # fitted models to hold on to

[tables.sentiment]        # ctx.table("sentiment")
path = "data/sentiment.parquet"
```

Settings that all deployments share go into [`config.toml`](docs/installing.md#settings).

New data sources need one method, and brokers a handful: see [docs/extending.md](docs/extending.md).

## Going live

1. Put `ALPACA_PAPER_KEY` and `ALPACA_PAPER_SECRET` in the environment and set
   `[broker] use = "alpaca"`. That trades Alpaca's paper account.
2. When you trust it, set `mode = "live"`, provide `ALPACA_LIVE_KEY` and `ALPACA_LIVE_SECRET`, and
   start with `strata up --live`. Real money needs both the setting and the flag. Alpaca's data
   uses the paper keys unless `[data]` says `live = true`.

Give every deployment its own broker account. `strata halt NAME` stops trading and cancels open
orders, but keeps positions; `strata resume NAME` starts again.

What the daemon guarantees:

- **Each decision runs at most once.** One cut short by a crash is marked *interrupted*, never
  repeated.
- **Late is not on time.** After downtime, missed decisions are skipped and only the newest refit
  runs.
- **No stale data.** A decision waits for its bar, and fails if the bar does not come within `grace`.
- **Failures are contained.** An error in one model is recorded and trades nothing; others carry on.

Know the limits before using real money. Orders are market orders towards target weights: there are
no resting stop or limit orders, so a stop is only as fast as the model's schedule. Backtest fills
are at the open plus a flat cost, with no market impact. The Alpaca adapter is tested against a
stand-in for its API, so watch it on a paper account first. This is software, not investment advice.
