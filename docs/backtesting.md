# Backtesting

A backtest runs a model over historical data with the same code as paper and live trading: the same schedule,
feeds, missing-data rules, limits and refits. Results are saved and can be compared in the dashboard.

## Backtest a deployment

```sh
strata backtest day-1 --start 2020-01-01
strata backtest day-1 --start 2020-01-01 --note "wider stops"
strata backtests
```

The report shows each year, and repeats the Sharpe ratio at twice the costs. A model whose results depend on
low costs does not survive that comparison.

| Option | Description |
|---|---|
| `--model FILE` | Use another `.strata` file with the feeds and settings of the deployment, such as a newly trained one |
| `--collected` | Use the [collected data](collected-data.md) instead of the feeds. This is faster and works offline |
| `--note TEXT` | A remark to tell results apart |

See the [command-line reference](cli.md#strata-backtest-name) for all options.

## The dashboard

The *Backtests* page of the [dashboard](operations.md#dashboard) compares all saved backtests: growth, a ranking by
any metric, and a table. Select one to see its growth and drawdown, a breakdown by year, quarter, month or week, its
last weights and trades, and the settings it ran with.

The page of a deployment shows its latest backtest next to its paper or live results.

## How it works

- Orders are filled at the open of the next bar of `[data]`, or as set by the
  [style of execution](execution.md#backtests), at the cost set in [`[costs]`](configuration.md#costs). Market impact
  is not modeled.
- A decision sees only data that was known at that time.
- Models are used as they would have been. With [versioned directories](deploying-models.md#versioned-directories) or
  a [training command](refitting.md#backtests), each day uses the newest version trained before it. A single file is
  used from the day after it was trained.
- Where live trading would wait for late data, a backtest skips the decision.
- An error in the model stops the backtest.

### Metrics

| Metric | Definition |
|---|---|
| Sharpe | Mean of daily returns divided by their standard deviation, per year. The risk-free rate is not subtracted |
| CAGR | Average growth per year |
| Max drawdown | Largest fall from a peak, at daily closes |
| Hit rate | Share of days with a gain, among days with a change |
| Turnover | Value of all trades per year, both ways, relative to average equity |

### Warm-up

Models with [memory](strata-format.md#memory) start without any. A model that measures the volatility of its own
returns over 63 days, for example, does not know it for the first 63 days. To let the model run over the time before
the start first, set `warm_up` in the deployment:

```toml
model = "day-1"
warm_up = "250D"
```

The decisions of this period are made with a simulated portfolio. They are not traded and do not count towards
results. Only what the model remembers is kept.

`warm_up` applies to backtests and to the first start in paper and live trading. The feeds have to provide the
additional history. If they do not, the deployment does not start.

## Backtest from Python

`simulate` runs a compiled model on DataFrames, without a deployment or workspace. Results are identical to those of
a deployment with the same data.

```python
import strata
from strata_harness import Costs, save_backtest, simulate

result = simulate(
    strata.load("day-1.strata"),
    {"bars": bars},  # by pipe: time, symbol and the fields
    "2020-01-01",
    "2024-06-28",
    costs=Costs(bps=7),
)
print(result.metrics["sharpe"], result.turnover)
print(result.weights.tail())

save_backtest(result, "day-1", note="7 bps")  # show it in the dashboard
```

| Parameter | Description |
|---|---|
| `model` | A model, the path of one, or a list of them |
| `data` | For each pipe, a DataFrame with the columns described in [Custom feeds](custom-feeds.md#fetchsymbols-start-end), or a feed |
| `prices` | Bars with `open` and `close` to fill orders at. Default: the data of a pipe with these fields |
| `calendar`, `cash`, `costs`, `limits`, `execution`, `warm_up` | As in a deployment. There are no limits by default |
| `stress` | Multiples of the costs to repeat the backtest with. Default: `(2.0,)` |

| Result | Description |
|---|---|
| `metrics`, `turnover` | See [Metrics](#metrics) |
| `returns`, `stressed` | Daily returns after costs, and the same by multiple of the costs |
| `equity` | Equity after each bar |
| `weights`, `trades`, `events` | Target weights, trades, and the outcome of each decision |

> [!WARNING]
> A single model is used for the whole period, including the time it was trained on. Set the start after the last day of
> its training data.

### Walk-forward tests

Pass one model for each training period. Each one is used from the session after the last day of its training data:

```python
folds = [strata.build(recipe, universe=symbols, through=day, data=train(day)) for day in days]
result = simulate(folds, {"bars": bars}, "2018-01-02", "2024-06-28")
```

## Saved results

Backtests are saved in the [data directory](configuration.md#data-directory). The latest 200 are kept by default. See
`backtests` in [`[storage]`](configuration.md#storage).

```
backtests/
└── day-1-20240628T201500123/
    ├── run.json            settings and metrics
    ├── returns.parquet     daily returns, also at higher costs
    ├── equity.parquet
    ├── weights.parquet
    ├── trades.parquet
    └── events.parquet
```

To delete a backtest, delete its directory.

## Speed

Most of the time is spent on loading data and on the model itself. Ten years of daily decisions for 1,000 symbols take
about 30 seconds on a laptop, including the repetition at twice the costs. Models that do not use the portfolio as an
input run only once for all cost levels.
