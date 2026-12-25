# Collected data

The daemon saves what the feeds of Strata models deliver. The collected data can be used to retrain models
and for [backtests](backtesting.md) that do not depend on
the feeds.

Collection is enabled by default. It runs separately from trading and never delays a decision.

## What is collected

Every feed connected to a pipe of a deployed Strata model is collected, with all fields that the feed
offers, not only those the current model uses. A retrained model can therefore use additional fields.

Deployments that use the same feed with the same settings share one dataset, which contains the symbols of
all of them.

Not collected: prices that only value the portfolio (`[data]`, unless a pipe uses them), and the data of
Python models.

## Schedule

| Feed | Collected |
|---|---|
| Daily and intraday bars | 30 minutes after each close: every bar since the last time |
| Irregular | 30 minutes after each close: every value since then, with its `known_at` |

If the daemon was not running, the missing sessions are collected at the next start. Bars that are still
forming are never saved.

Some feeds only provide current values. Set `every` in [`[storage]`](configuration.md#storage) to a shorter
interval to collect them more often.

`strata tick` also collects data that is due.

### Collecting history

A new deployment has no collected data. To fetch the history that the feeds still provide:

```sh
strata collect NAME --since 2020-01-01
```

Without `--since`, `strata collect` collects what is new.

## Corrections and splits

Collected data is never overwritten. If a feed later delivers a different value, the new value is saved
with a later `received_at`. Reading returns the latest value of each row.

Each time, the last five sessions are fetched again and compared:

- Bars that arrived late or were corrected are added.
- If the oldest of these sessions changed for a symbol, the entire history of that symbol is fetched again.
  This happens after a split or dividend, when the feed adjusts all earlier prices.

If a feed no longer provides the entire history, the part it does not return keeps its old values.

## Storage limit

All datasets together use at most `limit`, 10 GB by default. When the limit is exceeded, the oldest month
of the largest dataset is deleted, repeatedly if necessary. As a result, minute bars do not displace daily
data, which is small.

`strata data` shows the datasets, the period they cover and the space they use:

```
Dataset                  Used by   From         To              Size
alpaca-1d-5e0c71aa       day-1     2020-01-02   2024-06-11    3.1 MB
alpaca-1m-0b9d2f64       day-1     2024-01-02   2024-06-11    1.9 GB

1.9 GB of 10GB in /home/me/.strata/collected
```

Collection stops if less than 1 GB is free on the disk, or if the limit is too small for the latest month.
Trading continues. `strata data` shows the reason.

To delete a dataset, delete its directory. A dataset is no longer used after the settings of its feed
change, for example after switching to another data provider.

## Files

```
collected/
└── alpaca-1m-0b9d2f64/
    ├── about.json          the feed and its settings
    ├── 2024-05/*.parquet
    └── 2024-06/*.parquet
```

The Parquet files can be read with any tool. They have these columns:

| Column | Description |
|---|---|
| `time` | Start of the bar, or the time that an irregular row describes |
| `symbol` | Symbol. Empty for feeds with `per = "market"` |
| `known_at` | Time from which a model could use the row |
| `received_at` | Time the row was collected |
| Fields | As named by the feed |

A row can occur more than once. The one with the latest `received_at` is current. For irregular feeds, rows
with a different `known_at` are different rows.

From Python, `read` returns only current rows:

```python
from strata_harness.config import Workspace

for data in Workspace(".").archive().datasets():
    print(data.id, data.fields)
    print(data.read(symbols=["SPY"]).tail())
```

> [!NOTE]
> Adjusted prices are not point-in-time. After a split, the latest value of an earlier bar differs from what
> a model saw at the time. To see the inputs of a past decision, use
> [`strata replay`](operations.md#replaying-decisions).
