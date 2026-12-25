# Deploying Strata models

This guide runs a [compiled model](compiling-models.md) in the harness.

## Prerequisites

Strata support must be installed. See [Installation](installation.md).

## Install the model

```sh
strata install day-1.strata
```

Run with `sudo` to install it for all users. `strata show day-1` describes the model and lists the
inputs it requires.

## Create a deployment

Create `deployments/day-1.toml`:

```toml
model = "day-1"

[data]
use = "alpaca"
freq = "1m"

[feeds.quotes]
use = "alpaca-quotes"
```

The symbols and the schedule come from the model. `[data]` provides the prices used to trade and value
the portfolio.

Then run it like any other deployment:

```sh
strata backtest day-1
strata up -d
```

## Connecting feeds

Each pipe of the model needs a source of data:

- A pipe with a `[feeds.NAME]` table uses that feed.
- A pipe without one uses `[data]`, if it provides the required fields.

| Built-in feed | Provides |
|---|---|
| `alpaca` | `open`, `high`, `low`, `close`, `volume` |
| `alpaca-quotes` | `bid` and `ask` at the end of each bar |
| `parquet` | Any columns of the file or directory at `path` |
| `synthetic` | Generated bars, `bid` and `ask` |

Built-in feeds take their bar length from the pipe. If a feed names a field differently, map it with
`fields`:

```toml
[feeds.fundamentals]
use = "my_feeds:Filings"
fields = { book_value = "bvps" }
```

The deployment does not start if a feed is missing or incompatible. The error names the pipe and the
layers that depend on it.

`alpaca-quotes` sends one request per symbol and bar, which is slow for backtests. Store historical
quotes in Parquet instead. The default Alpaca feed, `iex`, covers a single exchange, and its spreads
are often wider than the consolidated market's. Set `feed = "sip"` if the model was trained on
consolidated quotes.

To provide other data, see [Custom feeds](custom-feeds.md).

## Missing data

The `if_missing` setting of each pipe determines what happens when data is late or missing. A regular
pipe is missing data if the bar that just ended has not arrived. An irregular pipe is missing data if
no value is newer than `max_age`.

| `if_missing` | Some symbols missing | All symbols missing |
|---|---|---|
| `wait` (default) | Excludes the symbols | Waits up to `grace`, then skips the decision |
| `skip_symbol` | Excludes the symbols | Skips the decision |
| `skip_decision` | Skips the decision | Skips the decision |
| `blank` | Passes missing values to the layers | Passes missing values to the layers |

Skipping a decision leaves positions unchanged. Excluding a symbol gives it no weight, which closes
any position in it. Backtests do not wait: where live trading would wait, they skip the decision.

## Updating a model

To let the harness train new versions, see [Refitting](refitting.md#strata-models). To provide them yourself, follow this
section.

Install the new version under the same name:

```sh
strata install day-1.strata
```

A running deployment checks for new versions once a day, 45 minutes before the open by default. To
check immediately, run `strata refit day-1`.

- Earlier versions are kept. See [Versions and rollback](refitting.md#versions-and-rollback).
- A version that is damaged or does not match the feeds is rejected, and the current version stays
  active.
- A new schedule takes effect together with the version that contains it.
- A version with new symbols is rejected until the daemon is restarted.

## Versioned directories

To backtest across several versions, store them in one directory. Name each file after the last day of
its training data:

```
models/day-1/
├── 2024-05-31.strata
└── 2024-06-28.strata
```

Set `model` to the directory:

```toml
model = "models/day-1"
```

Live and paper trading use the newest version. A backtest uses, for each day, the newest version
trained only on earlier data.
