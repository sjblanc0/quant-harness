# strata-harness

**Write a trading strategy once. Backtest it, paper trade it, and run it live.**

[![CI](https://github.com/sjblanc0/strata-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/sjblanc0/strata-harness/actions/workflows/ci.yml)

strata-harness is a trading harness and a compiled format for strategies. Describe a strategy in a short script, compile
it into a single file, and let the harness run it on schedule: against history, on paper, or with real money.

```python
# trend.strata
model(
    name="trend",
    decide="daily at close+5m",
    universe=["AAPL", "AMZN", "GOOG", "MSFT", "NVDA", "SPY"],
    through="2019-12-31",
)

bars = pipe("close", per="symbol", every="1D", gaps="keep")
index = group("SPY")


def trend(returns, fast=20, slow=120):
    return rolling_mean(returns, fast) - rolling_mean(returns, slow)


r1 = change(bars.close, 1)
score = first(trend(r1) / rolling_std(r1, 60), 0)
output(weights=long_short(score, 0.2, among=not index))
```

```sh
strata compile trend.strata   # writes trend.sco
strata install trend.sco      # makes it available to the harness
```

## Why Strata

- **What you test is what you trade.** Backtests, paper trading and live trading run the same compiled file, on the same
  schedule.
- **One file holds the whole strategy.** A `.sco` file contains the inputs, calculations, schedule, symbols and trained
  models. The harness runs it without the project or the libraries that produced it.
- **Mistakes surface before the market opens.** The compiler checks every value and points to the line and column of each
  problem.
- **Bring your own models.** Use LightGBM, PyTorch, linear models or WebAssembly in a script, or write the whole strategy
  as a Python class.
- **Limits come first.** Exposure, position and drawdown limits are enforced before an order is sent.

## Dashboard

The harness serves a local dashboard with every deployment, its performance and its next decision:

![Web dashboard showing synthetic data](docs/overview.png)

## Features

**Strategies**

- [Strata](docs/language.md), a small language with Python's syntax, and a [library of functions](docs/functions.md) for
  time series, rankings, risk models and portfolio construction
- Memory between decisions, for smoothing, holding rules and strategies that react to their own results
- Scheduled retraining by a command of your own, with versions and rollback

**Backtesting**

- Replays of the live schedule, reported at 1x and 2x costs
- Saved results, compared in the dashboard

**Trading**

- Scheduling by exchange calendar, including holidays, half days and daylight saving time
- Paper and live trading through Alpaca, or a built-in simulated broker
- Market, limit, auction and sliced orders, with fills compared to the price at the decision
- Desktop notifications

**Data and extensions**

- Collection of all input data, within a configurable storage limit
- Interfaces for your own data sources, feeds, brokers, trainers and notification channels

## Installation

Requires Python 3.11 or later. Compiling and running `.sco` models also requires
[Rust](https://rustup.rs) at install time.

```sh
git clone https://github.com/sjblanc0/strata-harness
cd strata-harness
uv tool install ./harness --with ./compile/python
```

To install without Strata support, omit `--with ./compile/python`. See
[Installation](docs/installation.md) for pip and system-wide setups.

## Quick start

Create a workspace and run the example deployments, which use synthetic prices:

```sh
strata new my-desk
cd my-desk
strata backtest example
strata up -d
strata status
```

The daemon serves the dashboard at <http://127.0.0.1:8788>. Stop it with `strata down`.

## Usage

`strata` runs the harness, and `strata compile` runs the compiler.

| Command | Description |
|---|---|
| `strata new DIR` | Create a workspace |
| `strata backtest NAME` | Backtest a deployment |
| `strata up` | Start the daemon and the dashboard |
| `strata status` | Show the state of each deployment |
| `strata log NAME` | Show recent activity |
| `strata check SCRIPT` | Check a model written in the Strata language |
| `strata compile SCRIPT` | Compile it, with its trained models, into a `.sco` file |
| `strata show MODEL` | Validate and describe a compiled model |
| `strata install FILE` | Install a compiled model |

To compile and install a model:

```sh
strata check day-1.strata
strata compile day-1.strata
strata show day-1.sco
strata install day-1.sco
```

See the [command-line reference](docs/cli.md) for all commands and options.

## Python models

A strategy can also be a Python class that returns target weights:

```python
from strata_harness import Model, monthly


class Balanced(Model):
    when = monthly(at="close+5m")

    def decide(self, ctx):
        return {"SPY": 0.6, "TLT": 0.4}
```

A deployment is a TOML file that assigns the model its symbols, data, broker and limits:

```toml
model = "models.balanced:Balanced"
symbols = ["SPY", "TLT"]

[data]
use = "alpaca"

[broker]
use = "alpaca"

[limits]
max_drawdown = 0.15
```

More examples are in [`examples/`](examples).

## Configuration

`config.toml` configures the dashboard and sets defaults for all deployments:

```toml
[ui]
enabled = true
port = 8788

[defaults.data]
use = "alpaca"

[defaults.limits]
max_drawdown = 0.25
```

It is read from the workspace, `~/.strata/` and `/etc/strata/`, in that order of priority. See
the [configuration reference](docs/configuration.md#configtoml).

## Documentation

- [Getting started](docs/getting-started.md)
- [Writing models](docs/writing-models.md)
- [Compiling models](docs/compiling-models.md)
- [Configuration reference](docs/configuration.md)
- [Command-line reference](docs/cli.md)

The full index is in [`docs/`](docs/README.md).

## Repository layout

| Path | Contents |
|---|---|
| [`harness/`](harness) | Python package: scheduler, engine, brokers, CLI and dashboard |
| [`compile/`](compile) | Strata compiler and runtime, in Rust, with Python bindings |
| [`docs/`](docs) | Documentation |
| [`examples/`](examples) | Example models and deployments |

## Project status

strata-harness is under active development. The API, configuration and file format may change between
versions. The Alpaca integration is tested against a mock server; validate it on a paper account
before live use. See [Limitations](docs/operations.md#limitations).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and the pull request process.

## Disclaimer

This software is provided for research and educational purposes and is not investment advice. Trading
involves risk of loss.

## License

strata-harness is licensed under the [GNU General Public License v3.0 or later](LICENSE).
