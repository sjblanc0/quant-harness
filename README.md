# strata-harness

[![CI](https://github.com/sjblanc0/strata-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/sjblanc0/strata-harness/actions/workflows/ci.yml)

strata-harness runs trading models on a schedule. The same model code is used for backtesting, paper
trading and live trading.

![Web dashboard showing synthetic data](docs/overview.png)

## Features

- Exchange-calendar scheduling, including holidays, half days and daylight saving time
- Backtests that replay the live schedule, reported at 1x and 2x costs
- Paper and live trading through Alpaca, or a built-in simulated broker
- Market, limit, auction and sliced orders, with fills compared to the price at the decision
- Desktop notifications, and an interface for other channels
- Backtests of any `.sco` file, saved and compared in the dashboard
- Collection of all input data, within a configurable storage limit
- Scheduled retraining on that data by a command of your own, with versions and rollback
- Exposure, position and drawdown limits, enforced before orders are sent
- [Strata](docs/language.md), a typed language for models that compiles to a single file, with trained models included
- Pluggable data sources, feeds, brokers and trainers
- A command-line interface and a local web dashboard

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

## Example

A model is a Python class that returns target weights:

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

Models with many inputs and layers, or with trained models, can be written in the [Strata language](docs/language.md).
They are checked and compiled before they run:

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


def trend(returns: Symbols[float], fast: int = 20, slow: int = 120) -> Symbols[float]:
    return rolling_mean(returns, fast) - rolling_mean(returns, slow)


r1 = change(bars.close, 1)
score = first(trend(r1) / rolling_std(r1, 60), 0)
output(weights=long_short(score, 0.2, among=not index))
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
