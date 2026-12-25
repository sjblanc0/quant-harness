# strata-harness

[![CI](https://github.com/sjblanc0/strata-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/sjblanc0/strata-harness/actions/workflows/ci.yml)

strata-harness runs trading models on a schedule. The same model code is used for backtesting, paper
trading and live trading.

![Web dashboard showing synthetic data](docs/overview.png)

## Features

- Exchange-calendar scheduling, including holidays, half days and daylight saving time
- Backtests that replay the live schedule, reported at 1x and 2x costs
- Paper and live trading through Alpaca, or a built-in simulated broker
- Scheduled refitting with versioned models and rollback
- Exposure, position and drawdown limits, enforced before orders are sent
- A compiled model format, [Strata](docs/strata-format.md), for models trained in other projects
- Pluggable data sources, feeds, brokers and trainers
- A command-line interface and a local web dashboard

## Installation

Requires Python 3.11 or later. Compiling and running `.strata` models also requires
[Rust](https://rustup.rs) at install time.

```sh
git clone https://github.com/sjblanc0/strata-harness
cd strata-harness
uv tool install ./harness --with ./compile/python
```

To install without Strata support, omit `--with ./compile/python`. See
[Installation](docs/installation.md) for pip, systemd and server setups.

## Quick start

Create a workspace and run the example deployments, which use synthetic prices:

```sh
strata new my-desk
cd my-desk
strata backtest example
strata up -d
strata status
strata ui
```

The dashboard is served at <http://127.0.0.1:8788>. Stop the daemon with `strata down`.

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

More examples are in [`examples/`](examples).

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
| [`packaging/`](packaging) | systemd units |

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
