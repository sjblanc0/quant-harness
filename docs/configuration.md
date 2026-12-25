# Configuration

## File locations

| | User | System (root) | Workspace |
|---|---|---|---|
| Settings | `~/.strata/config.toml` | `/etc/strata/config.toml` | `config.toml` |
| Deployments | `~/.strata/deployments/` | `/etc/strata/deployments/` | `deployments/` |
| Installed models | `~/.strata/models/` | `/etc/strata/models/` | `models/` |
| [Data](#data-directory) | `~/.strata/` | `/var/lib/strata/` | `.strata/` |
| Created by | `strata init` | `sudo strata init` | `strata new DIR` |

Commands select a location in this order:

1. The directory given with `-w`
2. The system location, if run as root
3. The current directory, if it contains `deployments/`
4. The user location

The home directory itself cannot be a workspace, because its `.strata/` is the user location.

### Data directory

Everything the harness writes is in the data directory. Settings, deployments and models are never
written by the daemon.

| Name | Contents |
|---|---|
| `strata.db` | Decisions, orders, equity, model versions and the saved values of models |
| `collected/` | [Data collected from feeds](collected-data.md) |
| `training/` | Log of the latest [training](refitting.md#strata-models), and its inputs while it runs |
| `backtests/` | [Saved backtests](backtesting.md#saved-results) |
| `daemon.log` | Log of a daemon started with `strata up -d` |
| `daemon.lock` | Prevents two daemons from running for the same location |

The data directory shows what is traded and held. It is readable only by its owner. In the user
location, this applies to all of `~/.strata`.

To store the user location elsewhere, set `STRATA_HOME` to an absolute path. To move only collected data
and backtests, such as to a larger disk, set `path` in [`[storage]`](#storage).

## `config.toml`

`config.toml` configures the dashboard and data storage, and sets defaults for all deployments in its location. The
file and all of its settings are optional. `strata new` and `strata init` create one with every
setting commented out.

```toml
[ui]
enabled = true
port = 8788
theme = "auto"
timezone = "local"
refresh = 5

[storage]
limit = "10GB"

[defaults]
calendar = "XNYS"
grace = "10m"
record = 200

[defaults.data]
use = "alpaca"
freq = "1m"

[defaults.limits]
max_gross = 1.0
max_drawdown = 0.25
```

The daemon reads the file when it starts. To apply changes, restart it:

```sh
strata down
strata up -d
```

Unknown settings are reported as errors.

### `[ui]`

The daemon serves the [dashboard](operations.md#dashboard).

| Key | Default | Description |
|---|---|---|
| `enabled` | `true` | Whether the daemon serves the dashboard |
| `port` | `8788` | Port on `127.0.0.1`. `0` selects a free port, shown by `strata status` |
| `title` | workspace name, `personal` or `system` | Title of the overview, to tell several dashboards apart |
| `theme` | `"auto"` | `"light"`, `"dark"`, or `"auto"` to follow the system |
| `timezone` | `"local"` | Time zone of times and chart dates, such as `"America/New_York"`. `"local"` uses that of the browser |
| `refresh` | `5` | Seconds between updates, from 1 to 3600 |
| `rank_by` | `"sharpe"` | Initial ranking: `"sharpe"`, `"total_return"`, `"cagr"`, `"max_drawdown"`, `"volatility"` or `"hit_rate"` |
| `top` | `20` | Initial number of deployments in the overview chart: 5, 10, 20, 50 or 100 |

`rank_by` and `top` can be changed on the page. The address of the dashboard is not configurable: it
has no login, so it accepts local connections only. For remote access, see
[Dashboard](operations.md#dashboard).

Each running daemon needs its own port. If the port is in use, the daemon runs without the dashboard
and `strata status` shows the reason.

### `[defaults]`

Values for deployments that do not set their own.

| Key | Description |
|---|---|
| `calendar`, `cash`, `grace`, `record` | See [Top-level settings](#top-level-settings) |
| `[defaults.data]` | See [`[data]`](#data). A relative `path` starts at the directory of `config.toml` |
| `[defaults.broker]` | See [`[broker]`](#broker) |
| `[defaults.costs]` | See [`[costs]`](#costs) |
| `[defaults.limits]` | See [`[limits]`](#limits). A deployment can override them |
| `[defaults.execution]` | See [`[execution]`](#execution) |

Other deployment settings cannot be set here. In particular, `mode` must be set in each deployment, so
that live trading is always enabled individually.

### `[notify.NAME]`

A channel for [notifications](notifications.md), such as `[notify.desktop]`. `use` selects the notifier, and `on` the
kinds of events. If the same name is used in several files, only the most specific one applies.

### `[storage]`

Controls [collected data](collected-data.md) and saved [backtests](backtesting.md#saved-results).

| Key | Default | Description |
|---|---|---|
| `collect` | `true` | Whether the daemon collects the data of the feeds |
| `limit` | `"10GB"` | Maximum space for collected data, in `KB`, `MB`, `GB` or `TB` |
| `every` | `"session"` | `"session"` to collect after each close, or an interval of at least `"5m"` |
| `path` | [data directory](#data-directory) | Directory for `collected/`, `backtests/` and `training/`. A relative path starts at the directory of `config.toml` |
| `backtests` | `200` | Number of backtests to keep |

### Precedence

Settings are read in this order. Later files override earlier ones, key by key:

1. `/etc/strata/config.toml`
2. `~/.strata/config.toml`
3. `config.toml` in the workspace
4. The deployment file, for `[defaults]`

If a file selects a different `use` for a table, options of that table from earlier files are
discarded. System deployments read only `/etc/strata/config.toml`.

## Deployment files

Each `deployments/*.toml` file defines one deployment. The file name without its extension is the
deployment name.

```toml
model = "models.mine:MyModel"
symbols = ["SPY", "TLT"]
mode = "paper"
calendar = "XNYS"
grace = "10m"

[params]
lookback = 60

[data]
use = "alpaca"
freq = "1D"

[broker]
use = "alpaca"

[limits]
max_gross = 1.0
max_weight = 0.3
max_drawdown = 0.15

[refit]
keep = 5

[tables.sentiment]
path = "data/sentiment.parquet"
```

### Top-level settings

| Key | Default | Description |
|---|---|---|
| `model` | required | See [Model](#model) |
| `symbols` | required for Python models | List of symbols, or the path of a text file. Strata models provide their own |
| `mode` | `"paper"` | `"paper"` or `"live"` |
| `calendar` | `"XNYS"` | Name of an [exchange_calendars](https://github.com/gerrymanoim/exchange_calendars) calendar, or `"24/7"` |
| `cash` | `100000` | Starting cash of the simulated broker |
| `grace` | `"10m"` | Maximum delay of a decision. Later decisions are skipped |
| `warm_up` | none | How long to run a Strata model over the past before its first start, such as `"250D"`. See [Warm-up](backtesting.md#warm-up) |
| `record` | `200` | Number of decisions of a Strata model kept for `strata replay` |

### Model

| Value | Meaning |
|---|---|
| `"package.module:Class"` | A Python class, from the workspace or an installed package |
| `"day-1"` | An [installed model](#installed-models) |
| `"models/day-1"` | A directory of [model versions](deploying-models.md#versioned-directories) |
| `"path/to/file.strata"` | A single file |

### `[params]`

Constructor arguments for a Python model. Not supported for Strata models.

### `[data]`

Prices used to trade and value the portfolio.

| `use` | Options | Description |
|---|---|---|
| `"synthetic"` (default) | `freq`, `seed` | Generated prices |
| `"parquet"` | `path`, `freq` | Parquet file or directory |
| `"alpaca"` | `freq`, `feed`, `live` | Alpaca market data. `feed` is `"iex"` (default) or `"sip"` |
| `"package.module:Class"` | Passed to the constructor | [Custom data source](extending.md#data-sources) |

`freq` is `"1D"` by default. Alpaca also supports `1m`, `5m`, `10m`, `15m` and `30m`.

### `[feeds.NAME]`

Connects a feed to the pipe `NAME` of a Strata model. See
[Connecting feeds](deploying-models.md#connecting-feeds).

### `[broker]`

| `use` | Options | Description |
|---|---|---|
| `"sim"` (default) | | Simulated broker |
| `"alpaca"` | `fractional` | Alpaca paper or live account, depending on `mode` |
| `"package.module:Class"` | Passed to the constructor | [Custom broker](extending.md#brokers) |

### `[costs]`

Costs of backtests and the simulated broker.

| Key | Default | Description |
|---|---|---|
| `bps` | `5` | Cost per trade, in basis points of traded value |
| `borrow` | `0.01` | Annual cost of short positions |

### `[limits]`

| Key | Default | Description |
|---|---|---|
| `max_gross` | `1.0` | Maximum sum of absolute weights |
| `max_weight` | none | Maximum absolute weight of any symbol |
| `max_drawdown` | none | Halts the deployment when equity falls this far below its peak |
| `min_order` | `1.0` | Minimum order value. Smaller orders are skipped |

A decision that exceeds `max_gross` or `max_weight` is rejected as a whole.

### `[execution]`

Sets how orders are placed. `use` is `"market"` (default), `"limit"`, `"open"`, `"close"` or `"slices"`. See
[Order execution](execution.md) for the settings of each style.

### `[refit]`

| Key | Default | Description |
|---|---|---|
| `keep` | `5` | Number of model versions to keep |
| `at` | `"open-45m"` | Strata models: when to check for a new file each day |
| `run`, `when` | none | Strata models: the command that [trains the model](refitting.md#strata-models), and its schedule. Other keys are described there |
| `use` | none | Python models: a [trainer](refitting.md#using-a-separate-trainer). Other keys are passed to it |

### `[tables.NAME]`

An additional dataset for Python models. Set `path` to a Parquet file, or `use` to a function that
returns a DataFrame. See [Tables](extending.md#tables).

## Installed models

`strata install` checks a `.strata` file and copies it to the `models/` directory of the selected
location. Deployments refer to it by name:

```sh
strata install day-1.strata
```

```toml
model = "day-1"
```

Names are resolved in the workspace, then the user location, then the system location. System
deployments use only system models.

User models are readable only by their owner. System models are readable by all users.

## Environment variables

| Variable | Description |
|---|---|
| `ALPACA_PAPER_KEY`, `ALPACA_PAPER_SECRET` | Credentials of the paper account, also used for market data |
| `ALPACA_LIVE_KEY`, `ALPACA_LIVE_SECRET` | Credentials of the live account |
| `STRATA_HOME` | Overrides `~/.strata`. Must be an absolute path |

Market data uses the live credentials if `[data]` sets `live = true`.
