# Getting started

This tutorial runs the example workspace on synthetic prices. It does not require an account or API
keys.

## Prerequisites

[Install strata-harness](installation.md#user-installation).

## Create a workspace

```sh
strata new my-desk
cd my-desk
```

This creates the following files:

```
my-desk/
├── models/
│   └── example.py          model code
├── deployments/
│   ├── example.toml        decides daily after the close
│   └── minute.toml         decides every minute, around the clock
├── .strata/                data written by the harness, created on first use
└── .gitignore              keeps data and secrets out of Git
```

Keep workspaces private and outside this repository.

## Run a backtest

```sh
strata backtest example --start 2020-01-01
```

The report shows return, Sharpe ratio and drawdown by year, with the Sharpe ratio repeated at twice
the trading costs.

## Start paper trading

```sh
strata up -d
strata status
strata log minute
```

The `minute` deployment makes its first decision within a minute. Its times are shown in UTC because
its calendar is `24/7`.

To halt and resume a deployment:

```sh
strata halt minute
strata resume minute
```

## Open the dashboard

The daemon serves the dashboard at <http://127.0.0.1:8788>. The overview compares all deployments.
Select one to see its equity, drawdown, positions and activity. If the deployment has been
backtested, the *Performance* section can switch between backtest and paper results.

To change the port or disable the dashboard, edit [`config.toml`](configuration.md#ui).

## Clean up

```sh
strata down
```

To reset the workspace, stop the daemon and delete `.strata/`. This removes all records.

## Next steps

- [Write a model](writing-models.md)
- [Compile a model trained in another project](compiling-models.md)
- [Connect a paper account](operations.md#paper-trading)
