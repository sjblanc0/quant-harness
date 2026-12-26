# Documentation

## Guides

| Page | Description |
|---|---|
| [Installation](installation.md) | Install for a user or as a system service |
| [Getting started](getting-started.md) | Run the example workspace |
| [Writing models](writing-models.md) | Implement, backtest and deploy a Python model |
| [Compiling models](compiling-models.md) | Turn a trained model into a `.sco` file |
| [Editor support](editors.md) | Highlighting, completion and formatting of scripts |
| [Deploying Strata models](deploying-models.md) | Run a `.sco` file |
| [Order execution](execution.md) | Limit orders, auctions, slices, and closing positions |
| [Notifications](notifications.md) | Be told when a deployment needs attention |
| [Backtesting](backtesting.md) | Test models on history, and compare the results |
| [Refitting](refitting.md) | Retrain on a schedule, manage versions and roll back |
| [Collected data](collected-data.md) | Data that the daemon saves for training |
| [Operations](operations.md) | Paper and live trading, monitoring and troubleshooting |
| [Custom feeds](custom-feeds.md) | Supply your own data to a Strata model |
| [Extending](extending.md) | Add data sources, brokers, tables and trainers |

## Reference

| Page | Description |
|---|---|
| [Configuration](configuration.md) | File locations, deployment files and `config.toml` |
| [Command line](cli.md) | `strata` commands and options |
| [Strata language](language.md) | Scripts, pipes, values, memory and imports |
| [Functions](functions.md) | All built-in functions of the Strata language |
| [Strata format](strata-format.md) | Trained data, the Python API and the compiled file |

## Concepts

| Term | Meaning |
|---|---|
| Model | Code or a compiled file that produces target weights |
| Deployment | A TOML file that runs one model on given symbols, data, broker and limits |
| Workspace | A directory containing models, deployments and records |
| Feed | A source of data for one input of a Strata model |
| Refit | A scheduled retraining that produces a new model version |
