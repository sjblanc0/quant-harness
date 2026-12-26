# Command-line reference

```
strata COMMAND [OPTIONS]
```

Most commands accept `-w`, `--workspace DIR` to select a location. See
[File locations](configuration.md#file-locations) for the default. Run `strata COMMAND --help` for
details.

## Setup

### `strata new DIR`

Create a workspace with example models and deployments.

### `strata init`

Create the user configuration, or the system configuration if run as root. Existing files are not
changed.

## Models

### `strata check SCRIPT`

Check the syntax and types of a [script](language.md) without compiling it. Python modules that it imports are
not run.

### `strata compile FILE`

Compile a [script](language.md) into a `.sco` file. A script can contain its symbols and training date, and
import its trained models. Then no options are needed.
[Python modules](language.md#python-modules) that it imports are run.

Without the harness, use `python -m strata compile FILE`.

| Option | Description |
|---|---|
| `--universe FILE` | Text file of symbols, separated by whitespace. Replaces `universe` in the script |
| `--through DATE` | Last day of training data, as `YYYY-MM-DD`. Replaces `through` in the script |
| `--data NAME=FILE` | [Trained data](strata-format.md#trained-data) for a layer. Replaces an import of the same name. Repeatable |
| `--width [LAYER=]BITS` | [Numeric width](language.md#numeric-width), 32 or 64. Repeatable |
| `-o`, `--out FILE` | Output file. Default: the model name with the extension `.sco` |

### `strata stubs`

Print the built-in names of scripts as Python declarations, for [editors](editors.md).

### `strata layers`

List the available [functions](functions.md) by the type of layer they create.

### `strata show MODEL`

Validate and describe a model. `MODEL` is an installed model, a file, or a directory of versions.

| Option | Description |
|---|---|
| `--json` | Print the full description as JSON |

### `strata install FILE`

Install a compiled model for the current user, or for the system if run as root. An installed model
of the same name is replaced.

| Option | Description |
|---|---|
| `--as NAME` | Install under a different name |

### `strata train NAME`

[Train](refitting.md#strata-models) a Strata model now and save it to a file, without activating it.

| Option | Description |
|---|---|
| `-o`, `--out FILE` | Output file. Default: `NAME.sco` |
| `--inputs DIR` | Do not train. Write the data and settings that a training gets to a new directory |

### `strata data`

List the [collected data](collected-data.md), its period and size, and problems with collecting it.

### `strata collect [NAME...]`

Collect data from the feeds of the given deployments, or of all of them, now.

| Option | Description |
|---|---|
| `--since DATE` | Also fetch the history from this day on, as `YYYY-MM-DD` |

### `strata uninstall NAME`

Remove an installed model. Fails if a deployment in the same location uses it.

### `strata models`

List installed models.

## Running

### `strata backtest NAME`

[Backtest](backtesting.md) a deployment and save the result.

| Option | Default | Description |
|---|---|---|
| `--start DATE` | `2015-01-01` | First day |
| `--end DATE` | yesterday | Last day |
| `--by PERIOD` | `year` | Breakdown by `year`, `quarter`, `month` or `week` |
| `--model FILE` | the deployment's | Another `.sco` file to use |
| `--collected` | off | Use the [collected data](collected-data.md) instead of the feeds |
| `--execution STYLE` | the deployment's | Another [style of execution](execution.md), with its default settings |
| `--note TEXT` | none | Remark saved with the result |

### `strata backtests [NAME]`

List saved backtests, newest first, of one deployment or of all. `-n` sets how many, 20 by default.

### `strata up [NAME...]`

Start the daemon for the given deployments, or for all of them. It also serves the
[dashboard](operations.md#dashboard), unless disabled in [`config.toml`](configuration.md#ui).

| Option | Description |
|---|---|
| `-d`, `--detach` | Run in the background |
| `--live` | Allow deployments with `mode = "live"` |

### `strata down`

Stop the daemon after it finishes the current operation. Positions are not closed.

### `strata tick [NAME...]`

Run all due events and exit. Use this with cron as an alternative to the daemon. Accepts `--live`.

### `strata notify [TEXT]`

Send a test to all [notifiers](notifications.md) and report errors.

### `strata orders NAME`

Show the latest orders with their fills and the [shortfall](execution.md#results). `-n` sets how many, 20 by default.

### `strata cancel NAME`

Cancel the open orders of a deployment. It continues with its next decision.

### `strata flatten NAME`

Halt a deployment and [close all positions](execution.md#cancel-orders-and-close-positions) in its account at market.
Asks for confirmation unless `--yes` is given.

### `strata halt NAME`

Stop a deployment from trading and cancel its open orders. Positions are not closed.

| Option | Description |
|---|---|
| `--reason TEXT` | Reason shown in the log |

### `strata resume NAME`

Resume a halted deployment. Drawdown is measured from the current equity.

## Monitoring

### `strata status`

Show the daemon state, the address of the dashboard and a summary of each deployment.

### `strata log NAME`

Show recent events of a deployment. `-n COUNT` sets the number of events (default 20).

### `strata replay NAME`

Rerun a recorded decision of a Strata model and compare the result. See
[Replaying decisions](operations.md#replaying-decisions).

| Option | Description |
|---|---|
| `--at TIME` | Use the last decision up to this time. Default: the most recent |
| `--symbol SYMBOL` | Show the value of every layer for one symbol |
| `--csv FILE` | Write all layer values and weights to a file |
| `--all` | Check every recorded decision |

## Versions

### `strata versions NAME`

List the stored model versions of a deployment.

### `strata rollback NAME`

Activate an earlier model version. `--to VERSION` selects it (default: the previous one).

### `strata refit NAME`

Refit now, outside the schedule.
