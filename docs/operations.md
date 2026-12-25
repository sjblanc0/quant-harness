# Operations

## Paper trading

Set the credentials of an Alpaca paper account:

```sh
export ALPACA_PAPER_KEY=...
export ALPACA_PAPER_SECRET=...
```

Select Alpaca in the deployment:

```toml
[data]
use = "alpaca"
freq = "1D"

[broker]
use = "alpaca"
```

Use a separate, empty account for each deployment. The harness does not trade in an account with
positions it did not open.

The daemon reads credentials when it starts. Do not store them in configuration files.

## Live trading

> [!WARNING]
> Live trading places real orders. Test the deployment on a paper account and set `[limits]` first.

1. Set `mode = "live"` in the deployment.
2. Set `ALPACA_LIVE_KEY` and `ALPACA_LIVE_SECRET`.
3. Start the daemon with `strata up -d --live`.

Both the setting and the flag are required. Paper and live records are stored separately.

## Running continuously

The host must be awake at decision times. `strata up -d` does not restart the daemon after a crash or a
reboot. For that, run `strata up` under a service manager. Without `-d`, it stays in the foreground,
logs to standard error, and stops cleanly on `SIGTERM`. Allow at least 60 seconds for it to stop.

As an alternative to the daemon, run `strata tick` from cron at intervals shorter than `grace`.

After changing a model or its settings, restart the daemon:

```sh
strata down
strata up -d
```

## Stopping

| Command | Effect |
|---|---|
| `strata halt NAME` | Stops trading in one deployment and cancels its open orders |
| `strata down` | Stops the daemon. Submitted orders remain with the broker |

Neither command closes positions. To close them, use
[`strata flatten`](execution.md#cancel-orders-and-close-positions).

## Execution guarantees

- Each decision runs at most once. A decision interrupted by a crash is marked `interrupted` and is
  not repeated. If some of its orders were still to be sent, they are, within `grace`.
- Decisions missed during downtime are skipped. Of the missed refits, only the latest runs.
- A decision waits for its latest bar. If the bar does not arrive within `grace`, the decision fails.
- Errors are isolated. A failure in one deployment does not affect the others.

## Monitoring

To be notified of failures, set up [notifications](notifications.md).

`strata status` summarizes all deployments, and `strata log NAME` lists recent events. The daemon log
is `daemon.log` in the [data directory](configuration.md#data-directory). Without
`-d`, the daemon logs to standard error instead.

### Dashboard

The daemon serves the dashboard at <http://127.0.0.1:8788> while it runs. It is read-only. It is not
available with `strata tick`. The port is set in [`config.toml`](configuration.md#ui).

The dashboard accepts local connections only. To access it on a server, forward the port:

```sh
ssh -L 8788:127.0.0.1:8788 server
```

> [!NOTE]
> The dashboard has no login. Any user of the same computer can open it and see positions and results.
> On a shared computer, disable it with `enabled = false`.

### Event results

| Result | Description |
|---|---|
| `done` | Completed |
| `held` | Completed without trading, as decided by the model |
| `missed` | The daemon was not running in time, or no fitted model was available |
| `failed` | The model raised an error, or its data did not arrive |
| `rejected` | The weights exceeded a limit |
| `interrupted` | The process stopped during the decision. `strata orders` shows what was sent |
| `halted` | The deployment is halted. Run `strata resume NAME` to continue |
| `skipped` | Superseded by a later refit |

## Replaying decisions

The harness records the inputs and the model version of each paper and live decision of a Strata
model. `strata replay` reruns a decision and compares the result:

```sh
strata replay day-1
strata replay day-1 --at "2024-06-28 15:30"
strata replay day-1 --symbol AAA
strata replay day-1 --csv decision.csv
strata replay day-1 --all
```

Times are in the exchange's time zone. Replaying does not require the feeds or the model file, and
does not place orders.

The last 200 decisions are kept by default. To change this, set
[`record`](configuration.md#top-level-settings). Storage depends on the number of symbols and the length
of the lookback.

## Limitations

- All orders are market orders. Stop and limit orders are not supported, so a stop can only act at a
  scheduled decision.
- Backtests fill at the next open with a fixed cost and do not model market impact.
- The Alpaca integration is tested against a mock server only.
