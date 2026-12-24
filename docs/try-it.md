# Try the command line and the web page

Everything here uses made-up prices. No account, key or money is involved.

## Set up

```sh
uv tool install "git+https://github.com/sjblanc0/strata-harness#subdirectory=harness"
harness new my-desk
cd my-desk
```

Without [uv](https://docs.astral.sh/uv/), use Python 3.11 or newer in place of the first line:

```sh
python3 -m venv ~/harness-env && source ~/harness-env/bin/activate
pip install "git+https://github.com/sjblanc0/strata-harness#subdirectory=harness"
```

The new workspace has two deployments: `example` decides once a day after the close, and `minute`
trades every minute around the clock, so you can watch it work. Its calendar has no home city, so the
command line shows its times in UTC.

## The command line

```sh
harness backtest example --start 2020-01-01
harness up -d                 # start the daemon in the background
harness status                # is it running, how is each one doing, what is next
harness log minute            # after a minute or so: its decisions
harness halt minute           # stop it trading; the next decision says "halted"
harness resume minute
harness down                  # stop the daemon
```

Every command explains itself with `--help`. Run `harness up` without `-d` to watch the log.

## The web page

While the daemon runs:

```sh
harness ui                    # then open http://127.0.0.1:8788
```

- **Overview:** rank, filter by paper or live, change Top N, hover a line, click a name.
- **A deployment** (`/d/minute`): equity, drawdown, breakdowns, positions and activity. Under
  *Activity*, new events and fills appear by themselves within a few seconds.
- **Backtest next to paper:** open `/d/example` after the backtest above, and switch between them
  under *Performance*.

Ctrl-C stops the page. The daemon keeps running until `harness down`.

To start over, stop the daemon and delete `.harness/`. That erases every record in the workspace.
