# Try the command line and the web page

Everything here uses made-up prices. No account, key or money is involved.

## Set up

```sh
git clone https://github.com/sjblanc0/strata-harness
uv tool install ./strata-harness/harness
strata new my-desk
cd my-desk
```

Without [uv](https://docs.astral.sh/uv/), use Python 3.11 or newer in place of `uv tool install`:

```sh
python3 -m venv ~/strata-env && source ~/strata-env/bin/activate
pip install ./strata-harness/harness
```

The new workspace has two deployments: `example` decides once a day after the close, and `minute`
trades every minute around the clock, so you can watch it work. Its calendar has no home city, so the
command line shows its times in UTC.

## The command line

```sh
strata backtest example --start 2020-01-01
strata up -d                 # start the daemon in the background
strata status                # is it running, how is each one doing, what is next
strata log minute            # after a minute or so: its decisions
strata halt minute           # stop it trading; the next decision says "halted"
strata resume minute
strata down                  # stop the daemon
```

Every command explains itself with `--help`. Run `strata up` without `-d` to watch the log.

## The web page

While the daemon runs:

```sh
strata ui                    # then open http://127.0.0.1:8788
```

- **Overview:** rank, filter by paper or live, change Top N, hover a line, click a name.
- **A deployment** (`/d/minute`): equity, drawdown, breakdowns, positions and activity. Under
  *Activity*, new events and fills appear by themselves within a few seconds.
- **Backtest next to paper:** open `/d/example` after the backtest above, and switch between them
  under *Performance*.

Ctrl-C stops the page. The daemon keeps running until `strata down`.

To start over, stop the daemon and delete `.strata/`. That erases every record in the workspace.
