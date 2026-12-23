# Working on this repository

This repository is **public**. Real strategies, their names, parameters, results, data and keys
live in private workspaces and never appear here, including in tests, examples, issues and commits.
Examples stay generic and run on synthetic prices.

```sh
uv sync && uv run pytest -q && uv run ruff check && uv run ruff format --check
```

| File | Holds |
|---|---|
| `model.py` | `Model` and `Context`: the whole surface a model author sees |
| `schedule.py` | calendars and schedules |
| `data.py` | sources, and the point-in-time `Market` |
| `broker.py`, `alpaca.py` | the broker interface, the simulator, Alpaca |
| `engine.py` | one deployment's events: exactly once, limits, orders |
| `backtest.py` | the same engine over history |
| `daemon.py`, `cli.py`, `web/` | running it, driving it, watching it |

Keep these true; the tests check each one:

- A model never sees anything later than `ctx.now`, in any mode.
- Paper trading with restarts gives exactly the backtest's equity.
- No event runs twice, whatever crashes.
- Real money needs `mode = "live"` and `--live`.
- The web page only reads, and only answers this computer.

Prefer a new `use = "module:Name"` component over an option in the core.
