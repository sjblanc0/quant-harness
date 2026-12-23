# Trade a model that lives somewhere else

A **signal** is a file of target weights by date. A research project writes it; the harness trades
it. No model code, features or parameters cross over, so the harness and everyone who can see its
records know only what to hold.

```
research project                          harness
prices → features → training → weights ──> signals/alpha-1.parquet ──> orders
```

## Trade one

Put the file in your workspace and add `deployments/alpha-1.toml`:

```toml
model = "quant_harness:Signal"
symbols = "signals/alpha-1.parquet"     # the symbols it may hold come from the file

[params]
path = "signals/alpha-1.parquet"

[limits]
max_gross = 1.0
max_drawdown = 0.2
```

```sh
harness backtest alpha-1 --start 2020-01-01 --end 2024-12-31    # inside the file's dates
harness up -d
```

Half an hour before each open, it checks the file:

- **A new decision:** trade to it at the open.
- **Computed, but nothing new:** leave the positions alone.
- **Not computed for the last close yet:** wait up to `grace`, then record *failed* or *missed* and
  trade nothing. An old file is never traded. Set `grace = "20m"` to wait longer; anything under
  30 minutes still makes the open.

Symbols are read when the daemon starts, so restart it when the file's universe gains one. Spell
symbols the way your broker does (`BRK.B`, not `BRK-B`).

## Refresh it every day

After each close, the research machine recomputes and appends the new session:

```sh
# crontab, on the research machine
30 18 * * 1-5  cd ~/research && ./export alpha-1 && rsync signals/alpha-1.parquet desk:my-desk/signals/
```

Retraining happens there, on that project's schedule. The harness notices nothing but new weights.

## Write one

One parquet file, one row per session and symbol:

| Column | |
|---|---|
| `session` | the trading day whose close the decision was made on, `YYYY-MM-DD` |
| `symbol` | empty on a row that means "hold only cash" |
| `weight` | fraction of equity; negative is short |
| `published_at` | when the row was first written, UTC |

The schema metadata has one key, `signal`, holding JSON:

```json
{"schema_version": 1, "name": "alpha-1", "through": "2024-12-31", "universe": ["AAA", "BBB"]}
```

`through` is the last session computed, *whether or not it changed anything*. It is how the harness
tells "nothing to do" from "the job did not run". A session without rows means "no change".

Replace the file in one step (write beside it, then rename), and never rewrite past decisions:
`published_at` is what separates a real record from a backtest.
