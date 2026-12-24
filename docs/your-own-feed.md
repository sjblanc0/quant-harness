# Write a feed

A **feed** delivers the values of one **pipe**, an input that a
[Strata model](../strata-compile/README.md) names. It is a plain Python class with a `fetch` method.
There is no base class to inherit from and nothing to register.

## 1. Write the class

Save it in your workspace, the private folder that holds `deployments/`. This is `my_feeds.py`:

```python
import pandas as pd


class Filings:
    freq = "irregular"
    fields = ("bvps",)

    def __init__(self, path):
        self.path = path

    def fetch(self, symbols, start, end):
        rows = pd.read_csv(self.path, parse_dates=["time", "known_at"])
        return rows[["time", "symbol", "known_at", "bvps"]]
```

| | |
|---|---|
| `freq` | how often it has values: a bar length such as `"1m"`, `"1D"`, or `"irregular"` |
| `fields` | the names of what it delivers |
| `per` | `"symbol"` if left out, or `"market"` for one series that all symbols share, such as an index |
| `fetch` | the rows that describe moments from `start` to `end`; it may read an API, a database, a file |

The harness always calls `fetch` with the same three arguments, and works them out from the model:

| Argument | |
|---|---|
| `symbols` | the model's symbols |
| `start` | as far back as its layers look, plus a few sessions to allow for gaps |
| `end` | the time of the decision, or the end of the backtest |

`fetch` returns a DataFrame with these columns. Extra rows and columns do no harm.

| Column | |
|---|---|
| `time` | what the row describes: a bar's **start**, a session's date, or any moment, such as the end of a quarter |
| `symbol` | leave it out if `per = "market"` |
| `known_at` | when you could first have used the row, with a timezone |
| your fields | numbers; leave out a row, or use NaN, where there is nothing |

**Take care with `known_at`.** A quarter that ends in March may be published in May. If `known_at`
says March, a backtest sees the future and nothing can warn you. It is required for irregular feeds.
Regular bars may leave it out if they are known as soon as they end.

A correction is another row with the same `time` and a later `known_at` (irregular feeds only).

## 2. Connect it

In the deployment, name the pipe and the class:

```toml
[feeds.fundamentals]
use = "my_feeds:Filings"
path = "filings.csv"
fields = { book_value = "bvps" }
```

- `use` is `module:Class`, from your workspace or an installed package.
- `fields` is only needed where the pipe has another name for a field: `{ pipe's name = "yours" }`.
- Everything else is passed to `__init__`, once per start of the harness. A relative `path` starts at the workspace.
- Keep keys and passwords out of the file. Read them in `__init__`, from the environment.

A pipe without a feed reads from the deployment's `[data]`, if that has its fields.

## 3. Try it

From your workspace, connect a feed to every pipe of a model and look at what it would be given:

```python
import json

import pandas as pd
import strata
from my_feeds import Filings

from strata_harness import Calendar, Connection, Pipes, Synthetic

model = strata.load("model.strata")
feeds = {
    "bars": Connection(Synthetic("1D")),
    "fundamentals": Connection(Filings("filings.csv"), {"book_value": "bvps"}),
}
pipes = Pipes(json.loads(model.describe()), feeds, Calendar())

now = pd.Timestamp("2024-06-03 21:00", tz="UTC")
pipes.load(now, now)
print(pipes.view(now)["fundamentals"])  # one column per symbol, in the order of model.universe
print(model.run(pipes.view(now)))
```

You get an error that names the pipe if a feed is missing, has the wrong fields or bar length, starts
too late, or returns a bar twice.
