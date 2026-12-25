# Custom feeds

A feed provides the data for one [pipe](strata-format.md#pipes) of a Strata model. It is a Python class
with a `fetch` method. No base class is required.

## Implement the feed

Create `my_feeds.py` in your workspace:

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

### Attributes

| Name | Required | Description |
|---|---|---|
| `freq` | yes | Bar length, such as `"1m"` or `"1D"`, or `"irregular"` |
| `fields` | yes | Names of the fields it provides |
| `per` | no | `"symbol"` (default), or `"market"` for a single series shared by all symbols |

### `fetch(symbols, start, end)`

| Argument | Description |
|---|---|
| `symbols` | Symbols of the model |
| `start` | Start of the required history, including a margin for gaps |
| `end` | Time of the decision, or the end of the backtest |

Return a DataFrame with these columns. Additional rows and columns are ignored.

| Column | Description |
|---|---|
| `time` | Time the row describes: the start of a bar, a session date, or any point in time |
| `symbol` | Symbol. Omit if `per` is `"market"` |
| `known_at` | Time the row became available, with a time zone. Required for irregular feeds |
| Fields | Numeric values. Use NaN or omit the row if there is no value |

> [!WARNING]
> `known_at` must be the publication time, not the period the data describes. For example, results for
> a quarter ending in March may be published in May. An incorrect `known_at` introduces look-ahead
> bias that cannot be detected.

Regular feeds can omit `known_at` if bars are available as soon as they end.

Models can also use `time` and `known_at` of an irregular feed as fields. Do not list them in `fields`.

A model can look back over earlier rows of an irregular feed. `start` then includes the history it needs.

To publish a correction in an irregular feed, add a row with the same `time` and a later `known_at`.

## Connect the feed

Reference the class in the deployment, under the name of the pipe:

```toml
[feeds.fundamentals]
use = "my_feeds:Filings"
path = "filings.csv"
fields = { book_value = "bvps" }
```

| Key | Description |
|---|---|
| `use` | Import path of the class |
| `fields` | Maps pipe fields to feed fields, where the names differ |
| `path` | Passed to the constructor. Relative paths are resolved from the workspace |
| Other keys | Passed to the constructor |

Read credentials from the environment, not from the deployment file.

## Test the feed

Run the following from your workspace. It connects the feed to a model and prints the inputs and the
resulting weights:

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

An error is raised if a feed is missing, has incompatible fields or bar length, does not provide enough
history, or returns duplicate bars.
