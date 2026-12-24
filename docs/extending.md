# Extending the harness

Anything named with `use = "package.module:Name"` is imported from your workspace or an installed
package, and receives the other keys of its table as arguments. There is nothing to register.

## A data source

```python
class MySource:
    def __init__(self, freq="1D"):
        self.freq = freq

    def fetch(self, symbols, start, end):
        """Rows of time, symbol, open, high, low, close, volume, adjusted for splits."""
```

`time` is the session date for daily bars, and the bar's start for intraday bars. Unfinished bars
and bars outside the regular session are dropped for you. Intraday bars should start at the open.

## A feed

A feed delivers the values of one pipe of a [Strata model](../strata-compile/README.md). Any data
source above is a feed too, once it has `fields`.

```python
class Filings:
    freq = "irregular"  # or a bar length such as "1m", or "1D"
    fields = ("bvps",)
    per = "symbol"  # or "market": one series, without a symbol column

    def fetch(self, symbols, start, end):
        """Rows of time, symbol, known_at and the fields."""
```

Save it in your workspace, say in `my_feeds.py`, and name it in the deployment. Other keys are passed
to `__init__`, and `fields` is only needed where the pipe uses another name:

```toml
[feeds.fundamentals]
use = "my_feeds:Filings"
fields = { book_value = "bvps" }
```

- `time` is what a row describes: a bar's start, a session's date, or for an irregular feed any
  moment, such as the end of a quarter.
- `known_at` is when the row could first have been used, with a timezone. That keeps the future out
  of a backtest. Regular bars may leave it out if they are known as soon as they end.
- A correction is another row with the same `time` and a later `known_at` (irregular feeds only).

| Built in | Delivers |
|---|---|
| `alpaca` | open, high, low, close, volume |
| `alpaca-quotes` | the bid and ask standing at the end of each bar |
| `parquet` | any columns of a file or folder at `path` |
| `synthetic` | made-up bars, bid and ask |

Built-in feeds take their bar length from the pipe. `alpaca-quotes` makes one request for each symbol
and bar, which suits live trading; for a backtest, collect quotes in a parquet file. Both Alpaca feeds
use the free `feed = "iex"`, a single exchange whose bid and ask are often wider than the whole
market's. Use `feed = "sip"` if the model was trained on quotes from all exchanges.

## A broker

Implement `Broker` from [`broker.py`](../harness/src/strata_harness/broker.py);
[`alpaca.py`](../harness/src/strata_harness/alpaca.py) is a complete example. The constructor receives
`live=True` or `False`. Two rules matter most:

- `submit` must be safe to repeat: the same `order.id` trades once.
- `sync` reports each fill once, across restarts. `save` and `restore` carry what that takes.

## An extra table

```toml
[tables.earnings]
use = "models.tables:earnings"    # a function returning a DataFrame; or path = "x.parquet"
```

Index it by the moment each row became **known**, with a timezone. That is what keeps the future
out of a backtest.

## A trainer

Anything with `fit(ctx)`, named in `[refit]`: see [refitting.md](refitting.md).

## An input of your own that may be late

A model that reads something the harness does not manage can override `ready(ctx)` and raise
`strata_harness.data.StaleData` while it is missing. The decision then waits, up to `grace`.
