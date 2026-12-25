# Extending

Custom components are Python objects referenced by import path:

```toml
[data]
use = "package.module:Name"
option = "value"
```

The object is imported from the workspace or an installed package. The other keys of the table are
passed as arguments. No registration is required.

## Data sources

A data source provides prices for `[data]`:

```python
class MySource:
    def __init__(self, freq="1D"):
        self.freq = freq

    def fetch(self, symbols, start, end):
        """Return time, symbol, open, high, low, close and volume, adjusted for splits."""
```

`time` is the session date for daily bars and the start of the bar for intraday bars. Unfinished bars
and bars outside regular trading hours are discarded. Intraday bars should be aligned to the open.

## Feeds

A feed provides data for one pipe of a Strata model. See [Custom feeds](custom-feeds.md).

A data source that defines `fields` can also be used as a feed.

## Brokers

Implement the `Broker` class in [`broker.py`](../harness/src/strata_harness/broker.py). The constructor
receives `live=True` or `live=False`. See [`alpaca.py`](../harness/src/strata_harness/alpaca.py) for a
complete implementation.

- `submit` must be idempotent. Submitting the same `order.id` twice must place one order.
- `sync` must report each fill exactly once, including across restarts. Use `save` and `restore` to
  persist the required state.

To support [styles of execution](execution.md) other than `market`, add these:

| Member | Description |
|---|---|
| `kinds` | The kinds of orders accepted, from `"market"`, `"limit"`, `"open"` and `"close"` |
| `orders(ids, since)` | Returns an `OrderState` for each of these orders. Leave out orders that the broker does not know (yet) |
| `hold(kind, at, cal)` | Optional. The earliest time from `at` on at which an order for the `"open"` or `"close"` auction is accepted |
| `fractional_shorts` | Optional. `False` if short positions must be whole shares |

Without `orders`, orders are sent once and not followed. A position then takes two decisions to switch sides if
`can_flip` is `False`.

## Notifiers

A class with a method `send(notice)`. See [Custom notifiers](notifications.md#custom-notifiers).

## Tables

A table is an additional dataset for Python models, available as `ctx.table("earnings")`:

```toml
[tables.earnings]
use = "models.tables:earnings"
```

`use` refers to a function that returns a DataFrame. For a Parquet file, set `path` instead.

The index must be the time at which each row became known, with a time zone. Rows after the decision
time are not visible to the model.

## Trainers

A trainer implements `fit(ctx)`. See [Using a separate trainer](refitting.md#using-a-separate-trainer).

## External inputs

A model that reads data outside the harness can override `ready(ctx)` and raise
`strata_harness.data.StaleData` while the data is unavailable. The decision is retried until `grace`
expires.
