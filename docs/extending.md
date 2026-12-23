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

## A broker

Implement `Broker` from [`broker.py`](../src/quant_harness/broker.py);
[`alpaca.py`](../src/quant_harness/alpaca.py) is a complete example. The constructor receives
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

## A model that is hard to pickle

`fit` can return anything picklable. For large networks, save the weights to a file and return its
path.
