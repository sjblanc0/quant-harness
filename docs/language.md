# Strata language

A `.strata` file is a script that defines a model. It uses Python's syntax, but is read by the Strata
compiler and never run as Python. Types are checked when compiling.

```python
model(
    name="day-1",
    decide="daily at close+5m",
    universe=["AAA", "BBB", "CCC", "DDD", "SPY"],
    through="2024-06-28",
)

bars = pipe("close", "volume", per="symbol", every="1D", gaps="keep")
hedges = group("SPY")


def trend(returns: Symbols[float], fast: int = 20, slow: int = 120) -> Symbols[float]:
    return rolling_mean(returns, fast) - rolling_mean(returns, slow)


r1 = change(bars.close, 1)
liquid = not hedges and bars.close * bars.volume > 1e7
score = first(trend(r1) + trend(r1, fast=60, slow=250), 0)
output(weights=long_short(score, fraction=0.25, among=liquid))
```

```sh
strata check day-1.strata
strata compile day-1.strata
```

`check` reports problems without compiling. `compile` writes `day-1.sco`, which the harness runs. From
Python, use `strata.build(Path("day-1.strata"))`. See [Editor support](editors.md) for highlighting and
completion.

## Structure of a script

| Statement | Description |
|---|---|
| `from training import ranker` | Imports, first in the script. See [Imports](#imports) |
| `model(...)` | Name, schedule, symbols and training date. Required once, before any layer |
| `bars = pipe(...)` | An input. See [Pipes](#pipes) |
| `hedges = group("SPY")` | A set of symbols. See [Groups](#groups) |
| `def trend(...) -> ...:` | A function. See [Functions](#functions) |
| `r1 = change(bars.close, 1)` | A value. The type is optional: `r1: Symbols[float] = ...` |
| `output(weights=...)` | The target weights. Required once |

A name is assigned once. A value that is never used is an error, unless its name starts with `_`.
Everything that Strata provides is built in and its names cannot be reused.

`model` takes these arguments:

| Argument | Required | Description |
|---|---|---|
| `name` | yes | Name of the model, and of the compiled file |
| `decide` | yes | Decision schedule, such as `"every 30m from open+6m to close-10m"` or `"daily at close+5m"` |
| `flat_from` | no | Time from which the model holds no positions for the rest of the session |
| `universe` | when compiling | List of the symbols it trades |
| `through` | when compiling | Last day of training data, `"YYYY-MM-DD"`. Backtests use the model from the next day on. If nothing is trained, use the last day of the data it was designed with |

`universe` and `through` can also be given when compiling, which replaces those in the script.

## Pipes

A pipe declares an input of the model. The [deployment](deploying-models.md#connecting-feeds) connects it to a
feed.

```python
bars = pipe("close", "volume", per="symbol", every="1D", gaps="keep")
quotes = pipe("bid", "ask", per="symbol", every="1D", if_missing="skip_symbol")
fundamentals = pipe(
    "book_value", per="symbol", every="irregular", max_age="200D", if_missing="blank"
)
```

The names of the fields come first. A field is used as `bars.close`.

| Argument | Default | Description |
|---|---|---|
| `per` | required | `"symbol"`, or `"market"` for one series shared by all symbols |
| `every` | required | Bar length, or `"irregular"` |
| `if_missing` | `"wait"` | Behavior when data is missing. See [Missing data](deploying-models.md#missing-data) |
| `max_age` | none | Irregular pipes: maximum age of the latest value, measured from the time it describes |
| `history` | see [Reports](#reports) | Irregular pipes: how far back to look for earlier values |
| `gaps` | | `"keep"` retains rows with missing values. See [Gaps](#gaps) |

Pipes can have different bar lengths. A model sees the latest value of each pipe that was known at the time of
the decision.

### Reports

The bars of an irregular pipe are the values it received, such as quarterly reports. Functions look back over
them as over any other bars:

```python
reports = pipe(
    "revenue",
    "time",
    per="symbol",
    every="irregular",
    max_age="200D",
    history="1500D",
    if_missing="blank",
)
revenue_ttm = rolling_sum(reports.revenue, 4)
revenue_growth = change(reports.revenue, 4)
report_age = now.days - reports.time
```

- Only values known at the time of the decision count. A correction replaces the value with the same `time`.
- `max_age` applies to the latest value. If that is too old, the symbol has no values.
- `history` limits how far back earlier values are requested from the feed. The default is 730 days, or 120 days
  for each value needed if that is longer.
- Every irregular feed provides the fields `time` and `known_at`, as days since January 1, 1970. The
  clock has the same unit in `now.days`.

To combine reports with prices, compute the statistics of the reports first. A value that uses both, such as a
ratio of earnings to price, has no history.

### Gaps

By default, a row counts as a bar of a symbol only if all of its fields have values. A lookback of five bars
therefore skips missing days.

With `gaps="keep"`, every row counts for every symbol, and values can be missing. This is required for rolling
computations over cross-sectional results, such as the volatility of a market average.

Pipes that have the same bar length and `gaps="keep"` share their bars. A function can look back over them
together, for example to compute the beta of each stock to an index from another feed.

### Account and clock

These inputs are filled by the harness and need no pipe:

| Name | Type | Description |
|---|---|---|
| `account.weight` | `Symbols[float]` | Current weight, zero for symbols that are not held |
| `account.equity`, `account.cash` | `Market[float]` | Account values in dollars |
| `now.sessions` | `Market[float]` | Number of the current session, counted from a fixed date |
| `now.minutes` | `Market[float]` | Minutes since that session opened |
| `now.weekday` | `Market[float]` | 0 for Monday to 6 for Sunday |
| `now.day`, `now.month`, `now.year` | `Market[float]` | Date at the exchange |
| `now.days` | `Market[float]` | Days since January 1, 1970 in UTC, with a fraction for the time of day |

The current session is the one in progress, or the most recent one if the market is closed. `now.sessions` uses
the same count as `decide="every 5 sessions at close+5m"`.

## Types

| Type | Description |
|---|---|
| `Symbols[float]`, `Symbols[bool]` | One value per symbol |
| `Market[float]`, `Market[bool]` | One value for the market |
| `Weights` | A portfolio. The only type that `output` accepts |
| `Risk`, `Factors` | Results of [risk models](functions.md#risk-models), for the functions that use them |
| `Trees`, `Linear`, `Network`, `States`, `Custom` | Trained models |
| `Pipe` | A whole pipe, for functions such as `spread_bps` |
| `int`, `float`, `bool`, `str` | Settings, which are fixed when compiling |

Types are required for the arguments and results of functions, and for values that
[`previous`](#memory) reads before they are defined. A type that is given must be right.

- `Symbols` combined with `Market` gives `Symbols`. Functions such as `market_mean` go the other way.
- Conditions must be `bool`. Write `x > 0` instead of `x`.
- In arithmetic, `True` counts as 1 and `False` as 0.
- `Weights` can be used as `Symbols[float]`. Arithmetic on `Weights` gives `Symbols[float]`, and
  `weights(...)` turns the result into a portfolio again.
- `Market` and fixed numbers can be compared and combined with everything except `Risk`, `Factors` and
  trained models.

```
day-1.strata:18:52: among needs Symbols[bool], but volume is Symbols[float]: did you mean volume > 0?
    output(weights=long_short(score, fraction=0.25, among=volume))
                                                          ^
```

## Expressions

| Syntax | Description |
|---|---|
| `+ - * / % **` | Arithmetic. `x % y` is never negative, unlike in Python when `y` is negative |
| `< <= > >= == !=` | Comparisons, also chained: `0 < x <= 1` |
| `and`, `or`, `not` | Conditions |
| `a if condition else b` | A choice |
| `rank(r1, among=liquid)` | A call. See [Functions reference](functions.md) for all functions |

Expressions are evaluated for each symbol and bar. Those of fixed numbers are calculated when compiling:
`rolling_mean(r1, 6 * 20)`.

### Missing values

Missing values stay missing in arithmetic, also in a choice whose condition is missing. Comparisons with a
missing value are false.

```python
filled = first(r1, 0)
known = not missing(r1)
average = mean(near, far, score) if count(near, far, score) >= 2 else nan
```

`first` gives the first value that is not missing. `mean`, `sum` and `count` ignore missing values. Functions that
build a portfolio, such as `long_short`, do not accept values that can be missing; use `first(x, 0)`.

## Groups

A group is a fixed set of symbols. It is a `Symbols[bool]`: true for its members.

```python
hedges = group("SPY", "IWM")
stocks = not hedges
liquid = stocks and bars.close * bars.volume > 1e7
strength = rank(r1, among=stocks, by=sector)
book = long_short(first(strength, 0), 0.1, among=liquid)
```

By default, functions that compare symbols or build a portfolio use every symbol that has data. Two arguments
change that:

| Argument | Effect | Accepted by |
|---|---|---|
| `among` | Uses only the symbols for which the condition is true | [Cross-sectional](functions.md#cross-sectional) and [portfolio](functions.md#portfolio) functions, except `rebalance` |
| `by` | Treats symbols with the same value as separate groups | Cross-sectional functions |

Symbols that are left out have a missing value in cross-sectional results and a weight of zero in portfolios.
A symbol whose value in `by` is missing is left out too. With `by`, a statistic such as `market_mean` gives each
symbol the value of its own group.

A statistic over a group with one member gives that symbol's value to all others:

```python
spy = group("SPY")
index = market_sum(bars.close, among=spy)
trend = rolling_mean(index, 200)
```

Looking back over such a value requires a pipe with [`gaps="keep"`](#gaps).

## Functions

```python
def smooth(x: Symbols[float], share: float = 0.1) -> tuple[Symbols[float], Market[float]]:
    """Moves towards x by a share of the distance at each decision."""
    level: Symbols[float] = share * x + (1 - share) * first(previous(level), x)
    return level, market_mean(level)


calm, middle = smooth(r1)
quick, _ = smooth(r1, share=0.5)
```

A function has assignments and ends with one `return`. With several results, their types are listed in
`tuple[...]`, and the call assigns a name to each. A function can use the values of the script that are defined
above the call, and other functions, but not itself. Each call has its own layers and memory. In the
dashboard and in `model.layers`, the values inside are named after the result: `calm`, `calm.level`.

A function that is never called is only checked for syntax, and `strata check` lists it.

## Memory

`previous(x)` is the value of `x` at the last decision. It is the only place where a name can be used before
it is defined, including in its own definition:

```python
level: Symbols[float] = 0.1 * r1 + 0.9 * first(previous(level), r1)
```

| Form | Value at the first decision |
|---|---|
| `previous(x)` | Missing |
| `previous(x, start=0)` | 0. `start` is a fixed number, and the same in every use of `previous(x)` |
| `first(previous(x), other)` | The value of `other` |

Each decision counts as one bar: `rolling_std(previous(x), 21)` looks back over the last 21 decisions. A
value that combines `previous(x)` with a pipe has no history, so `rolling_std` does not accept it.

`x` must be a name. The harness stores its value with the deployment. It survives restarts and carries over to
new versions of the model, matched by name and symbol. After renaming `x`, or a function call that contains it,
it starts from the beginning. A decision that is skipped, rejected or halted leaves the memory unchanged.

### Common patterns

```python
# Update every five sessions
slow: Symbols[float] = near if now.sessions % 5 == 0 or missing(previous(slow)) else previous(slow)

# Smooth over time
smooth: Symbols[float] = 0.2 * near + 0.8 * first(previous(smooth), near)

# Ignore small changes
used: Symbols[float] = near if abs(near - first(previous(used), 9)) > 0.05 else previous(used)

# Different thresholds to enter and exit
on: Symbols[bool] = score > 0.4 if previous(on, start=False) else score > 0.6

# Decisions since an event
since: Symbols[float] = 0 if on else previous(since) + 1

# Largest equity so far
peak: Market[float] = max(account.equity, previous(peak, start=0))
fall = 1 - account.equity / peak
```

> [!IMPORTANT]
> Remember returns, not prices. Price history is adjusted after a split or dividend, so a remembered price can
> differ from the same day's price in later data.

### Several strategies in one model

A model can hold several books and combine them into one set of weights. Positions that offset each other are
netted before anything is traded. Each book can keep a record of its own returns:

```python
def strategy(x: Symbols[float]) -> tuple[Weights, Market[float]]:
    book: Weights = long_short(first(x, 0), 0.1)
    made: Market[float] = market_sum(previous(book, start=0) * r1)
    return book, rolling_std(previous(made), 63, min_bars=20)


book_a, risk_a = strategy(near)
book_b, risk_b = strategy(far)
combined = (book_a / risk_a + book_b / risk_b) / (1 / risk_a + 1 / risk_b)
target = weights(combined)
```

`r1` must cover the time between two decisions, here one day.

## Trained models

A trained model is called with its features:

```python
score = ranker(near, bars.volume, gap=near - far)
```

The names must match the features used in training. They are the name of each value or field, or the name
given with `=`, which expressions need. Settings of the layer type, such as `history=60` for a network, are
also given by name. `history`, `symbols`, `state` and `width` are therefore not available as names of features
where the model has such a setting.

The model comes from an [import](#python-modules), or is supplied when compiling, which replaces the import:

```sh
strata compile day-1.strata --data ranker=ranker.txt
```

```python
strata.build(Path("day-1.strata"), data={"ranker": booster})
```

| Trained with | Type | Settings |
|---|---|---|
| LightGBM | `Trees` | |
| PyTorch, or any ONNX file | `Network` | `history`, `symbols` |
| `strata.linear(...)` | `Linear` | |
| `strata.states(...)` | `States` | `state`, `history` |
| A [custom layer](functions.md#custom-layers) | `Custom` | `history` |

See [Trained data](strata-format.md#trained-data) for the accepted files, and
[Compiling models](compiling-models.md#pytorch-networks) for PyTorch.

`[first_model, second_model](near, far)` averages several models of the same type. An imported list of models
does the same.

## Imports

```python
from training import ranker
from parts.trends import trend as rise
```

| Source | Read by | Can provide |
|---|---|---|
| `parts/trends.strata`, in the folder of the script | The compiler | Functions, groups, pipes and fixed numbers |
| `training.py`, in the folder of the script, or an installed package | Python, once, while compiling | Trained models, numbers, text, dates, and lists of these |

`import x` and `import *` are not available. It is an error if both `training.strata` and `training.py`
exist.

### Other scripts

A script that is imported has no `model` and no `output`. It can import others, but not in a circle.

### Python modules

A module is ordinary Python and can use any library:

```python
# training.py
from pathlib import Path

import lightgbm as lgb

symbols = ["AAA", "BBB", "CCC", "DDD"]
through = "2024-06-28"
ranker = lgb.Booster(model_file=Path(__file__).with_name("ranker.txt"))
```

| Value in Python | In the script |
|---|---|
| LightGBM model | `Trees` |
| PyTorch module | `Network` |
| `strata.linear(...)`, `strata.states(...)` | `Linear`, `States` |
| `Path` of a saved model or of a [custom layer](functions.md#custom-layers) | The type of its content |
| List of trained models of one type | Their average |
| `int`, `float`, `bool`, `str`, date, also from NumPy and pandas | A fixed value. Dates become text |
| List, tuple or array of these | A list, such as for `universe` or `group` |

- The values are stored in the `.sco` file. The harness needs neither the module nor its libraries.
- A Python function cannot be imported, because it would have to run at every decision. Write it as a
  function of a script, or as a [custom layer](functions.md#custom-layers).
- The module runs each time the script is compiled. If training takes long, save its result and load it in the
  module.
- The syntax and types of the script are checked first, so that a mistake is found before a training starts.
  `strata check` does not run the module.
- Compiling a script runs the code it imports. Only compile scripts that you trust. Installing and running a
  `.sco` file does not run Python code.

`strata compile` uses the Python environment of the harness. If the module needs libraries of another
environment, install the [`strata` package](compiling-models.md#install-the-compiler) there and run
`python -m strata compile day-1.strata`, or call `strata.build`. The stand-alone compiler `stratac` does not run
Python, and needs `--data` for every trained model.

## Numeric width

Values are computed in 64-bit floating point. Every function accepts `width=32`, which rounds its result to 32 bits,
for example to match ranks computed from 32-bit data. `float32(...)` does the same for arithmetic:

```python
narrow = rank(r1, width=32)
ratio = float32(near / far)
```

The width can also be chosen when compiling, for all layers without a width of their own or for some:

```sh
strata compile day-1.strata --width 32
strata compile day-1.strata --width narrow=32
```

```python
strata.build(Path("day-1.strata"), width={"narrow": 32})
```

## Differences from Python

These are not available: loops, `if` statements, classes, `lambda`, comprehensions, `try`, `with`,
decorators, f-strings, dictionaries, indexing, and assigning a name twice. The compiler names the line and
suggests an alternative. To generate many similar layers, generate the script, or build
a [recipe](strata-format.md#recipes) as a dictionary in Python.
