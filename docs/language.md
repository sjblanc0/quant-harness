# Strata language

A `.strata` file is a script that defines a model. It uses Python's syntax, but is read by the Strata
compiler and never run as Python. Mistakes, such as ranking a single number, are found when compiling.

```python
model(
    name="day-1",
    decide="daily at close+5m",
    universe=["AAA", "BBB", "CCC", "DDD", "SPY"],
    through="2024-06-28",
)

bars = pipe("close", "volume", per="symbol", every="1D", gaps="keep")
hedges = group("SPY")


def trend(returns, fast=20, slow=120):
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
| `def trend(...):` | A function. See [Functions](#functions) |
| `r1 = change(bars.close, 1)` | A value |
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
| `through` | when compiling | Last day of training data, `"YYYY-MM-DD"` |

`universe` and `through` can also be given when compiling, which replaces those in the script.

## Pipes

```python
bars = pipe("close", "volume", per="symbol", every="1D", gaps="keep")
vix = pipe("level", per="market", every="1D")
```

The fields come first. `per` and `every` are required. `gaps`, `if_missing`, `max_age` and `history` are
optional and described under [Pipes](strata-format.md#pipes) in the format reference. A field is used as
`bars.close`. With `per="symbol"` it has a value for each symbol, and with `per="market"` one value.

These inputs are filled by the harness and need no pipe:

| Name | Description |
|---|---|
| `account.weight` | Current weight of each symbol |
| `account.equity`, `account.cash` | Value and cash of the account |
| `now.sessions`, `now.month`, `now.weekday`, ... | The clock. See [Built-in pipes](strata-format.md#built-in-pipes) |

## Kinds of values

The compiler works out what each value is and checks how it is used. Scripts do not declare types, and Python's type
annotations are not accepted.

| Kind | Examples |
|---|---|
| One number per symbol | `bars.close`, `rank(r1)` |
| One condition per symbol | `r1 > 0`, `group("SPY")` |
| One number or condition for the market | `market_mean(r1)`, `account.equity > 1e5` |
| A portfolio | `long_short(...)`, `weights(...)`. The only kind that `output` accepts |
| A covariance matrix, or factor loadings | [Risk models](strata-format.md#risk-models), for the functions that use them |
| A trained model | See [Trained models](#trained-models) |
| A whole pipe | `quotes`, for functions such as `spread_bps` |
| A fixed value | `20`, `0.5`, `True`, `"SPY"`. Settings of functions must be fixed |

- A value per symbol combined with one for the market gives one per symbol. Functions such as `market_mean` go the
  other way.
- A condition is required where one is used. Write `x > 0` instead of `x`.
- In arithmetic, `True` counts as 1 and `False` as 0.
- Arithmetic on a portfolio gives one number per symbol, and `weights(...)` turns the result into a portfolio again.
- Covariance matrices, factor loadings and trained models cannot be used in arithmetic.

```
day-1.strata:18:55: among needs one condition per symbol, but volume is one number per symbol: did you mean volume > 0?
    output(weights=long_short(score, fraction=0.25, among=volume))
                                                          ^
```

## Expressions

| Syntax | Description |
|---|---|
| `+ - * / % **` | Arithmetic |
| `< <= > >= == !=` | Comparisons, also chained: `0 < x <= 1` |
| `and`, `or`, `not` | Conditions, for each symbol |
| `a if condition else b` | A choice, for each symbol |
| `abs exp log log1p sqrt sign floor ceil round tanh` | Functions of one value |
| `min(...)`, `max(...)`, `clip(x, low, high)` | The lowest, the highest, and a value within limits |
| `first(...)` | The first value that is not missing |
| `mean(...)`, `sum(...)`, `count(...)` | Of the values that are not missing |
| `missing(x)`, `nan` | Whether a value is missing, and a missing value |

Missing values stay missing in arithmetic, also in a choice whose condition is missing. Comparisons with a
missing value are false. Use `first(x, 0)` to replace them, for example before `long_short`, which does not
accept them.

`x % y` is never negative, unlike in Python when `y` is negative.

Expressions of fixed numbers are calculated when compiling: `rolling_mean(r1, 6 * 20)`.

## Layer functions

Each [layer type](strata-format.md#layer-types) is a function with the same name. The inputs come first. A
required setting can follow them, and the others are given by name:

```python
rolling_mean(r1, 20)
rolling_std(r1, 20, min_bars=10)
rank(r1, among=liquid, by=sector)
long_short(score, fraction=0.1)
```

| Layer type | In a script |
|---|---|
| `return` | `change(x, bars)`, since `return` is a word of Python |
| `ratio`, `difference`, `formula` | Arithmetic: `a / b`, `a - b` |
| `fill` | `first(x, 0)` |
| `trees`, `linear`, `network`, `states`, `custom` | [Trained models](#trained-models) are called by their name |

`among` is a condition that selects symbols, and `by` groups them by a value. Both are accepted where the
layer type has them. `width=32` stores a result as a 32-bit number, and `float32(...)` does so for
arithmetic. See [Numeric width](strata-format.md#numeric-width).

## Groups

```python
hedges = group("SPY", "IWM")
stocks = not hedges
```

A group is a condition per symbol: true for its members. It can be used in any condition and as `among`.

## Functions

```python
def smooth(x, share=0.1):
    """Moves towards x by a share of the distance at each decision."""
    level = share * x + (1 - share) * first(previous(level), x)
    return level, market_mean(level)


calm, middle = smooth(r1)
quick, _ = smooth(r1, share=0.5)
```

A function has assignments and ends with one `return`. With several results, the call assigns a name to each.
A function can use the values of the script that are defined above the call, and other functions, but not
itself. Each call has its own layers and memory. In the dashboard and in `model.layers`, the values inside are
named after the result: `calm`, `calm.level`.

A function is checked where it is called, with the values it is given there. One that is never called is only checked
for syntax, and `strata check` lists it.

## Memory

`previous(x)` is the value of `x` at the last decision. It is the only place where a name can be used before
it is defined, including in its own definition:

```python
level = 0.1 * r1 + 0.9 * first(previous(level), r1)
```

| Form | Value at the first decision |
|---|---|
| `previous(x)` | Missing |
| `previous(x, start=0)` | 0. `start` is a fixed number, and the same in every use of `previous(x)` |
| `first(previous(x), other)` | The value of `other` |

Each decision counts as one bar: `rolling_std(previous(x), 21)` looks back over the last 21 decisions. A
value that combines `previous(x)` with a pipe has no history, so `rolling_std` does not accept it.

`x` must be a name. Remembered values belong to that name: renaming it, or a function call that contains it,
starts from the beginning after the new version is installed. See [Memory](strata-format.md#memory) for how the
harness keeps them.

## Trained models

A trained model is called with its features:

```python
score = ranker(near, bars.volume, gap=near - far)
```

The names must match the features used in training. They are the name of each value or field, or the name
given with `=`, which expressions need. Settings of the model, such as `history=60` for a network, are
also given by name. `history`, `symbols`, `state` and `width` are therefore not available as names of features
where the model has such a setting.

The model comes from an [import](#python-modules), or is supplied when compiling, which replaces the import:

```sh
strata compile day-1.strata --data ranker=ranker.txt
```

```python
strata.build(Path("day-1.strata"), data={"ranker": booster})
```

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
| LightGBM model | A tree model |
| PyTorch module | A network |
| `strata.linear(...)`, `strata.states(...)` | A linear model, or a hidden Markov model |
| `Path` of a saved model or of a [custom layer](strata-format.md#custom-layers) | The model in the file |
| List of trained models of one type | Their average |
| Number, `True` or `False`, text or date, also from NumPy and pandas | A fixed value. Dates become text |
| List, tuple or array of these | A list, such as for `universe` or `group` |

- The values are stored in the `.sco` file. The harness needs neither the module nor its libraries.
- A Python function cannot be imported, because it would have to run at every decision. Write it as a
  function of a script, or as a [custom layer](strata-format.md#custom-layers).
- The module runs each time the script is compiled. If training takes long, save its result and load it in the
  module.
- The script is checked first, so that a mistake is found before a training starts.
  `strata check` does not run the module.
- Compiling a script runs the code it imports. Only compile scripts that you trust. Installing and running a
  `.sco` file does not run Python code.

`strata compile` uses the Python environment of the harness. If the module needs libraries of another
environment, install the [`strata` package](compiling-models.md#install-the-compiler) there and run
`python -m strata compile day-1.strata`, or call `strata.build`. The stand-alone compiler `stratac` does not run
Python, and needs `--data` for every trained model.

## Differences from Python

These are not available: type annotations, loops, `if` statements, classes, `lambda`, comprehensions, `try`, `with`,
decorators, f-strings, dictionaries, indexing, and assigning a name twice. The compiler names the line and
suggests an alternative. To generate many similar layers, build a [recipe](strata-format.md#recipes) as a
dictionary in Python.
