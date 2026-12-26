# Strata format

Strata is a binary format for layered trading models. A model is written as a recipe of pipes and
layers, and compiled together with its trained data into a `.sco` file.

```
feeds                   pipes         layers                          output
alpaca bars      ──>    bars    ──>   return, rank ─┐
alpaca quotes    ──>    quotes  ──>   spread ───────┴─> trees ─> book ─> target weights
```

For a tutorial, see [Compiling models](compiling-models.md).

## Recipes

A recipe is a TOML file, or a Python dictionary with the same structure. Models can also be written in the
[Strata language](language.md), which the compiler translates to a recipe.

```toml
name = "day-1"
decide = "every 30m from open+6m to close-10m"
flat_from = "close-30m"
```

| Key | Required | Description |
|---|---|---|
| `name` | yes | Name of the model |
| `decide` | yes | Decision schedule |
| `flat_from` | no | Time from which the model holds no positions for the rest of the session |
| `pipes` | yes | Inputs |
| `layers` | yes | Computations |
| `groups` | no | Named sets of symbols. See [Groups](#groups) |
| `memory` | no | Values carried over to the next decision. See [Memory](#memory) |
| `output.weights` | yes | Layer that provides the target weights |

`decide` accepts these forms:

- `every 30m from open+6m to close-10m`
- `daily at close+5m`
- `every 5 sessions at close+5m`

## Pipes

A pipe declares an input of the model. The [deployment](deploying-models.md#connecting-feeds) connects
it to a feed.

```toml
[pipes.bars]
fields = ["close", "volume"]
per = "symbol"
every = "1m"

[pipes.quotes]
fields = ["bid", "ask"]
per = "symbol"
every = "1m"
if_missing = "skip_symbol"

[pipes.fundamentals]
fields = ["book_value"]
per = "symbol"
every = "irregular"       
max_age = "200D"
if_missing = "blank"
```

| Key | Default | Description |
|---|---|---|
| `fields` | required | Names of the fields |
| `per` | required | `"symbol"`, or `"market"` for one series shared by all symbols |
| `every` | required | Bar length, or `"irregular"` |
| `if_missing` | `"wait"` | Behavior when data is missing. See [Missing data](deploying-models.md#missing-data) |
| `max_age` | none | Irregular pipes: maximum age of the latest value, measured from the time it describes |
| `history` | see [Reports](#reports) | Irregular pipes: how far back to look for earlier values |
| `gaps` | | `"keep"` retains rows with missing values. See [Gaps](#gaps) |
| `from` | | `"portfolio"` or `"clock"`. See [Built-in pipes](#built-in-pipes) |

Pipes can have different bar lengths. A layer sees the latest value of each pipe that was known at the
time of the decision.

### Reports

The bars of an irregular pipe are the values it received, such as quarterly reports. Layers look back over them as
over any other bars:

```toml
[pipes.reports]
fields = ["revenue", "time"]
per = "symbol"
every = "irregular"
max_age = "200D"
history = "1500D"
if_missing = "blank"

[layers]
revenue_ttm    = { type = "rolling_sum", of = "reports.revenue", window = 4 }
revenue_growth = { type = "return", of = "reports.revenue", bars = 4 }
report_age     = { type = "formula", of = ["now.days", "reports.time"], value = "now.days - reports.time" }
```

- Only values known at the time of the decision count. A correction replaces the value with the same `time`.
- `max_age` applies to the latest value. If that is too old, the symbol has no values.
- `history` limits how far back earlier values are requested from the feed. The default is 730 days, or 120 days
  for each value needed if that is longer.
- Every irregular feed provides the fields `time` and `known_at`, as days since January 1, 1970. The
  [clock](#built-in-pipes) has the same unit in `days`.

To combine reports with prices, compute the statistics of the reports first. A layer that uses both, such as a
ratio of earnings to price, has only a latest value.

### Gaps

By default, a row counts as a bar of a symbol only if all of its fields have values. A lookback of five
bars therefore skips missing days.

With `gaps = "keep"`, every row counts for every symbol, and values can be missing. This is required for
rolling computations over cross-sectional layers, such as the volatility of a market average.

Pipes that have the same bar length and `gaps = "keep"` share their bars. A layer can look back over them
together, for example to compute the beta of each stock to an index from another feed.

### Built-in pipes

Pipes with `from` are filled by the harness and do not need a feed. They use `every = "irregular"`.

```toml
[pipes.held]
fields = ["weight"]
per = "symbol"
every = "irregular"
from = "portfolio"

[pipes.now]
fields = ["sessions", "weekday"]
per = "market"
every = "irregular"
from = "clock"
```

| `from` | `per` | Fields |
|---|---|---|
| `"portfolio"` | `"symbol"` | `weight`: current weight, zero for symbols that are not held |
| `"portfolio"` | `"market"` | `equity`, `cash`: account values in dollars |
| `"clock"` | `"market"` | `sessions`: number of the current session, counted from a fixed date<br>`minutes`: minutes since that session opened<br>`weekday`: 0 for Monday to 6 for Sunday<br>`day`, `month`, `year`: date at the exchange<br>`days`: days since January 1, 1970 in UTC, with a fraction for the time of day |

The current session is the one in progress, or the most recent one if the market is closed. `sessions` uses
the same count as `decide = "every 5 sessions at close+5m"`.

## Layers

A layer computes values from its inputs, listed in `of`. An input is a field of a pipe, a whole pipe or
another layer.

```toml
[layers]
r5     = { type = "return", of = "bars.close", bars = 5 }
r30    = { type = "return", of = "bars.close", bars = 30 }
volume = { type = "log1p", of = "bars.volume" }
rank5  = { type = "rank", of = "r5" }
spread = { type = "spread_bps", of = "quotes" }
value  = { type = "ratio", of = ["fundamentals.book_value", "bars.close"] }
score  = { type = "trees", of = ["r5", "r30", "volume", "rank5", "spread", "value"], data = "trees" }
book   = { type = "long_short", of = "score", fraction = 0.2 }

[output]
weights = "book"
```

### Layer types

**Elementwise**

| Type | Result | Settings |
|---|---|---|
| `return` | Fractional change over a number of bars | `bars`, `within` |
| `log`, `log1p` | Natural logarithm of `x` or `1 + x` | |
| `ratio`, `difference` | First input divided by, or minus, the second | |
| `formula` | [Expression](#formulas) over the inputs | `value` |
| `lag` | Value a number of bars earlier | `bars`, `within` |
| `fill` | The input, with missing values replaced by `value` | `value` |
| `spread_bps` | Bid-ask spread in basis points, from a pipe with `bid` and `ask` | |

**Rolling**

| Type | Result | Settings |
|---|---|---|
| `rolling_sum`, `rolling_mean`, `rolling_std`, `rolling_median`, `rolling_max`, `rolling_min` | Statistic over the window | `window`, `min_bars`, `within` |
| `rolling_quantile` | Quantile of the window | `share`, `window`, `min_bars`, `within` |
| `rolling_rank` | Percentile rank of the latest value in the window; the highest is 1 | `window`, `min_bars`, `within` |
| `rolling_count` | Number of values in the window that are not missing | `window`, `min_bars`, `within` |
| `rolling_corr` | Correlation of the two inputs | `window`, `min_bars`, `within` |
| `rolling_beta` | Regression slope of the first input on the second | `window`, `min_bars`, `within` |
| `rolling_residual` | Latest residual of that regression | `window`, `min_bars`, `within` |
| `ewm_mean`, `ewm_std` | Exponentially weighted mean or standard deviation | `window`, `decay` |
| `wilder_mean` | Wilder's moving average, as used in RSI and ATR | `window`, `history` |
| `drawdown` | Drawdown from the highest level in the window, computed from returns | `window`, `min_bars`, `within` |
| `distance` | Squared Mahalanobis distance of the latest values from the window before them. Measures how unusual they are together | `window`, `min_bars`, `ridge` |
| `exposures` | Coefficients of a regression of a market series on the series of several symbols, without an intercept. See [Hedge ratios](#hedge-ratios) | `window`, `min_bars`, `ridge` |

**Session**

| Type | Result | Settings |
|---|---|---|
| `session_sum` | Sum of a field since the open | |
| `session_bar` | Number of earlier bars in the session | |
| `past_sessions_mean` | Average of the means of the last completed sessions | `sessions` |

**Cross-sectional**

| Type | Result | Settings |
|---|---|---|
| `rank` | Rank among symbols, scaled from -1 to 1 | |
| `rank_share` | Percentile rank among symbols; the highest is 1 | |
| `place` | Ordinal rank; the highest value is 1 | |
| `zscore` | Standard deviations from the mean of all symbols | `limit` |
| `normal_rank` | Rank, transformed to a normal distribution (Blom) | |
| `residual` | Residual of the first input after a regression on the others, with an intercept | `min_symbols` |
| `market_corr` | Correlation of the two inputs over all symbols | |
| `market_mean`, `market_sum`, `market_std`, `market_max`, `market_min`, `market_count` | Statistic over all symbols | |
| `market_quantile` | Quantile over all symbols | `share` |

**Models**

| Type | Result | Settings |
|---|---|---|
| `trees` | Prediction of a LightGBM model | `data` |
| `linear` | Weighted sum, optionally passed through a sigmoid | `data` |
| `network` | Output of a neural network | `data`, `history`, `symbols` |
| `states` | Probability of one state of a hidden Markov model, given the last bars | `data`, `state`, `history` |
| `custom` | Result of your own code. See [Custom layers](#custom-layers) | `data`, `history` |

If `data` lists several models, their predictions are averaged. The names of the inputs, without the pipe, must
be the features used in training. If they differ, `features` lists the names used in training, in the order
of `of`.

**Portfolio**

| Type | Result | Settings |
|---|---|---|
| `long_short` | Long the top share of symbols and short the bottom | `fraction`, `min_symbols` |
| `keep_top` | 1 for selected symbols, otherwise 0. Inputs: score, current weights, share that can enter, share that can stay | `min_enter`, `min_stay` |
| `capped` | Weights proportional to the input, with a maximum. An optional second input sets the total, which is 1 by default | `cap`, `min_symbols`, `group_cap` |
| `weights` | The input as weights, with zero for missing values. Negative values are short positions | |
| `rebalance` | The first input, or the second (current weights) if no weight changes by `least` or more and no position is closed | `least` |

Layers for risk models and optimization are described in [Portfolio construction](#portfolio-construction).

Cross-sectional and portfolio layers also accept `among` and `by`. See [Groups](#groups).

### Settings

| Setting | Description |
|---|---|
| `bars` | Number of bars to look back |
| `window` | Number of bars in the window |
| `min_bars` | Minimum number of bars in the window. Default: `window` |
| `within` | `"session"` limits the lookback to the current session |
| `history` | `network`, `states`, `custom`: number of bars passed to the model. `wilder_mean`: number of bars before the decision at which the average starts |
| `limit` | `zscore`: largest absolute value of the result |
| `ridge` | Added to the diagonal of the covariance (`distance`) or of the regression (`exposures`). Default: 0 |
| `state` | Number of the state, counted from 0 |
| `decay` | Weight of each bar relative to the next |
| `symbols` | `"together"` passes all symbols to the network at once |
| `group_cap` | `capped`: largest total weight of the symbols with the same `by` |
| `min_symbols` | `long_short`: holds nothing below this number of symbols. `residual`: gives no result below it. `capped`: below this number, the cap becomes an equal share |
| `min_enter`, `min_stay` | Minimum number of symbols that can enter or stay, regardless of the share |
| `width` | All layers. See [Numeric width](#numeric-width) |

### Formulas

```toml
spread = { type = "formula", of = ["bars.high", "bars.low"], value = "log(bars.high / bars.low) ^ 2" }
liquid = { type = "formula", of = ["score", "volume"], value = "if(volume >= 1e6, score, nan)" }
```

A formula is evaluated for each symbol and bar. It must use every input listed in `of`.

| | |
|---|---|
| Arithmetic | `+`, `-`, `*`, `/`, `^`, and `%` for the remainder, which is never negative |
| Comparison | `<`, `<=`, `>`, `>=`, `==`, `!=` |
| Logic | `and`, `or`, `not` |
| Functions | `abs`, `exp`, `log`, `log1p`, `sqrt`, `floor`, `ceil`, `round`, `sign`, `sin`, `cos`, `tanh`, `min(a, b, ...)`, `max(a, b, ...)`, `clip(x, low, high)`, `normal_cdf`, `normal_inverse`, `missing(x)`, `if(condition, then, else)`, `first(a, b, ...)` for the first value that is not missing |
| Functions that ignore missing values | `mean(a, b, ...)`, `sum(a, b, ...)`, `count(a, b, ...)` |
| Constants | Numbers, `nan` |

Comparisons with a missing value are false. Other operations on a missing value return a missing value.

To average several scores where some may be missing, use `mean`. To require at least two of three, use
`if(count(a, b, c) >= 2, mean(a, b, c), nan)`.

### Hedge ratios

`exposures` finds how much of each symbol best explains a market series, for example how a stock portfolio moves
with several ETFs:

```toml
beta  = { type = "exposures", of = ["memory.ret", "memory.etf_ret", "usual"], among = "group.etfs", window = 63, min_bars = 20, ridge = 0.002 }
hedge = { type = "formula", of = "beta", value = "-0.5 * clip(beta, 0, 1.2)" }
```

The first input is one series for the market, and the second has a series for each symbol. The optional third
input gives the expected value of each coefficient: `ridge` pulls the results towards it, and it is the result
while fewer than `min_bars` bars are available. Bars with a missing value are left out.

### Numeric width

Layers compute in 64-bit floating point. Set `width = 32` to round the result of a layer to 32 bits, for
example to match ranks computed from 32-bit data.

The width can be set in the recipe or at compile time:

```python
strata.build(..., width=32)  # all layers without a width in the recipe
strata.build(..., width={"momentum": 32})  # overrides the recipe for these layers
```

The equivalent options are `--width 32` and `--width momentum=32`.

## Groups

By default, cross-sectional and portfolio layers use every symbol that has data. Two settings change that:

| Setting | Effect | Applies to |
|---|---|---|
| `among` | Uses only the symbols for which this input is true | Cross-sectional and portfolio layers, except `rebalance` |
| `by` | Treats symbols with the same value of this input as separate groups | Cross-sectional layers |

Both take any input with one value per symbol: a layer, a pipe field or a named group. A missing value excludes
the symbol.

`[groups]` names fixed sets of symbols. An input refers to one as `group.NAME`, which is 1 for its members
and 0 for the others.

```toml
[groups]
hedges = ["SPY", "IWM"]
stocks = { except = "hedges" }

[layers]
strength = { type = "rank", of = "r20", among = "group.stocks", by = "company.sector" }
liquid   = { type = "formula", of = ["dollars", "group.stocks"], value = "group.stocks and dollars > 1e7" }
book     = { type = "long_short", of = "strength", fraction = 0.1, among = "liquid" }
```

Symbols that are left out have a missing value in cross-sectional layers and a weight of zero in portfolio
layers. With `by`, a statistic such as `market_mean` gives each symbol the value of its own group.

### One symbol as a market series

A statistic over a group with one member gives that symbol's value to all others:

```toml
[groups]
spy = ["SPY"]

[layers]
index = { type = "market_sum", of = "bars.close", among = "group.spy" }
trend = { type = "rolling_mean", of = "index", window = 200 }
```

Looking back over such a layer requires a pipe with [`gaps = "keep"`](#gaps).

### Several strategies in one model

A model can hold several books and combine them into one set of weights. Positions that offset each other are
netted before anything is traded. With [memory](#memory), each book can keep a record of its own returns:

```toml
[memory]
book_a = { layer = "book_a", per = "symbol", start = 0 }
ret_a  = { layer = "ret_a", per = "market" }
# the same for b

[layers]
r      = { type = "return", of = "bars.close", bars = 1 }
made_a = { type = "formula", of = ["memory.book_a", "r"], value = "memory.book_a * r" }
ret_a  = { type = "market_sum", of = "made_a" }
risk_a = { type = "rolling_std", of = "memory.ret_a", window = 63, min_bars = 20 }
# the same for b
net    = { type = "formula", of = ["risk_a", "risk_b", "book_a", "book_b"], value = "(book_a / risk_a + book_b / risk_b) / (1 / risk_a + 1 / risk_b)" }
weights = { type = "weights", of = "net" }
```

`r` must cover the time between two decisions, here one day.

## Portfolio construction

These layers turn scores into weights while accounting for how symbols move together. They take their inputs by
name:

```toml
[layers]
returns = { type = "return", of = "bars.close", bars = 1 }
vol     = { type = "rolling_std", of = "returns", window = 20 }
var     = { type = "formula", of = "vol", value = "6 * vol * vol" }
factors = { type = "factors", of = "returns", window = 63, count = 5 }
score   = { type = "rolling_mean", of = "returns", window = 20 }

[layers.book]
type = "optimize"
of.score = "score"
of.variance = "var"
of.factors = "factors"
of.factor_aversion = 0.01
of.held = "account.weight"
of.cost = 0.0005
of.cap = 0.04
of.short_cap = 0.012
of.long = 1.0
of.short = 0.3
```

A named input is a layer, a field, a group, a value from memory or a number. Because limits such as `cap` and
`long` are inputs, they can differ by symbol or change with the market: use the name of a layer instead of the
number.

### Risk models

| Type | Inputs | Result | Settings |
|---|---|---|---|
| `covariance` | A list with one series of returns per symbol | Covariance matrix | `window`, `min_bars`, `decay`, `shrink`, `unit` |
| `factors` | A list with one series of returns per symbol | Loadings on the largest principal components of the standardized returns | `window`, `min_bars`, `count`, `skip` |
| `loadings` | A list of any values | The values as factor loadings, for example betas and sectors | |

These results have several values per symbol, so only the inputs named `risk` and `factors` accept them. The
pipe needs `gaps = "keep"`. A symbol with fewer than `min_bars` returns is left out. Other missing returns count
as the symbol's mean.

- `covariance` divides by the number of bars. `decay` weights recent bars more. `shrink` reduces all covariances by
  a share from 0 to 1, or uses the estimate of Ledoit and Wolf (2004) with `shrink = "ledoit_wolf"`.
  `unit = "correlation"` gives correlations instead.
- `factors` scales loadings so that their mean square is 1. `skip` leaves out the first components, for example to
  keep market exposure and remove the others.

`strata compile` and the dashboard show the variance of each symbol for a covariance, and the first loading for
factors.

### Building weights

| Type | Inputs | Result | Settings |
|---|---|---|---|
| `optimize` | See [Optimizer](#optimizer) | Weights | |
| `risk_parity` | `risk`, optional `budget` | Shares that contribute equal risk, or risk proportional to `budget` | |
| `hierarchical` | `risk` | Shares from hierarchical risk parity, dividing along the cluster tree | |
| `clusters` | `risk` | A cluster number per symbol, by hierarchical clustering | `corr`, `linkage` |
| `without_factors` | `values`, `factors` | The values with their exposure to the factors removed | |
| `portfolio_risk` | `weights`, `risk` | Standard deviation of the portfolio per bar. Missing if a symbol with a weight has no risk | |

`risk_parity` and `hierarchical` give shares that add up to 1. Use `capped` or `weights` to turn them into
weights.

`clusters` joins symbols while the correlation between clusters is at least `corr`. It uses average linkage, or
single linkage with `linkage = "single"`. With `capped`, it limits the total of each cluster:

```toml
risk    = { type = "covariance", of = "returns", window = 126, shrink = "ledoit_wolf" }
shares  = { type = "hierarchical", of = { risk = "risk" } }
cluster = { type = "clusters", of = { risk = "risk" }, corr = 0.6 }
book    = { type = "capped", of = "shares", cap = 0.1, by = "cluster", group_cap = 0.3 }
```

What a cluster loses goes to the others in proportion, up to `cap`. If the clusters could not hold the total,
the limit becomes an equal share for each. `by` accepts any other label as well, such as a sector.

### Optimizer

`optimize` finds the weights *w* that maximize

> score · w − ½ · risk_aversion · w′ risk w − ½ · factor_aversion · |factors′ w|² − ½ · Σ variance · w² − Σ cost · |w − held|

| Input | Description | Default |
|---|---|---|
| `score` | Expected return per symbol, in the same unit as the costs | Required |
| `short_score` | Expected return used for short positions. Low values are sold short first | `score` |
| `cap`, `short_cap` | Largest long and short weight | `cap` is required; `short_cap` is the same |
| `long`, `short` | Total of the long and of the short weights | 1 and 0 |
| `variance` | Penalty for each symbol's own squared weight | 0 |
| `risk`, `risk_aversion` | A covariance and its weight | None, 1 |
| `factors`, `factor_aversion` | Factor loadings and the penalty for exposure to them | None, 1 |
| `held`, `cost` | Current weights, and the cost of changing each | 0 |
| `can_long`, `can_short` | 0 for symbols that may not be held on that side | 1 |

- The totals are targets. If the caps do not allow them, the remainder stays in cash.
- A symbol without a score can only be held on the side for which it has one. One without a cap, variance, risk or loadings gets a weight of zero, even if it is held.
- If `long`, `short` or an aversion is missing, all weights are zero.
- A symbol is never long and short at the same time. If the best solution would hold it on both sides, it
  goes to the side where it is the larger part of the total, and the weights are computed again.
- With costs, small differences in the score do not cause trades. A separate `rebalance` layer is rarely needed.

Common methods are special cases:

| Method | Inputs |
|---|---|
| Minimum variance | `score = 0`, `risk` |
| Mean-variance | `score`, `risk`, `risk_aversion` |
| Maximum diversification | `score = 0`, a `risk` with `unit = "correlation"`; then divide the weights by the volatility and use `capped` |
| Market neutral | `long` and `short` equal, `factors` with a high `factor_aversion` |

### Target volatility

```toml
raw    = { type = "portfolio_risk", of = { weights = "book", risk = "risk" } }
scale  = { type = "formula", of = "raw", value = "min(1.5, 0.10 / (raw * sqrt(252)))" }
sized  = { type = "formula", of = ["book", "scale"], value = "book * scale" }
target = { type = "weights", of = "sized" }
```

## Blocks

A block is a set of layers that a recipe can use several times with different settings:

```toml
[blocks.trend]
needs = ["returns"]
defaults = { fast = 20, slow = 120 }
output = "score"

[blocks.trend.layers]
quick = { type = "rolling_mean", of = "$returns", window = "$fast" }
long  = { type = "rolling_mean", of = "$returns", window = "$slow" }
score = { type = "formula", of = ["quick", "long"], value = "quick - long" }

[layers]
returns = { type = "return", of = "bars.close", bars = 1 }
near    = { block = "trend", returns = "returns" }
far     = { block = "trend", returns = "returns", fast = 60, slow = 250 }
both    = { type = "formula", of = ["near", "far", "far.long"], value = "near + far - far.long" }
```

| Key | Description |
|---|---|
| `needs` | Settings that every use must give |
| `defaults` | Optional settings and their default values |
| `layers` | The layers. They can use pipes and groups of the recipe, and other blocks |
| `memory` | Values the block remembers. Each use has its own. See [Memory](#memory) |
| `output` | The layer that is available under the name of the use |

- `$name` stands for a setting. Settings can be numbers, names of inputs, lists or parts of a formula.
- A use has one entry in `[layers]`, with `block` instead of `type`. Its name gives the output, and `NAME.LAYER`
  any other layer of the block. The name cannot contain `-`.
- Names inside a block refer to its own layers first. Names given as settings always refer to the layers outside.

The compiler replaces each use with its layers. A compiled file contains only these layers, and they appear
under their full names, such as `far.long`, in the dashboard and in `strata.expand(recipe)`.

To share blocks between models, keep them in a separate file and merge them in Python:

```python
recipe = tomllib.loads(Path("model.toml").read_text())
recipe["blocks"] = tomllib.loads(Path("blocks.toml").read_text())
model = strata.build(recipe, universe=symbols, through="2024-06-28")
```

Blocks that a recipe does not use are ignored.

## Custom layers

If no combination of layers can express a calculation, a recipe can include your own code, compiled to
[WebAssembly](https://webassembly.org). It is stored in the `.sco` file like trained data, so the model stays a
single file that runs anywhere.

```toml
level = { type = "custom", of = ["bars.close", "noise"], history = 60, data = "kalman" }
```

```python
model = strata.build(
    recipe, universe=symbols, through="2024-06-28", data={"kalman": Path("kalman.wasm")}
)
```

The code exports its memory and two functions:

| Export | Description |
|---|---|
| `memory` | The memory of the module. Compilers export it by default |
| `alloc(bytes) -> address` | Returns room for the input |
| `run(input, symbols, bars, inputs) -> address` | Computes the result and returns its address |

All parameters are 32-bit integers.

- The input has one 64-bit float for each symbol, bar and input, in this order, with the oldest bar first. `bars` is
  `history`, which is 1 by default. Missing values are NaN. A symbol that sits out has only missing values.
- The result has one 64-bit float per symbol. NaN and infinity count as missing.
- If all inputs are series for the market, `symbols` is 1.

[`examples/custom-layer`](../examples/custom-layer/kalman.rs) is a complete example in Rust. Any language that compiles
to WebAssembly without imports works, such as C or Zig.

The code runs in an interpreter that gives it nothing but its input:

| Limit | |
|---|---|
| Access | No files, network, clock, random numbers or other programs. Code with imports is refused |
| State | None. Every decision starts anew. Save results with [memory](#memory) instead |
| Memory | 512 MB |
| Time | 10 billion steps, roughly 10 seconds. The decision then fails with an error |
| Size | 32 MB of code |

Prefer built-in layers where possible. They are checked when compiling, and `strata compile` can show what they do.

## Memory

By default, a decision depends only on the current inputs. `[memory]` saves the latest value of a layer, and
the next decision reads it as `memory.NAME`. Layers can depend on their own previous value this way.

```toml
[memory]
peak = { layer = "peak", per = "market", start = 0 }

[layers]
peak  = { type = "formula", of = ["account.equity", "memory.peak"], value = "max(account.equity, memory.peak)" }
fall  = { type = "formula", of = ["account.equity", "peak"], value = "1 - account.equity / peak" }
total = { type = "formula", of = "fall", value = "if(fall > 0.1, 0.5, 1)" }
```

| Key | Default | Description |
|---|---|---|
| `layer` | required | Layer to save |
| `per` | required | `"symbol"` or `"market"`, matching the layer |
| `start` | missing | Value before the first decision, and for symbols added by a later version |

`memory.NAME` is the value saved by the previous decision. Each earlier decision counts as one bar, so
layers with a window can look back over them. The compiler works out how many decisions to keep.

```toml
[memory]
ret = { layer = "ret", per = "market" }

[layers]
risk = { type = "rolling_std", of = "memory.ret", window = 21, min_bars = 10 }
```

A layer that combines memory with a pipe has only its latest value, because decisions and bars are different
series.

The harness stores the memory with the deployment. It survives restarts and carries over to new versions of
the model, matched by name and symbol. A decision that is skipped, rejected or halted leaves it unchanged.

### Common patterns

| Behavior | Recipe |
|---|---|
| Update every five sessions | `slow = if(now.sessions % 5 == 0 or missing(memory.slow), fast, memory.slow)` |
| Smooth over time | `smooth = 0.2 * raw + 0.8 * first(memory.smooth, raw)` |
| Ignore small changes | `used = if(abs(raw - memory.used) > 0.05, raw, memory.used)` |
| Different thresholds to enter and exit | `on = if(memory.on, score > 0.4, score > 0.6)` |
| Count decisions since an event | `since = if(event, 0, memory.since + 1)` |
| Trailing stop | `fall = if(memory.held, min((1 + memory.fall) * (1 + r) - 1, 0), 0)` and `hit = fall < -0.1`, where `r` is the return since the last decision |

The right-hand side is the `value` of a `formula` layer with the name on the left, which is also saved under
that name.

> [!IMPORTANT]
> Save returns, not prices. Price history is adjusted after a split or dividend, so a saved price can differ
> from the same day's price in later data.

## Trained data

| Layer | Python | Command line |
|---|---|---|
| `trees` | LightGBM booster, or its text dump | LightGBM text file |
| `network` | PyTorch module, or ONNX bytes | ONNX file |
| `linear` | `strata.linear(...)` | JSON file |
| `states` | `strata.states(...)` | JSON file |
| `custom` | Path to a `.wasm` file | `.wasm` file |

Tree models must be binary, ranking or regression models with numeric features. If the feature names
match the names in `of`, their order must match as well.

A linear model in JSON:

```json
{"features": ["r5"], "weights": [2.0], "offset": 0.1}
```

The optional keys are `mean`, `scale` and `sigmoid`.

A hidden Markov model with two states and one feature:

```json
{
  "features": ["volatility"],
  "means": [[0.1], [0.3]],
  "covariances": [[[0.01]], [[0.04]]],
  "transitions": [[0.98, 0.02], [0.05, 0.95]]
}
```

`covariances` has one matrix per state. `transitions` gives the probability of moving from one state (row) to
another (column) in one bar. The optional keys are `start`, the probabilities before the first bar, and `mean`
and `scale`, which are applied to the features first.

## Validation

The compiler rejects a recipe if:

- a layer refers to a pipe, field or layer that does not exist
- a pipe, field, group or saved value is declared but not used
- a layer receives an unsupported kind of input, such as per-market data where per-symbol data is
  required
- layers depend on each other in a cycle other than through `memory`

All problems are reported at once. The compiler also derives the execution order, the history required
from each pipe and the layers that depend on it. `strata show` prints this information.

## Python API

```python
import strata

model = strata.load("day.sco")
weights = model.run(
    {"bars": {"close": close, "volume": volume}, "quotes": {"bid": bid, "ask": ask}}
)
```

`run` returns a dictionary of symbol to weight. `layers` takes the same input and returns the latest
value of every layer.

For a model with [memory](#memory), `step` returns the weights and the memory to pass to the next call:

```python
memory = None
for pipes in days:
    weights, memory = model.step(pipes, memory)
```

- Arrays have the shape bars x symbols, in the order of `model.universe`, with the oldest bar first and
  NaN for missing values. A market pipe has one column.
- Layers that use sessions need a `"session"` array with one integer per bar, which changes when a new
  session starts.
- Symbols without the latest bar are excluded, unless the pipe sets `if_missing = "blank"`.
- Pass completed bars only. The caller is responsible for applying `decide`, `flat_from`, `max_age` and
  `if_missing`. The harness does this automatically.

## File structure

| Part | Contents |
|---|---|
| Header | Magic bytes, format version, length and SHA-256 checksum |
| Body (compressed) | Recipe, training date, symbols, execution plan and trained data |

The extension `.sco` stands for Strata compiled object. Compiled files from before this extension was introduced end in
`.strata`; rename them, or compile the model again.

The byte layout is documented in [`file.rs`](../compile/src/file.rs). Compilation is deterministic: the
same input produces the same bytes. All compiler checks are repeated when a file is loaded.

### Security

Loading a `.sco` file never runs native code. [Custom layers](#custom-layers) are interpreted, and can only
turn numbers into numbers. To see whether a file has any, use `strata show`.

A file is not encrypted: anyone with access to a file can read
the recipe with `strata show` and extract the trained parameters. Credentials, account details and
limits are configured in the deployment and are never stored in the file.
