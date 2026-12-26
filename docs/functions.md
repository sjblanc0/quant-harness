# Functions reference

The built-in functions of the [Strata language](language.md). `strata layers` lists them on the command line.

Inputs come first. A required setting can follow them without a name, and the others are given by name:

```python
rolling_mean(r1, 20)
rolling_std(r1, 20, min_bars=10)
rank(r1, among=liquid, by=sector)
```

Each input is one value per symbol or for the market, unless the description says otherwise. An argument with `=`
has a default. All functions except the [elementary](#elementary) ones also accept
[`width`](language.md#numeric-width).

## Elementary

These functions are evaluated for each symbol and bar, and can be used in any expression.

| Function | Result |
|---|---|
| `abs(x)`, `sign(x)` | Absolute value; -1, 0 or 1 |
| `exp(x)`, `log(x)`, `log1p(x)`, `sqrt(x)` | Exponential, natural logarithm of `x` and of `1 + x`, square root |
| `sin(x)`, `cos(x)`, `tanh(x)` | Trigonometric functions |
| `floor(x)`, `ceil(x)`, `round(x)` | Rounded down, up, and to the nearest whole number |
| `min(a, b, ...)`, `max(a, b, ...)`, `clip(x, low, high)` | Lowest, highest, and limited to a range |
| `normal_cdf(x)`, `normal_inverse(x)` | Normal distribution and its inverse |
| `missing(x)` | Whether the value is missing |
| `first(a, b, ...)` | The first value that is not missing |
| `mean(a, b, ...)`, `sum(a, b, ...)`, `count(a, b, ...)` | Of the values that are not missing |
| `float32(x)` | Rounded to 32 bits |

## Time series

These functions look back over bars. `within="session"` limits them to the current session.

| Function | Result |
|---|---|
| `change(x, bars, within=)` | Fractional change over a number of bars |
| `lag(x, bars, within=)` | Value a number of bars earlier |
| `rolling_sum`, `rolling_mean`, `rolling_std`, `rolling_median`, `rolling_max`, `rolling_min` | Statistic over a window: `rolling_mean(x, window, min_bars=, within=)` |
| `rolling_count(x, window, min_bars=, within=)` | Number of values in the window that are not missing |
| `rolling_quantile(x, window, share=, min_bars=, within=)` | Quantile of the window. `share` is required |
| `rolling_rank(x, window, min_bars=, within=)` | Percentile rank of the latest value in the window; the highest is 1 |
| `rolling_corr(x, y, window, min_bars=, within=)` | Correlation of the two inputs |
| `rolling_beta(x, y, window, min_bars=, within=)` | Regression slope of `x` on `y` |
| `rolling_residual(x, y, window, min_bars=, within=)` | Latest residual of that regression |
| `ewm_mean`, `ewm_std` | Exponentially weighted: `ewm_mean(x, window, decay=)`. `decay` is required |
| `wilder_mean(x, window, history=)` | Wilder's moving average, as used in RSI and ATR. `history` is required |
| `drawdown(x, window, min_bars=, within=)` | Drawdown from the highest level in the window, computed from returns |
| `distance(a, b, ..., window=, min_bars=, ridge=)` | Squared Mahalanobis distance of the latest values from the window before them. Measures how unusual they are together. `window` is required |
| `exposures(market, symbols, window=, usual=, min_bars=, ridge=)` | See [Hedge ratios](#hedge-ratios). `window` is required |

| Argument | Description |
|---|---|
| `bars` | Number of bars to look back |
| `window` | Number of bars in the window |
| `min_bars` | Minimum number of bars in the window. Default: `window` |
| `share` | Between 0 and 1 |
| `decay` | Weight of each bar relative to the next |
| `history` | Number of bars before the decision at which the average starts |
| `ridge` | Added to the diagonal of the covariance (`distance`) or of the regression (`exposures`). Default: 0 |

Values that are based on [`previous`](language.md#memory) have one bar per decision.

### Hedge ratios

`exposures` finds how much of each symbol best explains a market series, for example how a stock portfolio moves
with several ETFs. It is a regression without an intercept:

```python
etfs = group("SPY", "IWM")
own = market_mean(r1, among=not etfs)
beta = exposures(own, r1, among=etfs, usual=0.4 * etfs, window=63, min_bars=20, ridge=0.002)
hedge = -0.5 * clip(beta, 0, 1.2)
```

The first input is one series for the market, and the second has a series for each symbol. `usual` is the expected
value of each coefficient: `ridge` pulls the results towards it, and it is the result while fewer than `min_bars`
bars are available. Bars with a missing value are left out.

## Session

| Function | Result |
|---|---|
| `session_sum(x)` | Sum of a field since the open |
| `session_bar(x)` | Number of earlier bars in the session |
| `past_sessions_mean(x, sessions)` | Average of the means of the last completed sessions |

`session_sum` and `past_sessions_mean` take a field of a pipe, such as `bars.volume`.

## Quotes

| Function | Result |
|---|---|
| `spread_bps(pipe)` | Bid-ask spread in basis points, from a whole pipe with the fields `bid` and `ask` |

## Cross-sectional

These functions compare symbols at one time. All accept `among` and `by`. See [Groups](language.md#groups).

| Function | Result |
|---|---|
| `rank(x)` | Rank among symbols, scaled from -1 to 1 |
| `rank_share(x)` | Percentile rank among symbols; the highest is 1 |
| `place(x)` | Ordinal rank; the highest value is 1 |
| `zscore(x, limit=)` | Standard deviations from the mean of all symbols, at most `limit` in size |
| `normal_rank(x)` | Rank, transformed to a normal distribution (Blom) |
| `residual(x, a, b, ..., min_symbols=)` | Residual of the first input after a regression on the others, with an intercept. Missing with fewer than `min_symbols` |
| `market_mean`, `market_sum`, `market_std`, `market_max`, `market_min`, `market_count` | Statistic over all symbols: `market_mean(x)` |
| `market_quantile(x, share)` | Quantile over all symbols |
| `market_corr(x, y)` | Correlation of the two inputs over all symbols |

The `market_` functions give one value for the market, or one per symbol with `by`.

## Portfolio

| Function | Result |
|---|---|
| `long_short(x, fraction, min_symbols=)` | `Weights`. Long the top share of symbols and short the bottom. Holds nothing with fewer than `min_symbols` |
| `capped(x, cap=, total=, min_symbols=, group_cap=, by=)` | `Weights`. Proportional to the input, none above `cap`, which is required. `total` is 1 by default. Below `min_symbols`, the cap becomes an equal share |
| `weights(x)` | `Weights`. The input, with zero for missing values. Negative values are short positions |
| `rebalance(new, held, least)` | `Weights`. `new`, or `held` if no weight changes by `least` or more and no position is closed |
| `keep_top(score, held, enter, stay, min_enter=, min_stay=)` | Whether to hold each symbol. Symbols enter in the top share `enter`, and stay while in the top share `stay`. `min_enter` and `min_stay` are minimum numbers of symbols, regardless of the share |

All except `rebalance` accept `among`.

## Portfolio construction

These functions turn scores into weights while accounting for how symbols move together:

```python
var = 6 * rolling_std(r1, 20) ** 2
common = factors(r1, 63, count=5)
book = optimize(
    first(score, 0),
    0.04,
    short_cap=0.012,
    long=1.0,
    short=0.3,
    variance=var,
    factors=common,
    factor_aversion=0.01,
    held=account.weight,
    cost=0.0005,
)
```

Limits such as `cap` and `long` accept values as well as numbers, so they can differ by symbol or change with the
market. All functions accept `among`.

### Risk models

| Function | Result |
|---|---|
| `covariance(x, window, min_bars=, decay=, shrink=, unit=)` | `Risk`. Covariance matrix of the returns `x` |
| `factors(x, window, count=, min_bars=, skip=)` | `Factors`. Loadings on the largest principal components of the standardized returns `x`. `count` is required |
| `loadings(a, b, ...)` | `Factors`. The values as factor loadings, for example betas and sectors |

These results have several values per symbol, so only the arguments named `risk` and `factors` accept them. The
pipe needs `gaps="keep"`. A symbol with fewer than `min_bars` returns is left out. Other missing returns count
as the symbol's mean.

- `covariance` divides by the number of bars. `decay` weights recent bars more. `shrink` reduces all covariances by
  a share from 0 to 1, or uses the estimate of Ledoit and Wolf (2004) with `shrink="ledoit_wolf"`.
  `unit="correlation"` gives correlations instead.
- `factors` scales loadings so that their mean square is 1. `skip` leaves out the first components, for example to
  keep market exposure and remove the others.

The dashboard shows the variance of each symbol for a covariance, and the first loading for factors.

### Building weights

| Function | Result |
|---|---|
| `optimize(score, cap, ...)` | `Weights`. See [Optimizer](#optimizer) |
| `risk_parity(risk, budget=)` | Shares that contribute equal risk, or risk proportional to `budget` |
| `hierarchical(risk)` | Shares from hierarchical risk parity, dividing along the cluster tree |
| `clusters(risk, corr, linkage=)` | A cluster number per symbol, by hierarchical clustering |
| `without_factors(values, factors)` | The values with their exposure to the factors removed |
| `portfolio_risk(weights, risk)` | Standard deviation of the portfolio per bar. Missing if a symbol with a weight has no risk |

`risk_parity` and `hierarchical` give shares that add up to 1. Use `capped` or `weights` to turn them into
weights.

`clusters` joins symbols while the correlation between clusters is at least `corr`. It uses average linkage, or
single linkage with `linkage="single"`. With `capped`, it limits the total of each cluster:

```python
risk = covariance(r1, 126, shrink="ledoit_wolf")
shares = hierarchical(risk)
book = capped(first(shares, 0), cap=0.1, by=clusters(risk, 0.6), group_cap=0.3)
```

What a cluster loses goes to the others in proportion, up to `cap`. If the clusters could not hold the total,
the limit becomes an equal share for each. `by` accepts any other label as well, such as a sector.

### Optimizer

`optimize` finds the weights *w* that maximize

> score · w − ½ · risk_aversion · w′ risk w − ½ · factor_aversion · |factors′ w|² − ½ · Σ variance · w² − Σ cost · |w − held|

| Argument | Description | Default |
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
- With costs, small differences in the score do not cause trades. A separate `rebalance` is rarely needed.

Common methods are special cases:

| Method | Arguments |
|---|---|
| Minimum variance | `score=0`, `risk` |
| Mean-variance | `score`, `risk`, `risk_aversion` |
| Maximum diversification | `score=0`, a `risk` with `unit="correlation"`; then divide the weights by the volatility and use `capped` |
| Market neutral | `long` and `short` equal, `factors` with a high `factor_aversion` |

### Target volatility

```python
risk = covariance(r1, 63)
book = long_short(first(score, 0), 0.1)
scale = min(1.5, 0.10 / (portfolio_risk(book, risk) * sqrt(252)))
target = weights(book * scale)
```

## Custom layers

If no combination of functions can express a calculation, a model can include your own code, compiled to
[WebAssembly](https://webassembly.org). It is stored in the `.sco` file like a trained model, so the model stays a
single file that runs anywhere.

```python
# training.py
from pathlib import Path

kalman = Path(__file__).with_name("kalman.wasm")
```

```python
from training import kalman

level = kalman(bars.close, noise=0.1 * r1, history=60)
```

Inputs are passed in the order in which they are written. Their names have no effect.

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
| State | None. Every decision starts anew. Remember results with [`previous`](language.md#memory) instead |
| Memory | 512 MB |
| Time | 10 billion steps, roughly 10 seconds. The decision then fails with an error |
| Size | 32 MB of code |

Prefer built-in functions where possible. They are checked when compiling, and the dashboard shows their values.
