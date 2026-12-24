# Strata

> **Status: works from recipe to paper trading, but is young.** It has only been tested on made-up
> prices, and the format may still change. Parts marked *planned* are not implemented.

Strata is a file format for trading models, made of **pipes** that bring data in and **layers** that
turn it into target weights. A compiler checks a recipe and writes one binary `.strata` file. The
harness runs that file without the project that trained it.

```
feeds (deployment)      pipes            layers                      output
alpaca bars      ──>  bars    ──> return, rank ─┐
alpaca quotes    ──>  quotes  ──> spread ───────┴─> trees ─> book ─> target weights
```

## Compile a model

From Python, where you train. You need [Rust](https://rustup.rs) to install it:

```sh
pip install "strata-compile @ git+https://github.com/sjblanc0/strata-harness#subdirectory=compile/python"
```

```python
import strata

model = strata.build(recipe, universe=symbols, through="2024-06-28", data={"trees": booster})
model.save(f"models/day-1/{model.through}.strata")
```

`data` takes trained LightGBM models and PyTorch modules as they are.
**[Compile a model](../docs/compile-a-model.md)** goes through it step by step.

There is also a command line, for looking inside files and for trainers in other languages. It is
part of [the `strata` command](../docs/installing.md):

```sh
printf 'AAA BBB CCC' > symbols.txt
strata compile tests/data/day.toml --data trees=tests/data/trees.txt \
  --universe symbols.txt --through 2024-06-28 --out day.strata
strata show day.strata      # checks the file, then describes it; --json for everything
strata layers               # the layer types a recipe can use
```

Without the harness, or without Python, `cargo install --path .` in this folder gives the same three
as `stratac compile`, `stratac show` and `stratac layers`.

`--data` takes LightGBM's text format, an ONNX network, or a linear model as JSON:
`{"features": ["r5"], "weights": [2.0], "offset": 0.1}`, optionally with `mean`, `scale` and
`"sigmoid": true`.

## The recipe

It starts with a name and when to decide, followed by the pipes and layers described below. It is
shown here as TOML; in Python it can also be a dictionary with the same names:

```toml
name = "day-1"
decide = "every 30m from open+6m to close-10m"      # or "daily at close+5m",
                                                    # or "every 5 sessions at close+5m"
flat_from = "close-30m"                             # optional: hold nothing from then on
```

## Pipes: what the model needs

A pipe is a named input. It says what the data must look like and what to do when it is late. It
never says where the data comes from.

```toml
[pipes.bars]
fields = ["close", "volume"]
per = "symbol"              # or "market": one series shared by every symbol, such as an index
every = "1m"

[pipes.quotes]
fields = ["bid", "ask"]
per = "symbol"
every = "1m"
if_missing = "skip_symbol"

[pipes.fundamentals]
fields = ["book_value"]
per = "symbol"
every = "irregular"         # arrives when it arrives; the newest known value is used
max_age = "200D"
if_missing = "blank"
```

`max_age` is for irregular pipes, and counts from the moment a value describes, not from when it came
in. A regular pipe only ever uses the bar that just ended.

| `if_missing` | When the newest value is missing |
|---|---|
| `wait` (default) | if no symbol has it, hold the decision until it arrives, up to the deployment's `grace` |
| `skip_symbol` | decide without the symbols that lack it |
| `skip_decision` | leave the whole portfolio alone if any symbol lacks it |
| `blank` | pass a missing value on, for layers that accept one |

### Daily data with gaps

Normally a day without a value is not one of a symbol's bars: looking 5 bars back passes over it.
With `gaps = "keep"` every row counts for every symbol, and values may be missing in between, as in
a table of days by symbols. Only then can other layers look back over layers that compare symbols,
such as the volatility of a market average.

### What the model holds

A pipe with `from = "portfolio"` gives the weights held now. It needs no feed: whoever runs the
model fills it, zero for what is not held.

```toml
[pipes.held]
fields = ["weight"]
per = "symbol"
every = "irregular"
from = "portfolio"
```

A model can then keep what it has until it drops out of a wider band, or leave small changes alone.
It remembers nothing else between decisions, so a restart changes nothing.

[What the harness does](../docs/strata-models.md#when-data-is-late) in each case is described with it.

## Layers: where the pipes are consumed

A layer names its inputs in `of`: a pipe's field, a whole pipe, or another layer.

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

| Type | Gives | Settings |
|---|---|---|
| `return` | change over a number of bars, as a fraction | `bars`, `within` |
| `log`, `log1p` | logarithm of the value, or of 1 + the value | |
| `ratio`, `difference` | the first input divided by the second, or minus it | |
| `formula` | [arithmetic](#formulas) on its inputs | `value` |
| `lag` | the value some bars ago | `bars`, `within` |
| `fill` | the value, or `value` where it is missing | `value` |
| `spread_bps` | bid-ask spread, from a pipe with `bid` and `ask` | |
| `rolling_sum`, `rolling_mean`, `rolling_std`, `rolling_median`, `rolling_max`, `rolling_min` | over the newest bars | `window`, `min_bars`, `within` |
| `rolling_beta`, `rolling_residual` | slope of the first input on the second, and what that line leaves of the newest value | `window`, `min_bars`, `within` |
| `ewm_std` | standard deviation in which each older bar weighs `decay` times as much | `window`, `decay` |
| `wilder_mean` | Wilder's average, as in RSI and ATR, started `history` bars ago | `window`, `history` |
| `drawdown` | fall from the highest level in the window, from returns | `window`, `min_bars`, `within` |
| `session_sum` | sum of a pipe's field since the session opened | |
| `session_bar` | number of bars before this one in the session | |
| `past_sessions_mean` | mean of a field in each of the last finished sessions, averaged | `sessions` |
| `rank` | place among the symbols, from -1 to 1 | |
| `rank_share` | place among the symbols with a value, as a share: 1 is the highest | |
| `place` | 1 for the highest value, 2 for the next, and so on | |
| `market_mean`, `market_sum`, `market_std` | over the symbols | |
| `market_quantile` | the value that a share of the symbols are below | `share` |
| `trees` | prediction of LightGBM trees; several models are averaged | `data` |
| `linear` | weighted sum, optionally as a probability; several models are averaged | `data` |
| `network` | output of a neural network; several are averaged | `data`, `history`, `symbols` |
| `long_short` | weights: long the top share of symbols, short the bottom | `fraction`, `min_symbols` |
| `keep_top` | 1 for each symbol to hold, else 0. Takes the score, the weights held, and the shares of symbols that may enter and stay | `min_enter`, `min_stay` |
| `capped` | weights in proportion to the values, none above the cap. An optional second input is what they add up to, instead of 1 | `cap`, `min_symbols` |
| `rebalance` | the first weights, or the second (those held) while no change reaches `least` and nothing is sold out | `least` |

- Every layer also has [`width`](#number-width).
- `within = "session"` keeps a layer from looking back past the session's open.
- `min_bars` lets a window start with fewer bars than `window`, which is otherwise the least.
- `history` is the number of bars a network sees, the newest included. All of its inputs must then
  come from the same pipe. `symbols = "together"` shows it all symbols at once.
  [More on networks](../docs/compile-a-model.md#pytorch-networks).
- `min_symbols` holds nothing when fewer symbols have a score. In `capped`, fewer symbols than that
  get a cap of one divided by their number instead.
- `min_enter` and `min_stay` are the least numbers of places, however small the share is.

### Formulas

```toml
spread = { type = "formula", of = ["bars.high", "bars.low"], value = "log(bars.high / bars.low) ^ 2" }
liquid = { type = "formula", of = ["score", "volume"], value = "if(volume >= 1e6, score, nan)" }
```

A formula uses every input in `of`, by name, for one symbol and one bar at a time. It has
`+ - * / ^`, `< <= > >= == !=`, `and`, `or`, `not`, `nan`, and the functions `abs`, `exp`, `log`,
`log1p`, `sqrt`, `floor`, `min`, `max`, `missing(x)` and `if(condition, then, else)`. Comparing with
a missing value is false; anything else with one is missing.

### Number width

Layers calculate in 64 bits. `width = 32` rounds a layer's results to 32 bits, which matters if the
research code stored them that way: two values that are equal in 32 bits share a rank, and in 64
bits they may not. The recipe can say it for each layer, or you choose when compiling:

```python
strata.build(..., width=32)  # every layer whose recipe does not say
strata.build(..., width={"momentum": 32})  # these layers, whatever the recipe says
```

On the command line that is `--width 32` and `--width momentum=32`. The file records the choice.

Trees may be binary, ranking or plain regression models with
numeric features. If their feature names are the names in `of`, the order has to match too.

From these references the compiler works out, and writes into the file:

- **which layers each pipe feeds**, so a missing input can be traced to what it affects;
- **how much history each pipe needs**: here 31 bars of `bars`, because of `r30`;
- **the order to run the layers in.**

It refuses a recipe in which a layer uses a pipe or field that is not declared, a pipe or field is
declared but never used, a layer gets the wrong kind of input (per symbol where it needs per
market), or layers depend on each other in a circle. It reports every mistake it finds, not only the first.

Pipes may run at different speeds. At each decision, a layer sees the newest value of every pipe
that was *known* by then.

## Feeds: where the data comes from

The deployment connects one feed to each pipe, by name:

```toml
model = "models/alpha-1"

[feeds.bars]
use = "alpaca"

[feeds.quotes]
use = "alpaca-quotes"

[feeds.fundamentals]
use = "my_feeds:Filings"            # your own connector
fields = { book_value = "bvps" }    # the feed's name for the field, if it differs
```

The harness compares every pipe with its feed: is there one, does it have the fields, is it per
symbol or for the market as the pipe asks, and does it have bars of the same length? If not, the
message names the pipe and the layers that need it. A feed that does not reach back far enough is
refused as soon as it is read.

A model sees only what was known at the time of a decision, in a backtest as in live trading. If the
newest bar has not arrived, its values are missing: an older bar never takes its place.

[Write a feed](../docs/your-own-feed.md) shows how to plug in your own data, and
[Extending the harness](../docs/extending.md#a-feed) lists the built-in feeds.

## Running a model

To trade a model, [deploy it](../docs/strata-models.md). To run one yourself:

```python
import strata

model = strata.load("day.strata")
weights = model.run(
    {"bars": {"close": close, "volume": volume}, "quotes": {"bid": bid, "ask": ask}}
)
```

`run` returns `{symbol: weight}`. Arrays are bars x symbols, in the order of `model.universe`, with
the oldest bar first and NaN where there is nothing; a pipe for the market has one column. If a layer
works by session, add `"session"` to the pipe: one whole number for each bar, which changes when a
new session starts. `model.layers(...)` takes the same input and returns the newest value of every
layer, to see how a decision came about.

- A symbol's **bars** are the ones in which every field of the pipe has a value. A minute without a
  trade is not a bar, and "5 bars back" does not count it.
- A symbol without the newest bar of a regular pipe **sits out**: it is not ranked and gets no
  weight. With `if_missing = "blank"` it takes part.
- The caller gives the model finished bars only, and applies `decide`, `flat_from`, `max_age` and
  `if_missing`. [The harness](../docs/strata-models.md) does that for you.

## What stays in the deployment

Keys, account details, position and loss limits, and order handling. They are never in a `.strata`
file, so a bad export cannot loosen its own limits.

## The file

The file is binary. Opened in an editor it shows nothing readable; `strata show` describes it.

| Part | |
|---|---|
| Header | magic bytes, format version, length, and SHA-256 of the contents |
| Contents, compressed | the recipe, last training day, symbols and what the compiler worked out, then the trained numbers |
| Samples (*planned*) | a few saved inputs with the weights they must produce |

The exact layout is at the top of [`src/file.rs`](src/file.rs). The same model always gives the same
bytes, and no byte can change without the file being refused. Reading a file repeats every check the
compiler made, so a file that could not have been compiled cannot be loaded either.

A `.strata` file holds no executable code, and it is not encrypted: whoever has it can get
the recipe out with `strata show`, and the trained numbers with some effort. Keep files of private models private.
