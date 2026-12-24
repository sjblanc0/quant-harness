# Strata

> **Status: the compiler and the file format work. Running a model does not yet**, so nothing here
> can trade. Parts marked *planned* are not implemented, and the format may still change.

Strata is a file format for trading models, made of **pipes** that bring data in and **layers** that
turn it into target weights. A compiler checks a recipe and writes one binary `.strata` file. The
harness runs that file without the project that trained it.

```
feeds (deployment)      pipes            layers                      output
alpaca bars      ──>  bars    ──> return, rank ─┐
alpaca quotes    ──>  quotes  ──> spread ───────┴─> trees ─> book ─> target weights
```

## Try it

You need [Rust](https://rustup.rs). From this folder:

```sh
cargo install --path .
printf 'AAA BBB CCC' > symbols.txt
strata build tests/data/day.toml --data trees=tests/data/trees.txt \
  --universe symbols.txt --through 2024-06-28 --out day.strata
strata show day.strata      # checks the file, then describes it; --json for everything
strata layers               # the layer types a recipe can use
```

A recipe is a TOML file. It starts with a name and when to decide, followed by the pipes and layers
described below:

```toml
name = "day-1"
decide = "every 30m from open+6m to close-10m"      # or "daily at close+5m"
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
max_age = "2m"
if_missing = "skip_symbol"

[pipes.fundamentals]
fields = ["book_value"]
per = "symbol"
every = "irregular"         # arrives when it arrives; the newest known value is used
max_age = "120D"
if_missing = "blank"
```

| `if_missing` | When a value is absent, or older than `max_age` |
|---|---|
| `wait` (default) | hold the decision until it arrives, up to the deployment's `grace` |
| `skip_symbol` | decide without that symbol, and keep its current position |
| `skip_decision` | leave the whole portfolio alone |
| `blank` | pass a missing value on, for layers that accept one |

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
| `return` | change over a number of bars, as a fraction | `bars` |
| `log`, `log1p` | logarithm of the value, or of 1 + the value | |
| `ratio` | the first input divided by the second | |
| `spread_bps` | bid-ask spread, from a pipe with `bid` and `ask` | |
| `rolling_mean`, `rolling_std` | over the newest bars | `window` |
| `rank` | place among the symbols, from -1 to 1 | |
| `market_mean` | mean over the symbols | |
| `trees` | prediction of LightGBM trees; several models are averaged | `data` |
| `long_short` | weights: long the top share of symbols, short the bottom | `fraction` |

More types come with the runner. Trees may be binary, ranking or plain regression models with
numeric features. If their feature names are the names in `of`, the order has to match too.

From these references the compiler works out, and writes into the file:

- **which layers each pipe feeds**, so a missing input can be traced to what it affects;
- **how much history each pipe needs**: here 31 bars of `bars.close`, because of `r30`;
- **the order to run the layers in.**

It refuses a recipe in which a layer uses a pipe or field that is not declared, a pipe or field is
declared but never used, a layer gets the wrong kind of input (per symbol where it needs per
market), or layers depend on each other in a circle. It reports every mistake it finds, not only the first.

Pipes may run at different speeds. At each decision, a layer sees the newest value of every pipe
that was *known* by then.

## Feeds: where the data comes from (*planned*)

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

Before it starts, the harness compares every pipe with its feed: is there one, does it have the
fields, is it at least as frequent, does it reach far enough back? If not, the deployment does not
start, and the message names the pipe and the layers that need it.

A feed returns rows of `symbol` (empty for `per = "market"`), `time` (what the value describes),
`known_at` (when it could first have been used) and the fields. It answers for the past and for now
in the same shape, so a backtest and live trading run the same model on the same kind of data.

Several pipes can share one connector, and several deployments can share one feed.

## What stays in the deployment

Keys, account details, position and loss limits, and order handling. They are never in a `.strata`
file, so a bad export cannot loosen its own limits.

## The file

| Part | |
|---|---|
| Header | magic bytes, format version, length and SHA-256 of the description |
| Description | JSON: recipe, last training day, symbols, what the compiler worked out, and the place and SHA-256 of all data |
| Data | trained numbers, as raw binary |
| Samples (*planned*) | a few saved inputs with the weights they must produce |

The exact layout is at the top of [`src/file.rs`](src/file.rs). The same model always gives the same
bytes, and no byte can change without the file being refused. Reading a file repeats every check the
compiler made, so a file that could not have been compiled cannot be loaded either.

A `.strata` file holds no executable code, and it is not encrypted: whoever has it can read the
recipe.
