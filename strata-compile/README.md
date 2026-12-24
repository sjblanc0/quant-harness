# Strata

> **Status: a draft specification.** Nothing here is implemented yet, and it may still change.

Strata is a file format for trading models, made of **pipes** that bring data in and **layers** that
turn it into target weights. A compiler checks a recipe and writes one binary `.strata` file. The
harness runs that file without the project that trained it.

```
feeds (deployment)      pipes            layers                      output
alpaca bars      ──>  bars    ──> return, rank ─┐
alpaca quotes    ──>  quotes  ──> spread ───────┴─> trees ─> book ─> target weights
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
volume = { type = "log", of = "bars.volume" }
rank5  = { type = "rank", of = "r5" }
spread = { type = "spread_bps", of = "quotes" }
value  = { type = "ratio", of = ["fundamentals.book_value", "bars.close"] }
score  = { type = "trees", of = ["r5", "r30", "volume", "rank5", "spread", "value"], data = "trees" }
book   = { type = "long_short", of = "score", fraction = 0.2 }

[output]
weights = "book"
```

From these references the compiler works out, and writes into the file:

- **which layers each pipe feeds**, so a missing input can be traced to what it affects;
- **how much history each pipe needs**: here 31 bars of `bars.close`, because of `r30`;
- **the order to run the layers in.**

It refuses a recipe in which a layer uses a pipe or field that is not declared, a pipe or field is
declared but never used, a layer gets the wrong kind of input (per symbol where it needs per
market), or layers depend on each other in a circle.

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
| Header | magic bytes, format version, length of the description |
| Description | JSON: name, last training day, symbols, schedule, pipes, layers, output |
| Data | trees, coefficients and other trained numbers, as aligned raw binary |
| Samples | a few saved inputs with the weights they must produce |
| Checksums | SHA-256 of every part |

A `.strata` file holds no executable code, and it is not encrypted: whoever has it can read the
recipe.
