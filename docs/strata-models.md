# Run a model trained in another project

Your research project exports each trained model as one `.strata` file. It holds everything the model
needs to run: its inputs, layers, trained numbers, symbols and schedule. The harness runs it on fresh
data without any of the research code.

```
research project                        harness
training ──> models/day-1/2024-06-28.strata ──> runs on its feeds ──> target weights ──> orders
```

The harness always runs the model. It does not trade lists of weights decided elsewhere.

You need the `strata` package, which is built with [Rust](https://rustup.rs):

```sh
pip install "strata-harness[strata] @ git+https://github.com/sjblanc0/strata-harness#subdirectory=harness"
```

## 1. Export each trained version

[Compile a model](compile-a-model.md) shows how, from training to a saved file. If the newest version
is all you need, [install it](installing.md#install-a-model) and skip to the next step. To backtest
across refits, keep a folder with every version, each named after the last day of data it was trained
on:

```
my-desk/models/day-1/
  2024-05-31.strata
  2024-06-28.strata      the newest one takes charge
```

## 2. Deploy the folder

```toml
# deployments/day-1.toml
model = "models/day-1"      # symbols and schedule come from the model

[data]                      # prices the portfolio is traded and valued at
use = "alpaca"
freq = "1m"

[feeds.quotes]              # one for each pipe that [data] cannot serve
use = "alpaca-quotes"

[refit]                     # optional; these are the defaults
at = "open-45m"             # when to look for a new version each day
keep = 5
```

A pipe without a feed reads from `[data]` if that has its fields. Anything else needs a
[feed](your-own-feed.md). A new deployment whose feeds do not fit its newest model does not start, and the
message says which layers are affected.

`model` can also be a single `.strata` file, or just the name of an
[installed model](installing.md#install-a-model).

Then use it like any other deployment: `strata backtest day-1`, `strata up`. To see what a file
holds, run `strata show models/day-1`.

To see why it traded, use [`strata replay`](operating.md#why-did-it-trade-that).

## When data is late

Each pipe in the recipe says what to do with `if_missing`. "Missing" means that the bar that just
ended has not arrived or, for irregular data, that there is no value younger than `max_age`.

| `if_missing` | Some symbols are missing | All symbols are missing |
|---|---|---|
| `wait` (default) | goes ahead without them | waits up to `grace`, then does not trade |
| `skip_symbol` | goes ahead without them | does not trade |
| `skip_decision` | does not trade | does not trade |
| `blank` | the layers get a missing value | the layers get missing values |

- **Does not trade** leaves the portfolio as it is. `strata log` says why.
- **Goes ahead without them** gives those symbols no weight, so a position in one of them is closed.
  Use `skip_decision` if a gap in one symbol should not cause trades.
- A backtest cannot wait: where live trading would, it does not trade.

## New versions

Copy a new file into the folder and it takes charge at the next look. Everything in
[refitting.md](refitting.md) applies: `keep` older versions stay, and `strata versions`, `rollback` and
`refit` work.

- **A version that is damaged or does not fit the feeds** is refused, and the current model stays,
  also when you restart the daemon. Only a first start, with no model in charge yet, stops with an
  error.
- **Nothing new in the folder** changes nothing, so a rollback stands until a newer file arrives.
- **A new schedule** in the recipe takes effect with the version that brings it, also on a rollback.
- **New symbols** need a restart. Until then, a version that trades them is refused.
- **In a backtest** each day gets the newest version trained only on days before it. Export older
  versions too if you want to backtest further back.
