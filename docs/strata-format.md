# Strata format

A `.sco` file (Strata compiled object) is a complete trading model: its inputs, calculations, trained
parameters, symbols and schedule. The harness runs it without the project that made it.

```
feeds                   pipes         layers                          output
alpaca bars      ──>    bars    ──>   change, rank ─┐
alpaca quotes    ──>    quotes  ──>   spread ───────┴─> trees ─> book ─> target weights
```

Models are written in the [Strata language](language.md). For a tutorial, see
[Compiling models](compiling-models.md).

## Trained data

A layer with trained data is made from one of these:

| Layer | Python | Command line |
|---|---|---|
| `trees` | LightGBM booster, or its text dump | LightGBM text file |
| `network` | PyTorch module, or ONNX bytes | ONNX file |
| `linear` | `strata.linear(...)` | JSON file |
| `states` | `strata.states(...)` | JSON file |
| `custom` | Path to a `.wasm` file | `.wasm` file |

Tree models must be binary, ranking or regression models with numeric features. If the feature names
match the names of the inputs, their order must match as well.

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

The compiler rejects a model if:

- a name is not defined, or a pipe has no such field
- a pipe, field, group or value is declared but not used
- a value is of the wrong [kind](language.md#kinds-of-values), such as one value for the market where symbols are compared
- a calculation needs more history than its inputs have

All problems are reported at once, with their place in the script. The compiler also derives the execution
order, the history required from each pipe and the layers that depend on it. `strata show` prints this information.

## Recipes

The compiler translates a script into a recipe: pipes, layers and an output. It is part of the compiled file, and
`strata show --json` prints it. To generate a model in Python, for example one with a layer for each of many
settings, build the recipe as a dictionary:

```python
import strata

recipe = {
    "name": "day-1",
    "decide": "daily at close+5m",
    "pipes": {"bars": {"fields": ["close"], "per": "symbol", "every": "1D"}},
    "layers": {
        **{
            f"r{bars}": {"type": "return", "of": "bars.close", "bars": bars} for bars in (5, 20, 60)
        },
        "score": {
            "type": "formula",
            "of": ["r5", "r20", "r60"],
            "value": "r5 + r20 + r60",
        },
        "book": {"type": "long_short", "of": "score", "fraction": 0.25},
    },
    "output": {"weights": "book"},
}
model = strata.build(recipe, universe=["AAA", "BBB", "CCC", "DDD"], through="2024-06-28")
```

| Key | Description |
|---|---|
| `name`, `decide`, `flat_from` | As in [`model(...)`](language.md#structure-of-a-script) |
| `pipes` | By name: `fields` and the arguments of [`pipe(...)`](language.md#pipes). `from` is `"portfolio"` or `"clock"` for the [account and the clock](language.md#account-and-clock) |
| `layers` | By name: `type`, `of` for the inputs, and the arguments of the [function](functions.md) |
| `groups` | By name: a list of symbols, or `{"except": NAME}`. Used as `group.NAME` |
| `memory` | By name: the `layer` to remember, `per`, and `start`. Used as `memory.NAME` |
| `output.weights` | The layer with the target weights |

These layer types differ from the language:

| Type | In a script |
|---|---|
| `return` | `change(x, bars)` |
| `formula` | An expression. `value` holds its text, with `^` for `**` and `if(condition, a, b)` |
| `ratio`, `difference`, `fill` | `a / b`, `a - b`, `first(x, value)` |
| `trees`, `linear`, `network`, `states`, `custom` | A trained model that is called. `data` names it, or lists several to average. `features` lists the names used in training, if they differ from the inputs |

Inputs of the functions under [Portfolio construction](functions.md#portfolio-construction) are given by name:
`"of": {"score": "score", "cap": 0.04}`.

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

For a model with [memory](language.md#memory), `step` returns the weights and the memory to pass to the next call:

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

Loading a `.sco` file never runs native code. [Custom layers](functions.md#custom-layers) are interpreted, and can only
turn numbers into numbers. To see whether a file has any, use `strata show`.

A file is not encrypted: anyone with access to a file can read
the recipe with `strata show` and extract the trained parameters. Credentials, account details and
limits are configured in the deployment and are never stored in the file.
