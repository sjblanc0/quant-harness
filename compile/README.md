# strata-compile

Compiler and runtime for [Strata](../docs/strata-format.md), a binary format for layered trading models.
Written in Rust, with Python bindings.

## Installation

Python package, which requires [Rust](https://rustup.rs) to build:

```sh
pip install "strata-compile @ git+https://github.com/sjblanc0/strata-harness#subdirectory=compile/python"
```

Standalone command-line tool, from this directory:

```sh
cargo install --path .
```

This installs `stratac`, which provides the `compile`, `show` and `layers` commands. The
[`strata`](../docs/cli.md) command of the harness includes the same commands.

## Usage

From Python:

```python
import strata

model = strata.build(recipe, universe=symbols, through="2024-06-28", data={"trees": booster})
model.save("day-1.strata")
```

From the command line:

```sh
printf 'AAA BBB CCC' > symbols.txt
stratac compile tests/data/day.toml --data trees=tests/data/trees.txt \
  --universe symbols.txt --through 2024-06-28 --out day-1.strata
stratac show day-1.strata
```

## Documentation

- [Compiling models](../docs/compiling-models.md)
- [Strata format reference](../docs/strata-format.md)
- [Contributing](../CONTRIBUTING.md)

## Project layout

| Path | Contents |
|---|---|
| `src/` | Compiler, runtime and command-line tool |
| `python/` | Python bindings, built with maturin |
| `tests/` | Integration tests and test data |
