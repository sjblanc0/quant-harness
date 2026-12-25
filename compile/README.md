# strata-compile

Compiler and runtime for [Strata](../docs/strata-format.md), a binary format for layered trading models.
Written in Rust, with Python bindings.

## Installation

The compiler is part of the `strata` command. From the root of the repository:

```sh
uv tool install ./harness --with ./compile/python
```

To use it only as a Python library:

```sh
pip install "strata-compile @ git+https://github.com/sjblanc0/strata-harness#subdirectory=compile/python"
```

Both require [Rust](https://rustup.rs) at install time.

## Usage

From the command line, in this directory:

```sh
printf 'AAA BBB CCC' > symbols.txt
strata compile tests/data/day.toml --data trees=tests/data/trees.txt \
  --universe symbols.txt --through 2024-06-28 --out day-1.strata
strata show day-1.strata
```

From Python:

```python
import strata

model = strata.build(recipe, universe=symbols, through="2024-06-28", data={"trees": booster})
model.save("day-1.strata")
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
