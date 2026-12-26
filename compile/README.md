# strata-compile

Compiler and runtime for [Strata](../docs/language.md), a language for layered trading models.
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
strata compile ../examples/scripts/trend.strata
strata show trend.sco
```

From Python:

```python
from pathlib import Path

import strata

model = strata.build(Path("../examples/scripts/trend.strata"))
model.save("trend.sco")
```

`cargo run -- compile ...` runs the stand-alone compiler `stratac`. It does not run Python modules that a script
imports, and needs `--data` for trained models.

## Documentation

- [Compiling models](../docs/compiling-models.md)
- [Language reference](../docs/language.md)
- [Functions reference](../docs/functions.md)
- [Strata format](../docs/strata-format.md)
- [Contributing](../CONTRIBUTING.md)

## Project layout

| Path | Contents |
|---|---|
| `src/` | Compiler, runtime and command-line tool |
| `python/` | Python bindings, built with maturin |
| `tests/` | Integration tests and test data |
