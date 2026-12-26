# Contributing

## Development setup

You need Python 3.11 or later, [uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs) 1.91 or
later.

```sh
git clone https://github.com/sjblanc0/strata-harness
cd strata-harness/harness
uv sync
```

`uv sync` builds the Strata compiler from `../compile/python`. The first build takes several minutes.

## Running the checks

Python, from `harness/`:

```sh
uv run pytest
uv run ruff check --config pyproject.toml . ../examples ../docs
uv run ruff format --config pyproject.toml . ../examples ../docs ../compile
```

Rust, from `compile/`:

```sh
cargo test
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all
```

Python bindings, from `compile/python/`:

```sh
uv sync
uv run pytest
```

Tests that need PyTorch or LightGBM are skipped if those packages are not installed. CI runs all of
them.

Code blocks in several documentation pages are executed by the test suite. Run the tests after
editing the documentation.

## Reference models

[`compile/tests/models`](compile/tests/models) contains a set of scripts that together use every function and
every kind of trained model. Each has its compiled `.sco` file, and a `.json` file with the contents of
that file, inputs, and the expected value of every layer. The tests check that:

- each script compiles to exactly the committed bytes
- the compiled file produces the expected values in Rust and in Python
- the harness, with the same inputs delivered by feeds, produces the same weights

If a change is meant to affect these files, regenerate them and review the differences:

```sh
UPDATE_MODELS=1 cargo test --test reference
```

## Adding a layer type

1. Declare the layer and its settings in [`compile/src/layers.rs`](compile/src/layers.rs).
2. Implement it in [`compile/src/run.rs`](compile/src/run.rs).
3. Add tests with hand-computed values to [`compile/tests/run.rs`](compile/tests/run.rs).
4. Use it in one of the [reference models](#reference-models), and regenerate them.
5. Document it in [`docs/functions.md`](docs/functions.md). Scripts and `strata stubs` know it from its declaration.

## Pull requests

- Open a pull request against `main`. Direct pushes are not accepted.
- Keep each pull request to one change, and include tests for new behavior.
- Other than the reference models, do not commit trained models, private strategies, market data or credentials.

## License

By contributing, you agree that your contributions are licensed under the
[GNU General Public License v3.0 or later](LICENSE).
