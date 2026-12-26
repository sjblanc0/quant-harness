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

CI runs these on Linux and macOS. It also builds with the oldest supported version of Rust, follows the installation and
quick start of the README, and checks the workflows. Dependencies are checked for known vulnerabilities every week.

Code blocks in several documentation pages are executed by the test suite. Run the tests after
editing the documentation.

## Adding a layer type

1. Declare the layer and its settings in [`compile/src/layers.rs`](compile/src/layers.rs).
2. Implement it in [`compile/src/run.rs`](compile/src/run.rs).
3. Add tests with hand-computed values to [`compile/tests/run.rs`](compile/tests/run.rs).
4. Document it in [`docs/functions.md`](docs/functions.md). Scripts and `strata stubs` know it from its declaration.

## Pull requests

- Open a pull request against `main`. Direct pushes are not accepted.
- Keep each pull request to one change, and include tests for new behavior.
- Do not commit trained models, private strategies, market data or credentials.

## License

By contributing, you agree that your contributions are licensed under the
[GNU General Public License v3.0 or later](LICENSE).
