"""Every test runs twice: on recipes as they are, and on the same models written as scripts."""

import json
from pathlib import Path

import pytest
import strata
from scripts import CannotWrite, check_calls, script, stubs

ONLY_ONCE = ("test_syntax", "test_language", "test_imports", "test_reference")


def pytest_generate_tests(metafunc):
    once = metafunc.module.__name__.rpartition(".")[2] in ONLY_ONCE
    ways = ["as it is"] if once else ["recipe", "script"]
    metafunc.parametrize("written_as", ways, indirect=True)


@pytest.fixture(autouse=True)
def written_as(request, monkeypatch, tmp_path_factory):
    if request.param != "script":
        return
    build, declared = strata.build, stubs()

    def translated(recipe, **how):
        model = build(recipe, **how)  # what is wrong with a recipe is a matter for the recipe
        if isinstance(recipe, Path):
            return model
        try:
            text = script(model)
        except CannotWrite:
            return model
        check_calls(text, declared)
        path = tmp_path_factory.mktemp("script") / "model.strata"
        path.write_text(text)
        try:
            found = build(path, data=how.get("data"))
        except ValueError as problem:
            raise AssertionError(f"{problem}\n\n{text}") from problem
        wanted, has = (set(json.loads(m.describe())["recipe"]["layers"]) for m in (model, found))
        assert wanted - {"sum", "lag"} <= has, text
        return found

    monkeypatch.setattr(strata, "build", translated)
