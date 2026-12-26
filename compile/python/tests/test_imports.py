"""Scripts import trained models and fixed values from Python, which runs once while compiling."""

import datetime
import json
import subprocess
import sys

import numpy as np
import pytest
import strata

SCRIPT = """
from training import ranker, symbols, through

model(name="t", decide="daily at close+5m", universe=symbols, through=through)
p = pipe("x", per="symbol", every="1D", gaps="keep")
double = 2 * p.x
score = ranker(p.x, double)
output(weights=weights(score))
"""
TRAINING = """
import strata
from helpers import WEIGHT

print("training runs")
symbols = ("A", "B")
through = "2024-06-28"
ranker = strata.linear(["x", "double"], [WEIGHT, 1.0])
"""
X = {"p": {"x": np.array([[1.0, -3.0]])}}


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "day.strata").write_text(SCRIPT)
    (tmp_path / "training.py").write_text(TRAINING)
    (tmp_path / "helpers.py").write_text("WEIGHT = 5.0\n")
    return tmp_path


def scores(model):
    return model.layers(X)["score"].tolist()


def test_values_come_from_the_file_next_to_the_script(folder, capsys):
    path, modules = list(sys.path), set(sys.modules)
    model = strata.build(folder / "day.strata")
    assert (model.universe, model.through) == (["A", "B"], "2024-06-28")
    assert scores(model) == [7.0, -21.0]
    assert capsys.readouterr().out == "training runs\n"
    # Nothing stays behind, so another script can have another training.py.
    assert sys.path == path and not {"training", "helpers"} & (set(sys.modules) - modules)
    assert not (folder / "__pycache__").exists()
    (folder / "helpers.py").write_text("WEIGHT = 6.0\n")
    assert scores(strata.build(str(folder / "day.strata"))) == [8.0, -24.0]


def test_what_the_caller_gives_comes_first(folder, capsys):
    how = {"universe": ["B", "C"], "through": "2024-01-31"}
    data = {"ranker": strata.linear(["x", "double"], [1.0, 0.0])}
    model = strata.build(folder / "day.strata", data=data, **how)
    assert (model.universe, model.through) == (["B", "C"], "2024-01-31")
    assert scores(model) == [1.0, -3.0]
    text = SCRIPT.replace(", symbols, through", "")
    text = text.replace(", universe=symbols, through=through", "")
    (folder / "day.strata").write_text(text)
    capsys.readouterr()
    strata.build(folder / "day.strata", data=data, **how)
    assert capsys.readouterr().out == ""  # nothing is left to import, so nothing runs


def test_modules_of_the_same_name_are_kept_apart(folder, monkeypatch):
    other = type(sys)("training")
    monkeypatch.setitem(sys.modules, "training", other)
    assert scores(strata.build(folder / "day.strata")) == [7.0, -21.0]
    assert sys.modules["training"] is other


def test_a_mistake_in_the_script_is_found_before_anything_runs(folder, capsys):
    (folder / "day.strata").write_text(SCRIPT.replace("2 * p.x", "2 * p.y"))
    with pytest.raises(ValueError, match="day.strata:6:14: p has no y"):
        strata.build(folder / "day.strata")
    assert capsys.readouterr().out == ""


def compile_with(folder, value, script="score = p.x * ranker", first=""):
    """A script that imports one value."""
    (folder / "training.py").write_text(f"{first}\nranker = {value}\n")
    head = SCRIPT.replace(", symbols, through", "").replace("=symbols", '=["A", "B"]')
    head = head.replace("=through", '="2024-06-28"')
    text = head.replace("score = ranker(p.x, double)", script + "\n_ = double")
    (folder / "day.strata").write_text(text)
    return strata.build(folder / "day.strata")


@pytest.mark.parametrize(
    ("value", "first"),
    [
        ("3", ""),
        ("3.0", ""),
        ("np.float32(3)", "import numpy as np"),
        ("np.int64(3)", "import numpy as np"),
        ("np.array(3.0)", "import numpy as np"),
    ],
)
def test_numbers(folder, value, first):
    assert scores(compile_with(folder, value, first=first)) == [3.0, -9.0]


@pytest.mark.parametrize(
    "value",
    ["['A']", "('A',)", "np.array(['A'])", "[np.str_('A')]"],
)
def test_lists_of_symbols(folder, value):
    script = "group_a = group(ranker)\nscore = p.x if group_a else 0"
    model = compile_with(folder, value, script, "import numpy as np")
    assert scores(model) == [1.0, 0.0]


@pytest.mark.parametrize(
    "value", ["datetime.date(2024, 5, 31)", "datetime.datetime(2024, 5, 31, 9)"]
)
def test_dates(folder, value):
    (folder / "training.py").write_text(
        TRAINING.replace('"2024-06-28"', value).replace("import strata", "import datetime, strata")
    )
    model = strata.build(folder / "day.strata")
    assert model.through == datetime.date(2024, 5, 31).isoformat()


def test_several_models_are_averaged(folder):
    one, two = (f"strata.linear(['x'], [{w}])" for w in (1.0, 4.0))
    model = compile_with(folder, f"[{one}, {two}]", "score = ranker(p.x)", "import strata")
    assert scores(model) == [2.5, -7.5]


def test_saved_models_are_given_by_their_path(folder):
    (folder / "saved.json").write_text(strata.linear(["x"], [4.0]))
    value = "Path(__file__).with_name('saved.json')"
    model = compile_with(folder, value, "score = ranker(p.x)", "from pathlib import Path")
    assert scores(model) == [4.0, -12.0]


@pytest.mark.parametrize(
    ("value", "wanted"),
    [
        ("lambda x: x", "ranker is Python code, which cannot run when the model trades"),
        ("dict", "ranker is Python code"),
        ("{'a': 1}", "ranker is dict: a script can import trained models, numbers"),
        ("None", "ranker is NoneType"),
        ("float('nan')", "ranker is nan, not a finite number"),
        ("[1, print]", "ranker is Python code"),
        ("Path('nothing.txt')", "ranker is the path of no file"),
        ("Path(__file__)", "ranker is the path of a file that is not a model"),
    ],
)
def test_what_cannot_be_used(folder, value, wanted):
    with pytest.raises(ValueError) as problem:
        compile_with(folder, value, first="from pathlib import Path")
    assert "day.strata:2:22: " in str(problem.value) and wanted in str(problem.value)


def test_modules_and_names_that_do_not_exist(folder):
    (folder / "training.py").write_text("symbols = through = 1\n")
    with pytest.raises(ValueError, match="day.strata:2:22: training has no ranker"):
        strata.build(folder / "day.strata")
    (folder / "training.py").unlink()
    with pytest.raises(ValueError, match=r"there is no training.strata or training.py in the fo"):
        strata.build(folder / "day.strata")


def test_a_module_cannot_compile_the_script_that_imports_it(folder):
    (folder / "training.py").write_text(
        "import strata\nfrom pathlib import Path\n"
        "strata.build(Path(__file__).with_name('day.strata'))\n"
    )
    with pytest.raises(ValueError, match="compiled by a module that it imports"):
        strata.build(folder / "day.strata")


def test_the_command_line(folder, monkeypatch):
    monkeypatch.chdir(folder)
    said, code = strata.cli(["check", "day.strata"])
    assert (code, said.splitlines()[1]) == (0, "what comes from training is checked when compiling")
    said, code = strata.cli(["compile", "day.strata", "--out", "new.sco", "--width", "score=32"])
    assert code == 0 and said.endswith("wrote   new.sco\n")
    model = strata.load(folder / "new.sco")
    assert scores(model) == [7.0, -21.0]
    assert json.loads(model.describe())["recipe"]["layers"]["score"]["width"] == 32

    (folder / "other.json").write_text(strata.linear(["x", "double"], [0.0, 1.0]))
    (folder / "symbols.txt").write_text("X Y")
    how = ("--data", "ranker=other.json", "--universe", "symbols.txt", "--through", "2024-01-31")
    assert strata.cli(["compile", "day.strata", *how])[1] == 0
    model = strata.load(folder / "t.sco")
    assert (model.universe, model.through, scores(model)) == (["X", "Y"], "2024-01-31", [2.0, -6.0])


def test_the_package_is_a_command(folder):
    how = {"cwd": folder, "capture_output": True, "text": True}
    done = subprocess.run([sys.executable, "-m", "strata", "compile", "day.strata"], **how)
    assert done.returncode == 0 and done.stdout.endswith("wrote   t.sco\n")
    done = subprocess.run([sys.executable, "-m", "strata", "compile", "none.strata"], **how)
    assert done.returncode == 1 and done.stderr.startswith("error: ")


def test_the_command_line_shows_where_imported_code_failed(folder, monkeypatch):
    monkeypatch.chdir(folder)
    (folder / "helpers.py").write_text("WEIGHT = 1 / 0\n")
    said, code = strata.cli(["compile", "day.strata"])
    lines = said.splitlines()
    assert code == 1 and lines[0] == "error: day.strata imports code that failed"
    assert "training.py" in lines[1] and "helpers.py" in said
    assert lines[-1] == "  ZeroDivisionError: division by zero"

    (folder / "day.strata").write_text(SCRIPT.replace("2 * p.x", "2 * p.y"))
    said, code = strata.cli(["compile", "day.strata"])
    assert code == 1 and said.startswith("error: day.strata:6:14: p has no y")
    assert strata.cli(["compile", "none.strata"])[0].startswith("error: ")


def test_networks(folder):
    pytest.importorskip("torch")
    value = "torch.nn.Sequential(torch.nn.Linear(2, 1, bias=False), torch.nn.Flatten(0))"
    first = "import torch\ntorch.manual_seed(1)"
    model = compile_with(folder, value, "score = ranker(p.x, two=p.x + 1)", first)
    import torch

    torch.manual_seed(1)
    weight = torch.nn.Linear(2, 1, bias=False).weight.detach().numpy()[0]
    np.testing.assert_allclose(scores(model), weight @ [[1, -3], [2, -2]], rtol=1e-5)
