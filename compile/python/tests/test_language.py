"""What scripts mean, and what is wrong with those that mean nothing.

That scripts give the same weights as recipes is tested everywhere else: see conftest.py.
"""

import ast
import builtins
import inspect
import io
import json
import random
import re
import tokenize
from pathlib import Path

import numpy as np
import pytest
import strata
from scripts import check_calls, stubs
from strata import Script
from strata._strata import words

HEAD = """\
model(name="t", decide="daily at close+5m", universe=["A", "B", "C"], through="2024-06-28")
p = pipe("x", per="symbol", every="1D", gaps="keep")
"""
END = "\noutput(weights=weights(a))\n"
DAYS = 60
X = np.random.default_rng(5).normal(size=(DAYS, 3))


def check(body, head=HEAD, end=END, modules=None, folder="/nonexistent", data=None):
    script = f"{head}{body}{end}"
    return Script("t.strata", script, Path(folder), data or {}, modules or {})


def compile_(body, **how):
    return check(body, **how).build({}, None, None, None, {})


def newest(body, x=X, **how):
    """The newest value of `a`, after every day has been decided in turn."""
    return history(body, x, **how)[-1]


def history(body, x=X, **how):
    model = compile_(body, **how)
    bars = json.loads(model.describe())["plan"]["pipes"]["p"]["bars"]
    memory, found = None, []
    for day in range(bars, len(x) + 1):
        pipes = {"p": {"x": x[:day]}}
        found.append(model.layers(pipes, memory)["a"])
        memory = model.step(pipes, memory)[1]
    return np.array(found)


def refuses(text, body, **how):
    with pytest.raises(ValueError) as problem:
        compile_(body, **how)
    assert text in str(problem.value)
    return str(problem.value)


# Values


@pytest.mark.parametrize(
    ("text", "wanted"),
    [
        ("-p.x ** 2", lambda x: -(x**2)),
        ("2 ** -p.x", lambda x: 2**-x),
        ("1 - p.x - 2 - 3", lambda x: 1 - x - 2 - 3),
        ("p.x / 2 / 4 * 3", lambda x: x / 2 / 4 * 3),
        ("p.x if p.x > 0 else -2 * p.x", lambda x: np.where(x > 0, x, -2 * x)),
        ("1 if p.x < 0 else 2 if p.x < 0.5 else 3", lambda x: np.where(x < 0, 1, (x >= 0.5) + 2)),
        ("-0.5 < p.x <= 0.5 != 1", lambda x: (x > -0.5) & (x <= 0.5)),
        ("not p.x > 0 and p.x > -1 or p.x > 1", lambda x: ((x <= 0) & (x > -1)) | (x > 1)),
        ("(p.x > 0) + (p.x > 0.5)", lambda x: (x > 0) * 1.0 + (x > 0.5)),
        ("max(p.x, 0, -1) + abs(min(p.x, 0))", np.abs),
        ("first(nan, p.x)", lambda x: x),
        ("p.x * (7 / 2 - 3)", lambda x: x / 2),
        ("p.x * (7 % 4) * (True + 1)", lambda x: x * 6),
        ("p.x % 1", lambda x: x % 1),
        ("+p.x", lambda x: x),
    ],
)
def test_arithmetic(text, wanted):
    np.testing.assert_allclose(newest(f"a = {text}"), wanted(X[-1]), rtol=1e-12)


def test_long_formulas_are_divided():
    text = " + ".join(f"{i} * p.x" for i in range(60))
    np.testing.assert_allclose(newest(f"a = {text}"), sum(range(60)) * X[-1])
    lines = ["a0 = p.x"] + [f"a{i} = a{i - 1} * 0.9 + a{i - 1} * 0.1" for i in range(1, 40)]
    np.testing.assert_allclose(newest("\n".join([*lines, "a = a39 + 0"])), X[-1])


def test_functions_and_their_settings():
    text = """
SLOW = 4 * 5

def trend(x, fast=5, slow=SLOW):
    quick = rolling_mean(x, fast)
    return quick - rolling_mean(x, slow)

def both(x):
    return x * 2, market_mean(x)

near = trend(p.x)
far = trend(slow=30, fast=10, x=p.x)
double, middle = both(near - far)
a = double - middle
"""
    mean = lambda n: X[-n:].mean(axis=0)  # noqa: E731
    gap = (mean(5) - mean(20)) - (mean(10) - mean(30))
    np.testing.assert_allclose(newest(text), 2 * gap - gap.mean(), atol=1e-12)
    layers = json.loads(check(text).recipe)["layers"]
    assert {"near", "near.quick", "far", "far.quick", "double", "middle", "a"} <= set(layers)


def test_each_use_of_a_function_has_a_memory_of_its_own():
    text = """
def smooth(x, share):
    level = share * x + (1 - share) * first(previous(level), x)
    return level

a = smooth(p.x, 0.5) - smooth(smooth(p.x, 0.25), 0.5)
"""

    def smooth(x, share):
        out = [x[0]]
        for now in x[1:]:
            out.append(share * now + (1 - share) * out[-1])
        return np.array(out)

    wanted = smooth(X, 0.5) - smooth(smooth(X, 0.25), 0.5)
    np.testing.assert_allclose(history(text), wanted, atol=1e-12)
    assert len(json.loads(check(text).recipe)["memory"]) == 3


KINDS = """
def smooth(x, share=0.5):
    level = share * x + (1 - share) * first(previous(level), x)
    middle = market_mean(previous(level)) + first(previous(middle), 0)
    return level, middle
def held(x, among):
    return long_short(first(x, 0), 0.4, among=among)
own = first(previous(book), 0) + 0 * previous(total)
days = rank(previous(level)) + previous(high) + previous(calls) + previous(size)
level, middle = smooth(p.x)
high = max(account.equity, first(previous(high), 0))
on = p.x > 1 if previous(on, start=False) else p.x > 2
off = first(p.x < 0, previous(off))
since = 0 if on or off else previous(since) + 1
total = market_sum(first(previous(book), 0) * p.x) + middle
calls = first(previous(calls), 0) + 1
size = change(p.x, 1) * first(previous(near), 0)
near = previous(size)
risky = market_std(p.x) > 1 or previous(calm, start=True)
calm = not previous(risky, start=False)
sorted_ = market_mean(p.x, by=first(previous(sorted_), 1))
book = held(level + since + high + own, among=on)
a = book + days + total + sorted_ + (1 if risky and calm else 0)
"""


def test_previous_values_are_what_their_lines_give():
    recipe = json.loads(check(KINDS).recipe)
    per = {name: value["per"] for name, value in recipe["memory"].items()}
    symbols = "level.level book level size near on off since sorted_".split()
    market = "level.middle total high calls risky calm".split()
    assert per == dict.fromkeys(symbols, "symbol") | dict.fromkeys(market, "market")
    compile_(KINDS)
    refuses("not a condition", "a = p.x if previous(a) else 0")
    refuses("rank compares symbols", "b = rank(previous(c))\nc = market_mean(p.x)\na = b + c")
    refuses("which cannot be remembered", "a = previous(b) + p.x\nb = covariance(p.x, 60)")


def test_what_functions_take():
    refuses("None is not a value", "def f(x, n): return x * n\na = f(p.x, None)")
    refuses("f cannot be a function", "def g(f): return f(1)\na = g(g)")
    text = """
def scaled(pipe_, by_=10, on=None_):
    return pipe_.x * by_ if on else pipe_.x
def twice(f): return f, f
b, c = twice(scaled(p, on=True))
a = b + c
""".replace("=None_", "=False")
    np.testing.assert_allclose(newest(text), 20 * X[-1])


def test_functions_that_call_functions_have_a_limit():
    lines = ["def f0(x): return x + 1"]
    lines += [f"def f{i}(x): return max(f{i - 1}(x), f{i - 1}(-x))" for i in range(1, 30)]
    refuses("than 10000", "\n".join([*lines, "a = previous(b, start=0) + p.x", "b = f29(a)"]))
    refuses("than 10000", "\n".join([*lines, "a = f29(1) * p.x"]))


def test_previous_of_what_is_defined_later():
    text = """
last = previous(count_, start=10)
was = previous(up, start=True)
up = market_mean(p.x) > 0
count_ = last + 1
a = count_ + 100 * was + 0 * p.x
"""
    found = history(text)[:, 0]
    up = np.concatenate([[True], X.mean(axis=1)[:-1] > 0])
    np.testing.assert_allclose(found, 11 + np.arange(DAYS) + 100 * up)


def test_replaced_values_can_go_into_a_portfolio():
    book = "\noutput(weights=a)"
    refuses("cannot take missing values", "a = long_short(p.x, 0.4)", end=book)
    x = X.copy()
    x[-1, 0] = np.nan
    np.testing.assert_allclose(newest("a = long_short(first(p.x, 0), 0.4)", x, end=book).sum(), 0)


def test_the_account_and_the_clock_need_no_pipe():
    recipe = json.loads(
        check("a = p.x + account.weight * account.equity + now.sessions + account.cash").recipe
    )
    pipes = {name: (pipe["per"], pipe["fields"]) for name, pipe in recipe["pipes"].items()}
    assert pipes == {
        "p": ("symbol", ["x"]),
        "holdings": ("symbol", ["weight"]),
        "account": ("market", ["equity", "cash"]),
        "now": ("market", ["sessions"]),
    }


def test_what_the_output_does_not_need_is_left_out():
    recipe = json.loads(check("_b = rank(p.x)\na = p.x").recipe)
    assert set(recipe["layers"]) == {"weights"}  # a is only another name for p.x


# Problems


PROBLEMS = {
    "a = ranks(p.x)": "3:5: ranks is not defined; did you mean rank?",
    "a = rank(p.q)": "3:10: p has no q; it has x",
    "a = rank(p)": "3:10: rank takes values that change, not a whole pipe",
    "a = rank(1)": "3:10: rank takes values that change, not a fixed",
    "a = rank(market_mean(p.x))": "3:5: rank compares symbols, but this is one value",
    "a = p.x if p.x else 0": "3:12: p.x is one number per symbol, not a condition: write",
    "a = p.x and p.x > 0": "3:5: p.x is one number per symbol, not a condition",
    "a = rolling_mean(p.x)": "3:5: rolling_mean needs window=...",
    "a = rolling_mean(p.x, 5, size=3)": "3:26: rolling_mean has no size; it has x, window",
    "a = rolling_mean(p.x, 5, window=3)": "3:26: window is given twice",
    "a = rolling_mean(p.x, p.x)": "3:23: window is fixed when compiling, but p.x is",
    "a = rolling_mean(p.x, 0)": '3:5: layer "a": window = 0: use a whole number from 2',
    "a = change(p.x, 5 / 2)": '3:5: layer "a": bars = 2.5: use a whole number',
    "a = rank(p.x, among=p.x)": "3:21: among needs one condition per symbol, but p.x is one number",
    "a = rank(p.x, among=market_mean(p.x) > 0)": "needs one condition per symbol, but this is one",
    "a = previous(p.x)": "3:14: write previous(x) or previous(x, start=0), where x is a name",
    "a = previous(a, start=0) + previous(a)": "3:28: previous(a) has another start",
    "a = previous(a, start=p.x)": "3:23: start is a fixed number",
    "N = 5\na = p.x + previous(N)": "4:20: N is a fixed whole number: only values",
    "a = b + 1\nb = p.x": "3:5: b has no value before line 4; for its value at the last decision",
    "a = p.x\na = p.x": "4:1: a has a value since line 3: give this one a new name",
    "b = p.x\na = p.x": "3:1: b is never used",
    "rank = p.x\na = rank": "3:1: rank is a word of Strata: choose another name",
    "a = covariance(p.x, 60) + 1": "3:5: covariance(...) is a covariance matrix, several",
    "a = max(p.x, y=2)": "3:14: max has no y: give its values without names",
    "a = missing(p.x, 1)": "3:5: missing takes 1 value(s), not 2",
    "N = 5 / 0\na = p.x * N": "3:5: this is not a finite number",
    'g = group("Z")\na = p.x * g': '3:5: group "g": the model does not trade "Z"',
    'a = p.x + "1"': "3:11: this is text, not a number",
    "rank(p.x)\na = p.x": "3:1: this line does nothing: give the value a name",
    "a = [1, p.x]": "3:9: a list has fixed values",
    "a = 5": "weights takes values that change, not a fixed",
    "a = rank": "3:5: rank is a function: call it, as in rank(...)",
    "a = trees(p.x)": "3:5: trees is not a function: import the trained model and call it",
    "a = account.cost * p.x": "3:5: account has no cost; it has weight, equity, cash",
    "a = p.x\noutput(weights=weights(a))": "5:1: a script has one output(...)",
    "x, y = p.x\na = x": "3:8: this gives one value, one number per symbol, not 2",
}


@pytest.mark.parametrize("body", PROBLEMS)
def test_problems(body):
    assert f"t.strata:{PROBLEMS[body]}" in refuses("", body) or PROBLEMS[body] in refuses("", body)


F = "def f(x, n=3):\n    "


@pytest.mark.parametrize(
    ("body", "wanted"),
    [
        (f"{F}return f(x)\na = f(p.x)", "4:12: f cannot use itself"),
        (f"{F}return rolling_mean(x, n)\na = f(p.x, 4.5)", "window = 4.5: use a whole number"),
        (f"{F}return x * n\na = f(p.x, m=4)", "5:12: f has no m; it has x, n"),
        (f"{F}return x * n\na = f()", "5:5: f needs x"),
        (f"{F}return x * n\na = f(p.x, 1, 2)", "5:15: f takes 2 value(s), not 3"),
        (f"{F}return rank(market_mean(x) + n)\na = f(p.x)", "4:12: rank compares symbols"),
        (f"{F}return x, n\na = f(p.x)", "5:5: this gives 2 values: give each a name"),
        (f"{F}q = rank(x)\n    return x * n\na = f(p.x)", "4:5: q is never used"),
        (f"{F}return x * n\na = f", "weights takes values that change, not a function"),
        (f"{F}return x * m\nm = 2\na = f(p.x)", None),
    ],
)
def test_problems_of_functions(body, wanted):
    if wanted:
        refuses(wanted, body)
    else:
        compile_(body)


def test_all_problems_are_told_at_once():
    found = refuses("", "a = ranks(p.x)\nb = rank(p.q)\nc = a + b\nd = p.x + 'x'")
    assert [line.split(": ")[0] for line in found.splitlines() if line[0] == "t"] == [
        "t.strata:3:5",
        "t.strata:4:10",
        "t.strata:6:11",
    ]


def test_a_mark_is_below_the_problem():
    found = refuses("", "a = rank(p.x) + (p.x + p.q)")
    assert found.splitlines()[1:] == ["    a = rank(p.x) + (p.x + p.q)", "    " + " " * 23 + "^"]
    long = refuses("", f"a = {' + '.join(['p.x'] * 40)} + p.q + {' + '.join(['p.x'] * 40)}")
    _, line, mark = long.splitlines()
    assert len(line) < 115 and line[mark.index("^") :].startswith("p.q")


@pytest.mark.parametrize(
    ("script", "wanted"),
    [
        ("a = 1", "a model starts with model("),
        ('model(name="t")', '1:1: model needs decide="..."'),
        ('model(name="t", decide="often")', "1:24: "),
        ('model("t")', "1:7: say what it is: name=, decide="),
        ('model(name="t", decide="every 5m", speed=1)', "1:36: model has no speed; it has"),
        ('model(name="t", decide="every 5m")', "a model ends with output(weights=...)"),
        ('p = pipe("x")', '1:5: pipe needs per="symbol" or per="market"'),
        ('p = pipe("x", per="symbol")', '1:5: pipe needs every="1D"'),
        ('p = pipe("x", per="symbol", often="1D")', "1:29: pipe has no often"),
    ],
)
def test_problems_of_the_header(script, wanted):
    with pytest.raises(ValueError) as problem:
        check(script, head="", end="")
    assert wanted in str(problem.value)


def test_symbols_and_the_last_day_can_come_from_outside():
    head = HEAD.replace(', universe=["A", "B", "C"], through="2024-06-28"', "")
    script = check("a = p.x", head=head)
    with pytest.raises(ValueError, match="say universe="):
        script.build({}, None, None, None, {})
    with pytest.raises(ValueError, match="say through="):
        script.build({}, ["A"], None, None, {})
    model = script.build({}, ["A", "B"], "2024-06-28", None, {})
    assert json.loads(model.describe())["universe"] == ["A", "B"]


# Imports


def test_other_scripts(tmp_path):
    (tmp_path / "parts").mkdir()
    (tmp_path / "parts" / "trends.strata").write_text(
        "from base import WINDOW\n"
        "SHARE = 0.5\n"
        "def trend(x):\n"
        "    return SHARE * rolling_mean(x, WINDOW)\n"
        "def other(x):\n"
        "    return x\n"
    )
    (tmp_path / "base.strata").write_text("WINDOW = 10\n")
    head = "from parts.trends import trend as rise\nfrom base import WINDOW\n" + HEAD
    found = newest("a = rise(p.x) * WINDOW", head=head, folder=tmp_path)
    np.testing.assert_allclose(found, 5 * X[-10:].mean(axis=0))

    (tmp_path / "base.strata").write_text("WINDOW = 10.5\nfrom parts.trends import trend\n")
    found = refuses("", "a = rise(p.x) * WINDOW", head=head, folder=tmp_path)
    assert "base.strata:2:1: parts.trends imports itself" in found
    (tmp_path / "base.strata").write_text("WINDOW = 10.5\n")
    found = refuses("", "a = rise(p.x) * WINDOW", head=head, folder=tmp_path)
    assert f"{tmp_path}/parts/trends.strata:4:20: " in found
    found = refuses("", "a = p.x", head="from base import WIND\n" + HEAD, folder=tmp_path)
    assert "t.strata:1:18: " in found and "base.strata does not define WIND" in found
    (tmp_path / "base.py").write_text("")
    refuses("there are both base.strata and base.py", "a = p.x", head=head, folder=tmp_path)


FROM = "from training import ranker\n" + HEAD


def test_what_python_supplies():
    script = check("a = ranker(p.x)", head=FROM)
    assert script.python == {"training": ["ranker"]}
    with pytest.raises(ValueError, match="imports training from Python"):
        script.build({}, None, None, None, {})

    how = {"head": FROM, "modules": {"training": {"ranker": ["linear"]}}}
    script = check("a = ranker(p.x, gap=2 * p.x)", **how)
    assert script.data == {"ranker": ("training", "ranker", 0)}
    data = strata.linear(["x", "gap"], [1.0, 3.0])
    built = script.build({"ranker": data.encode()}, None, None, None, {})
    np.testing.assert_allclose(built.layers({"p": {"x": X[-1:]}})["a"], 7 * X[-1])
    with pytest.raises(ValueError, match='t.strata:4:5: layer "a": '):
        script.build({"ranker": strata.linear(["y"], [1.0]).encode()}, None, None, None, {})

    refuses("give this input the name that it had in training", "a = ranker(2 * p.x)", **how)
    refuses(
        "4:19: x is given twice", "a = ranker(p.x, x=2 * p.x)".replace("p.x, x", "x=p.x, x"), **how
    )
    refuses("ranker is a trained model, not a number", "a = ranker + p.x", **how)
    several = {"training": {"ranker": ["linear", "linear"]}}
    script = check("a = ranker(p.x)", head=FROM, modules=several)
    assert script.data == {
        "ranker-1": ("training", "ranker", 0),
        "ranker-2": ("training", "ranker", 1),
    }
    fixed = {"training": {"ranker": ["=7"]}}
    np.testing.assert_allclose(newest("a = p.x * ranker", head=FROM, modules=fixed), 7 * X[-1])


# Building


def test_build_takes_a_path(tmp_path):
    path = tmp_path / "day.strata"
    path.write_text(f"{FROM}a = ranker(p.x){END}")
    model = strata.build(path, data={"ranker": strata.linear(["x"], [2.0])})
    np.testing.assert_allclose(model.layers({"p": {"x": X[-1:]}})["a"], 2 * X[-1])
    fewer = strata.build(
        path, data={"ranker": strata.linear(["x"], [2.0])}, universe=["A"], through="2024-05-31"
    )
    about = json.loads(fewer.describe())
    assert (about["universe"], about["through"]) == (["A"], "2024-05-31")


def test_the_command_line(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "day.strata"
    path.write_text(f"{HEAD}def f(x): return x\na = p.x{END}")
    said, code = strata.cli(["check", "day.strata"])
    assert code == 0 and said.splitlines() == [
        "day.strata: no problems found in 1 layer",
        "f is never called, so only its syntax was checked",
    ]
    assert strata.cli(["compile", "day.strata"])[1] == 0
    assert (tmp_path / "t.sco").is_file()

    path.write_text(f"{HEAD}a = p.y{END}")
    said, code = strata.cli(["check", "day.strata"])
    assert code != 0 and said.splitlines() == [
        "error: day.strata:3:5: p has no y; it has x",
        "    a = p.y",
        "        ^",
    ]


# Documentation

ROOT = Path(__file__).parents[3]
PAGES = [ROOT / "docs" / "language.md", ROOT / "docs" / "functions.md"]
BEFORE = """
bars = pipe("close", "volume", per="symbol", every="1D", gaps="keep")
r1 = change(bars.close, 1)
near = rolling_mean(r1, 5)
far = rolling_mean(r1, 9)
score = rank(r1)
sector = 10 * r1
liquid = bars.volume > 0
"""


def examples(page):
    """The scripts and parts of scripts in a page, without the code that is really Python."""
    found = [part.split("```")[0] for part in page.read_text().split("```python\n")[1:]]
    return [
        e
        for e in found
        if not {"import strata", "from pathlib import Path"} & set(e.splitlines())
        and "strata.build" not in e
    ]


def in_a_script(example):
    """The example with what it leaves out: a header, and the values that it uses."""
    tree = ast.parse(example)
    names = (node for node in ast.walk(tree) if isinstance(node, ast.Name))
    made = {name.id for name in names if isinstance(name.ctx, ast.Store)}
    imports = {a.name for node in tree.body if isinstance(node, ast.ImportFrom) for a in node.names}
    lines = example.splitlines()
    for i, node in enumerate(tree.body):
        if isinstance(node, ast.Expr):  # a value without a name
            lines[node.lineno - 1] = f"_{i} = {lines[node.lineno - 1]}"
    head = [line for line in lines if line.startswith("from ")]
    lines = [line for line in lines if not line.startswith("from ")]
    if "ranker" in example and "ranker" not in imports:
        head.append("from training import ranker")
    before = [line for line in BEFORE.splitlines() if line.split(" = ")[0] not in made]
    both = [lines, before] if "bars" in made else [before, lines]
    return "\n".join(sum(both, [*head, 'model(name="t", decide="daily at close+5m")']))


def built_without_unused(text, end, universe, through):
    """The model of a script, without the values and fields that nothing uses."""
    while True:
        try:
            return check(text, head="", end=end).build({}, universe, through, None, {})
        except ValueError as problem:
            before = text
            lines, body = text.splitlines(), ast.parse(text).body
            statements = {node.lineno: node for node in body}
            for at, name in re.findall(
                r"^t.strata:(\d+):\d+: (\w+) is never used", str(problem), re.M
            ):
                first, node = int(at) - 1, statements.get(int(at))
                if isinstance(getattr(node, "targets", [None])[0], ast.Tuple):
                    lines[first] = re.sub(rf"\b{name}\b", "_", lines[first], count=1)
                else:
                    last = node.end_lineno if node else first + 1
                    lines[first:last] = [""] * (last - first)
            text = "\n".join(lines)
            for field in re.findall(r'no layer uses its field "(\w+)"', str(problem)):
                text = re.sub(rf'(pipe\([^)]*?)"{field}",\s*', r"\1", text)
            if text == before:
                raise


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_the_examples_of_the_documentation(tmp_path, page):
    (tmp_path / "parts").mkdir()
    (tmp_path / "parts" / "trends.strata").write_text("trend = 5\n")
    found = examples(page)
    assert len(found) >= 6
    how = {"universe": ["A", "SPY", "IWM"], "through": "2024-06-28"}
    for example in found:
        if "model(" in example:
            path = tmp_path / "day.strata"
            path.write_text(example)
            assert strata.build(path).name == "day-1"
            continue
        text = in_a_script(example)
        end = "\noutput(weights=weights(bars.close))\n"
        try:
            check(text, head="", end=end, folder=tmp_path)
        except ValueError as problem:
            lines = [line for line in str(problem).splitlines() if line.startswith("t.strata")]
            assert all("is never used" in line for line in lines), f"{problem}\n{text}"
        if "import" in text:
            continue
        # Each of its values in turn, so that the later checks see them too.
        parts = [a for a in ast.parse(example).body if isinstance(a, ast.Assign | ast.AnnAssign)]
        names = [n for a in parts for n in ast.walk(a) if isinstance(n, ast.Name)]
        for name in {n.id for n in names if isinstance(n.ctx, ast.Store)} - {"_"}:
            try:
                end = f"\noutput(weights=weights(bars.close + {name}))\n"
                built_without_unused(text, end, how["universe"], how["through"])
            except ValueError as problem:
                known = "is a whole pipe", "is a covariance", "is a set of factor"
                lines = [line for line in str(problem).splitlines() if line.startswith("t.strata")]
                told = all(any(k in line for k in known) for line in lines)
                assert told, f"{problem}\n{text}"


def test_editors_know_every_name():
    declared = stubs()
    unknown = [w for w in words() if w not in declared and not hasattr(builtins, w)]
    assert unknown == ["memory"]  # it has no meaning, but would be confused with a recipe's
    check_calls(WHOLE, declared)
    for page in PAGES:
        for example in examples(page):
            check_calls(example, declared)
    with pytest.raises(TypeError):
        check_calls("rank(a, size=1)", declared)


def test_every_function_is_documented_as_it_is():
    declared = {name: value for name, value in stubs().items() if inspect.isfunction(value)}
    page = PAGES[1].read_text()
    everywhere = {"among", "by", "width"}  # described once for all
    for name, function in declared.items():
        if name in ("model", "output", "pipe", "group", "previous"):
            assert f"{name}(" in PAGES[0].read_text()
            continue
        assert f"`{name}`" in page or f"`{name}(" in page, name
        wanted = inspect.signature(function).parameters
        for row in re.findall(rf"`{name}\(([^)`]*)\)`", page):
            if "..." in row or not page.count(f"| `{name}(") + page.count(f"`, `{name}("):
                continue
            has = [part.strip() for part in row.split(",") if part.strip()]
            if any(kind.kind is kind.VAR_POSITIONAL for kind in wanted.values()):
                continue
            names = {part.rstrip("=") for part in has}
            assert names - everywhere == set(wanted) - everywhere, f"{name}({row})"
            for part in has:  # those with "=" cannot be given by their place
                positional = wanted[part.rstrip("=")].kind is not inspect.Parameter.KEYWORD_ONLY
                assert positional != part.endswith("="), f"{name}: {part}"


def test_the_example_scripts():
    scripts = sorted((ROOT / "examples" / "scripts").glob("*.strata"))
    assert len(scripts) >= 2
    for script in scripts:
        assert strata.build(script).name == script.stem


def test_the_script_in_the_readme(tmp_path):
    [text] = [e for e in examples(ROOT / "README.md") if e.startswith("# trend.strata")]
    path = tmp_path / "trend.strata"
    path.write_text(text)
    assert strata.build(path).name == "trend"


# Anything else


WHOLE = """from training import ranker, size
model(name="t", decide="daily at close+5m", universe=["A", "B", "C"], through="2024-06-28")
p = pipe("x", "bid", "ask", per="symbol", every="1D", gaps="keep")
m = pipe("z", per="market", every="1D", gaps="keep")
g = group("A", "B")
N = 5 * 2
def trend(x, fast=5):
    level = 0.5 * x + 0.5 * first(previous(level), x)
    return level - rolling_mean(x, fast), market_mean(x) > 0
def book(x, among):
    return long_short(first(x, 0), 0.4, among=among)
near, up = trend(p.x)
far, _ = trend(p.x * m.z, fast=N)
risk = covariance(p.x, 60)
own = previous(held, start=0) + account.weight * now.month
score = ranker(near, far, gap=near - far if up else spread_bps(p)) * size
parts = optimize(score=first(score, 0), risk=risk, held=first(own, 0), cap=0.5, long=1)
held = book(score + parts, among=not g and p.x > 0)
output(weights=held)
"""
PIECES = """
p p.x m m.z g N near up far risk own score parts held trend book ranker size 0 1 2.5 -1 True
None nan "A" [1,2] ["A"] [ranker] (p.x,m.z) previous(held) previous(own) previous(near) group("A")
rank(p.x) covariance(p.x,60) factors(p.x,60,count=1) weights(p.x) pipe("x",per="symbol",every="1D")
account now account.equity x level fast float32(p.x) max(1,2) long_short""".split()


def test_scrambled_scripts_are_explained():
    pick = random.Random(11)
    words = list(tokenize.generate_tokens(io.StringIO(WHOLE).readline))
    places = [w for w in words if w.type in (tokenize.NAME, tokenize.NUMBER, tokenize.STRING)]
    lines = WHOLE.splitlines()
    supplies = [None, {"training": {"ranker": ["linear"], "size": ["=2"]}}]
    data = strata.linear(["near", "far", "gap"], [1.0, 2.0, 3.0]).encode()
    check(WHOLE, head="", end="", modules=supplies[1]).build({"ranker": data}, None, None, None, {})
    good = 0
    for _ in range(4000):
        changed = list(lines)
        for word in pick.sample(places, pick.choice([0, 1, 1, 2])):
            row, column = word.start
            line = changed[row - 1]
            if line == lines[row - 1]:
                changed[row - 1] = line[:column] + pick.choice(PIECES) + line[word.end[1] :]
        if pick.random() < 0.2:
            del changed[pick.randrange(len(changed))]
        try:
            script = check("\n".join(changed), head="", end="\n", modules=pick.choice(supplies))
            good += 1
            script.build({"ranker": data}, None, None, None, {})
        except ValueError as problem:
            assert str(problem)
    assert good > 100
