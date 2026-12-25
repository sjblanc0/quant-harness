"""Scripts are read like Python reads them, and what they cannot have is explained."""

import ast
import json
import random

import pytest
from strata._strata import _syntax

SCRIPT = '''"""What it does."""

from training import ranker, symbols as universe
from parts.sleeves import (
    sleeve,
    blend,
)

model(name="day-1", decide="daily at close+5m", universe=universe)  # a comment

bars = pipe("close", "volume", per="symbol", every="1D", gaps="keep")

def trend(returns: Symbols[float], fast: int = 20, slow: int = 6 * 20) -> Symbols[float]:
    """How fast it rises."""
    quick = rolling_mean(returns, fast)

        # an odd comment
    return quick - rolling_mean(
returns, slow)

def both(x: float) -> tuple[Symbols[float], Market[bool]]: return x, x > 1

r1 = change(bars.close, 1)
near, _ = both(trend(r1))
liquid: Symbols[bool] = not hedges and bars.close * bars.volume > 1e7 or -x ** -2 < 1_000 <= .5
size = 1 / 3 if a else 2 if not b else \\
    3 % 2
output(weights=long_short(near, fraction=0.1, among=liquid))
'''


def tree(script):
    return json.loads(_syntax(script))


SIGNS = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%", ast.Pow: "**",
    ast.USub: "-", ast.UAdd: "+", ast.Not: "not", ast.And: "and", ast.Or: "or",
    ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
}  # fmt: skip


def expected(node):
    """Python's tree in the form of ours. Fails for what a script cannot have."""
    match node:
        case ast.Module(body=body):
            return [expected(s) for s in body]
        case ast.ImportFrom(module=str(module), names=names, level=0):
            assert names[0].name != "*"
            return ["from", module, [[n.name, n.asname or n.name] for n in names]]
        case ast.Assign(targets=[ast.Tuple(elts=names)], value=value):
            return ["=", [n.id for n in names], None, expected(value)]
        case ast.Assign(targets=[ast.Name(id=name)], value=value):
            return ["=", [name], None, expected(value)]
        case ast.AnnAssign(target=ast.Name(id=name), annotation=kind, value=ast.expr() as value):
            return ["=", [name], expected(kind), expected(value)]
        case ast.FunctionDef(name=name, args=args, body=[*body, ast.Return(value=result)]):
            assert not (args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs)
            none = [None] * (len(args.args) - len(args.defaults))
            takes = [
                [a.arg, expected(a.annotation), d and expected(d)]
                for a, d in zip(args.args, none + args.defaults, strict=True)
            ]
            lines = [expected(s) for s in body]
            return ["def", name, takes, expected(node.returns), lines, expected(result)]
        case ast.Expr(value=(ast.Call() | ast.Constant(value=str())) as value):
            return ["say", expected(value)]
        case ast.Name(id=name):
            return ["name", name]
        case ast.Constant(value=bool() | None as value):
            return value
        case ast.Constant(value=int() | float() | str() as value):
            return [{int: "int", float: "float", str: "text"}[type(value)], value]
        case ast.List(elts=parts) | ast.Tuple(elts=parts):
            return [type(node).__name__.lower(), [expected(p) for p in parts]]
        case ast.Attribute(value=of, attr=name):
            return [".", expected(of), name]
        case ast.Subscript(value=of, slice=index):
            return ["[]", expected(of), expected(index)]
        case ast.Call(func=of, args=plain, keywords=named):
            pairs = [(None, a) for a in plain] + [(k.arg, k.value) for k in named]
            return ["call", expected(of), [[name, expected(v)] for name, v in pairs]]
        case ast.UnaryOp(op=op, operand=of):
            return [SIGNS[type(op)], expected(of)]
        case ast.BinOp(op=op, left=a, right=b):
            return [SIGNS[type(op)], expected(a), expected(b)]
        case ast.BoolOp(op=op, values=[first, *rest]):
            out = expected(first)
            for value in rest:  # Python keeps `a and b and c` as one
                out = [SIGNS[type(op)], out, expected(value)]
            return out
        case ast.Compare(left=first, ops=ops, comparators=rest):
            pairs = zip(ops, rest, strict=True)
            return ["compare", expected(first), [[SIGNS[type(o)], expected(v)] for o, v in pairs]]
        case ast.IfExp(test=condition, body=yes, orelse=no):
            return ["if", expected(condition), expected(yes), expected(no)]
    raise AssertionError(ast.dump(node))


def test_a_script_is_read_as_python_reads_it():
    assert tree(SCRIPT) == expected(ast.parse(SCRIPT))
    for ending in ("\r\n", "\n"):
        assert tree("\ufeff" + SCRIPT.replace("\n", ending)) == tree(SCRIPT)
    assert tree("") == tree("\n# nothing\n  \n") == []


class Writer:
    """Makes up scripts."""

    def __init__(self, seed):
        self.r = random.Random(seed)

    def value(self, depth):
        r = self.r
        if depth == 0 or r.random() < 0.15:
            return r.choice([
                ast.Name(r.choice("abc")),
                ast.Attribute(ast.Name("bars"), r.choice(["close", "volume"])),
                ast.Constant(r.choice([0, 7, 10**12, 0.5, 1e-9, 2.5e17, True, False, None])),
                ast.Constant(r.choice(["", "a b", "it's", 'say "x"', "tab\tnew\nline \\", "é"])),
            ])  # fmt: skip
        sub = lambda: self.value(depth - 1)  # noqa: E731
        kind = r.randrange(8)
        if kind < 2:
            signs = [ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow]
            return ast.BinOp(sub(), r.choice(signs)(), sub())
        if kind == 2:
            return ast.UnaryOp(r.choice([ast.USub, ast.UAdd, ast.Not])(), sub())
        if kind == 3:
            return ast.BoolOp(r.choice([ast.And, ast.Or])(), [sub() for _ in range(2)])
        if kind == 4:
            count = r.randint(1, 3)
            signs = [ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq]
            return ast.Compare(
                sub(), [r.choice(signs)() for _ in range(count)], [sub() for _ in range(count)]
            )
        if kind == 5:
            return ast.IfExp(sub(), sub(), sub())
        if kind == 6:
            return ast.List([sub() for _ in range(r.randrange(3))])
        named = [ast.keyword(name, sub()) for name in ("x", "y")[: r.randrange(3)]]
        return ast.Call(ast.Name("f"), [sub() for _ in range(r.randrange(3))], named)

    def script(self, lines=4):
        body = [
            ast.Assign([ast.Name(f"v{i}", ast.Store())], self.value(self.r.randint(0, 5)))
            for i in range(lines)
        ]
        return ast.unparse(ast.fix_missing_locations(ast.Module(body, [])))


def test_made_up_scripts_are_read_as_python_reads_them():
    for seed in range(1500):
        script = Writer(seed).script()
        assert tree(script) == expected(ast.parse(script)), script


def test_what_python_refuses_is_refused():
    """And what both take means the same. Scripts are damaged by changing a few characters."""
    both = 0
    for seed in range(6000):
        r = random.Random(seed)
        text = list(SCRIPT if seed % 2 else Writer(seed).script(2))
        for _ in range(r.randint(1, 2)):
            at = r.randrange(len(text))
            text[at] = r.choice(["", " ", "\n", *"()[],.:=+-*/%<>!\"'\\#_0e1a;^&|~{}@", "if", "\t"])
        text = "".join(text)
        try:
            ours = tree(text)
        except ValueError:
            continue
        both += 1
        assert ours == expected(ast.parse(text)), text
    assert both > 500


@pytest.mark.parametrize(
    ("script", "where", "why"),
    [
        ("import numpy", "1:1", "from FILE import NAME"),
        ("from a import *", "1:15", "list the names"),
        ("from .a import b", "1:6", "without dots"),
        ("x = 1\nif x:\n    y = 2\nz = 1 +", "2:1", "a if condition else b"),
        ("for x in y:\n    z = 1", "1:1", "no loops"),
        ("x = [y for y in z]", "1:8", "no loops"),
        ("x = f(y for y in z)", "1:9", "no loops"),
        ("class A(Pipe):\n    x: float", "1:1", "no classes"),
        ("x = lambda y: y", "1:5", "def instead"),
        ("x += 1", "1:3", "a new name"),
        ("x = a ^ 2", "1:7", "write **"),
        ("x = a // 2", "1:7", "floor(a / b)"),
        ("x = a & b", "1:7", "write and"),
        ("x = a[1]", "1:6", "lag(x, bars)"),
        ("x = a is None", "1:7", "=="),
        ("x = y = 1", "1:7", "one name"),
        ("x = 1; y = 2", "1:6", "line of its own"),
        ("x: float", "1:1", "no value"),
        ("a.b = 1", "1:1", "only a name"),
        ("a, a = f()", "1:4", "twice"),
        ("a + b", "1:1", "does nothing"),
        ("a", "1:1", "does nothing"),
        ("x = (1", "1:5", "never closed"),
        ("x = 1)", "1:6", "does not close"),
        ("x = 'a", "1:5", "never closed"),
        ("x = 'a\nb'", "1:5", "not closed on its line"),
        ("x = f'a'", "1:5", "plain quotes"),
        ("x = 1.2.3", "1:5", "not a number"),
        ("x = 0x1f", "1:5", "not a number"),
        ("x = 1 if y", "1:11", "else is missing"),
        ("  x = 1", "1:3", "indented"),
        ("x = 1\n  y = 2", "2:3", "indented"),
        ("def f(x) -> float:\n    return x", "1:7", "x: Symbols[float]"),
        ("def f(x: float):\n    return x", "1:16", "what f gives"),
        ("def f(x: float) -> float:\n    y = x", "1:1", "needs a return"),
        ("def f(x: float) -> float:\n    return x\n    y = x", "3:5", "nothing can follow"),
        ("def f(x: float = 1, y: float) -> float:\n    return x", "1:21", "no default"),
        ("def f(*x: float) -> float:\n    return x", "1:7", "fixed list"),
        ("def f(x: float) -> float:\n\treturn x", "2:1", "spaces, not tabs"),
        ("def f() -> float:\n    def g() -> float: return 1\n    return 1", "2:5", "inside"),
        ("f(x=1, 2)", "1:8", "go before"),
        ("f(x=1, x=2)", "1:8", "given twice"),
        ("f(*x)", "1:3", "instead of using *"),
        ("return 1", "1:1", "last line of a function"),
        ("@f\ndef g() -> float:\n    return 1", "1:1", "decorators"),
        ("naïve = 1", "1:1", "a to z"),
        ("x = " + "(" * 100 + "1" + ")" * 100, None, "too deeply"),
        ("x = 1" + " + 1" * 5000, None, "too long"),
        ("x = f" + "()" * 5000, None, "too long"),
    ],
)  # fmt: skip
def test_mistakes_are_explained_where_they_are(script, where, why):
    with pytest.raises(ValueError) as problem:
        tree(script)
    first = str(problem.value).splitlines()[0]
    assert why in first
    if where:
        assert first.startswith(f"script:{where}: ")


def test_all_problems_are_reported_with_their_lines():
    with pytest.raises(ValueError) as problem:
        tree("a = 1 +\nb = 2\nwhile b:\n    c = $\nd = b ^ 2\n")
    text = str(problem.value)
    assert text.startswith("script:4:9:")  # what is no word at all comes first, and alone
    with pytest.raises(ValueError) as problem:
        tree("a = 1 +\nb = 2\nwhile b:\n    c = 1\n    d = [\n1]\ne = b ^ 2\n")
    assert str(problem.value) == (
        "script:1:8: a value is missing before the end of the line\n"
        "    a = 1 +\n"
        "           ^\n"
        "script:3:1: while cannot be used here: there are no loops: write the lines out, or a "
        "function for what repeats\n"
        "    while b:\n"
        "    ^\n"
        "script:7:7: ^ cannot be used here: for a power, write **\n"
        "    e = b ^ 2\n"
        "          ^"
    )
