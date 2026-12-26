"""Writes a recipe as a script, so that every test of a recipe also tests the language."""

from __future__ import annotations

import ast
import inspect
import json
import re
from keyword import iskeyword
from pathlib import Path
from typing import Any

import strata
from strata._strata import words

NAME = re.compile(r"[A-Za-z_]\w*")
SOURCES = {"portfolio": "account", "clock": "now"}
WORD = re.compile(r"[A-Za-z_][\w.]*|[\d.]+(?:e[+-]?\d+)?|[<>=!]=|\S")


class CannotWrite(Exception):
    """The recipe has something with no counterpart, such as a layer that is called `rank`."""


def script(model: strata.Model) -> str:
    about = json.loads(model.describe())
    recipe = about["recipe"]
    memory = recipe.get("memory", {})
    trained_names = {data["name"] for data in about["data"]}
    saved = {what["layer"]: what for what in memory.values()}

    def name(text: str, layer: bool = False) -> str:
        if not NAME.fullmatch(text) or iskeyword(text):
            raise CannotWrite(f"{text} is not a name")
        taken = text in words() or (layer and text in trained_names)
        return text + "_" * taken

    def value(of: Any) -> str:
        if not isinstance(of, str):
            return repr(of)
        if of in recipe["layers"]:
            return name(of, layer=True)
        head, _, field = of.partition(".")
        if head == "group":
            return name(field)
        if head == "memory":
            start = memory[field].get("start")
            more = "" if start is None else f", start={start!r}"
            return f"previous({name(memory[field]['layer'], True)}{more})"
        source = recipe["pipes"][head].get("from")
        return f"{SOURCES.get(source) or name(head)}.{field}" if field else name(head)

    lines = []
    if data := about["data"]:
        pairs = [(d["name"], name(d["name"])) for d in data]
        if any(a != b for a, b in pairs):
            raise CannotWrite("trained data is given by its name")
        lines.append(f"from trained import {', '.join(a for a, _ in pairs)}")
    header = {k: recipe[k] for k in ("name", "decide", "flat_from") if recipe.get(k)}
    header |= {"universe": about["universe"], "through": about["through"]}
    lines.append(f"model({_named(header)})")
    for key, pipe in recipe["pipes"].items():
        if "from" not in pipe:
            fields = "".join(f"{field!r}, " for field in pipe["fields"])
            lines.append(f"{name(key)} = pipe({fields}{_named(pipe, 'fields')})")
    for key, group in recipe.get("groups", {}).items():
        if isinstance(group, list):
            lines.append(f"{name(key)} = group({', '.join(map(repr, group))})")
    for key, group in recipe.get("groups", {}).items():
        if not isinstance(group, list):
            others = group["except"]
            others = [others] if isinstance(others, str) else others
            lines.append(f"{name(key)} = not ({' or '.join(map(name, others))})")

    for key in about["plan"]["order"]:
        layer = dict(recipe["layers"][key])
        kind, of = layer.pop("type"), layer.pop("of")
        inputs = [of] if isinstance(of, str) else of
        features = layer.pop("features", None)
        if isinstance(inputs, dict):
            given = [f"{k}={value(v)}" for k, v in inputs.items()]
        else:
            given = [value(v) for v in inputs]
            optional = {"exposures": (2, "usual"), "capped": (1, "total")}.get(kind)
            if optional and len(given) > optional[0]:
                given[-1] = f"{optional[1]}={given[-1]}"
        for choice in ("among", "by"):
            if choice in layer:
                test = " != 0" if choice == "among" else ""
                given.append(f"{choice}={value(layer.pop(choice))}{test}")
        trained = layer.pop("data", None)
        if trained is not None:
            trained = [trained] if isinstance(trained, str) else trained
            names = features or [v.rpartition(".")[2] for v in inputs]
            given = [f"{name(n)}={value(v)}" for n, v in zip(names, inputs, strict=True)]
            called = trained[0] if len(trained) == 1 else f"[{', '.join(trained)}]"
            text = f"{called}({', '.join(given)}, {_named(layer)})"
        elif kind == "formula":
            text = _formula(layer.pop("value"), value)
        elif kind == "fill":
            text = f"first({given[0]}, {layer.pop('value')!r})"
        elif kind in ("ratio", "difference"):
            text = f"{given[0]} {'/' if kind == 'ratio' else '-'} {given[1]}"
        else:
            called = {"return": "change"}.get(kind, kind)
            settings = _named({k: v for k, v in layer.items() if v is not None and k != "width"})
            width = f", width={layer['width']}" if "width" in layer and kind[:3] != "log" else ""
            text = f"{called}({', '.join(filter(None, [*given, settings]))}{width})"
            if kind[:3] == "log":
                text = text if "width" not in layer else f"float32({text})"
        if kind in ("formula", "fill", "ratio", "difference") and layer.get("width") == 32:
            text = f"float32({text})"
        per = saved[key]["per"] if key in saved else None
        note = {"symbol": ": Symbols[float]", "market": ": Market[float]", None: ""}[per]
        lines.append(f"{name(key, True)}{note} = {text}")
    lines.append(f"output(weights={name(recipe['output']['weights'], True)})")
    return "\n".join(lines) + "\n"


def _named(values: dict, *without: str) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in values.items() if k not in without)


def _formula(text: str, value) -> str:
    """Python's way to write a formula: ** for a power, and a value that depends on a condition."""
    words = WORD.findall(text)
    functions = set()

    def group(at: int) -> tuple[list[str], int]:
        """The parts between commas, from after an opening bracket."""
        parts, now = [], ""
        while words[at] != ")":
            if words[at] == ",":
                parts, now, at = [*parts, now], "", at + 1
                continue
            piece, at = one(at)
            now += f" {piece}"
        return [*parts, now], at + 1

    def one(at: int) -> tuple[str, int]:
        word, after = words[at], words[at + 1] if at + 1 < len(words) else ""
        if word == "if":
            (condition, yes, no), at = group(at + 2)
            return f"(({yes}) if {condition} else ({no}))", at
        if word == "(" or (after == "(" and word[0].isalpha() and word not in ("and", "or", "not")):
            functions.add(word)
            parts, at = group(at + (1 if word == "(" else 2))
            return f"{'' if word == '(' else word}({', '.join(parts)})", at
        if word[0].isalpha() and word not in ("and", "or", "not", "nan"):
            return value(word), at + 1
        return {"^": "**"}.get(word, word), at + 1

    out, at = [], 0
    while at < len(words):
        piece, at = one(at)
        out.append(piece)
    return " ".join(out)


def stubs() -> dict[str, Any]:
    """What `strata stubs` declares."""
    text, code = strata.cli(["stubs"])
    assert code == 0
    names: dict[str, Any] = {}
    exec(text, names)
    return names | names["__annotations__"]


def check_calls(text: str, names: dict[str, Any]) -> None:
    """Every call of a built-in function has arguments that its declaration knows."""
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            function = names.get(node.func.id)
            if inspect.isfunction(function):
                named = {keyword.arg: 0 for keyword in node.keywords}
                inspect.signature(function).bind(*node.args, **named)


def follow_the_guide(guide: str, folder: Path) -> list[str]:
    """Do what docs/compiling-models.md says: write its files, compile, and run the rest."""
    first, network = guide.split("## PyTorch networks")
    done: dict[str, Any] = {}
    for block in re.findall(r"```(?:python|sh)\n(.*?)```", first, re.S):
        if name := re.match(r"# (\S+\.(?:strata|py))\n", block):
            (folder / name[1]).write_text(block)
        elif block.startswith("strata compile"):
            said, code = strata.cli(block.split()[1:])
            assert code == 0, said
        elif not block.startswith(("strata", "pip")):
            exec(block, done)
    return re.findall(r"```python\n(.*?)```", network, re.S)
