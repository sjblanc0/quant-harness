//! The built-in names as Python declarations, so that editors know them.

use std::fmt::Write;

use super::functions::{self, ACCOUNT, CLOCK};
use super::types::TRAINED;
use crate::formula::{ANY, FUNCTIONS};
use crate::layers::{Allows, Gives, Kind, Takes, KINDS};

const HEAD: &str = r#"# The built-in names of Strata scripts, for editors. Made by `strata stubs`; do not edit.
# Editors only use this for names, help and completion. The compiler checks the types.

from collections.abc import Sequence
from typing import Any, Generic, TypeVar

_T = TypeVar("_T")

class _Values(Generic[_T]):
    def __add__(self, other: Any) -> Any: ...
    def __radd__(self, other: Any) -> Any: ...
    def __sub__(self, other: Any) -> Any: ...
    def __rsub__(self, other: Any) -> Any: ...
    def __mul__(self, other: Any) -> Any: ...
    def __rmul__(self, other: Any) -> Any: ...
    def __truediv__(self, other: Any) -> Any: ...
    def __rtruediv__(self, other: Any) -> Any: ...
    def __mod__(self, other: Any) -> Any: ...
    def __rmod__(self, other: Any) -> Any: ...
    def __pow__(self, other: Any) -> Any: ...
    def __rpow__(self, other: Any) -> Any: ...
    def __lt__(self, other: Any) -> Any: ...
    def __le__(self, other: Any) -> Any: ...
    def __gt__(self, other: Any) -> Any: ...
    def __ge__(self, other: Any) -> Any: ...
    def __neg__(self) -> Any: ...
    def __pos__(self) -> Any: ...

class Symbols(_Values[_T]):
    """One value per symbol."""

class Market(_Values[_T]):
    """One value for the market."""

class Weights(Symbols[float]):
    """A portfolio: what output takes."""

class Risk:
    """How the symbols move together, from covariance."""

class Factors:
    """How much each symbol moves with each factor."""

class Pipe:
    """An input with several fields."""
    def __getattr__(self, field: str) -> Any: ...

"#;

const DECLARATIONS: &str = r#"
nan: float
"""A missing value."""

def model(
    *,
    name: str,
    decide: str,
    flat_from: str = ...,
    universe: Sequence[str] = ...,
    through: str = ...,
) -> None:
    """Name, schedule, symbols and training date of the model."""

def output(weights: Weights) -> None:
    """The target weights of the model."""

def pipe(
    *fields: str,
    per: str,
    every: str,
    gaps: str = ...,
    if_missing: str = ...,
    max_age: str = ...,
    history: str = ...,
) -> Pipe:
    """An input: its fields, per "symbol" or "market", and the length of its bars."""

def group(*symbols: str | Sequence[str]) -> Symbols[bool]:
    """A set of symbols."""

def previous(x: _T, start: float = ...) -> _T:
    """The value of x at the last decision. x can be defined further down."""

def float32(x: _T) -> _T:
    """The same, rounded to 32 bits."""
"#;

/// A file for the editor: `__builtins__.pyi`.
pub fn stubs() -> String {
    let mut out = HEAD.to_string();
    for (name, kind) in TRAINED {
        let about = Kind::find(kind).map_or("", |k| k.about);
        let call = "def __call__(self, *features: Any, **named: Any) -> Any: ...";
        let _ = writeln!(out, "class {name}:\n    \"\"\"{about}\"\"\"\n    {call}\n");
    }
    for (class, name, fields) in
        [("_Account", "account", &[&["weight"], ACCOUNT].concat()[..]), ("_Now", "now", CLOCK)]
    {
        let _ = writeln!(out, "class {class}:");
        for field in fields {
            let kind = if *field == "weight" { "Symbols" } else { "Market" };
            let _ = writeln!(out, "    {field}: {kind}[float]");
        }
        let _ = writeln!(out, "\n{name}: {class}\n");
    }
    out.push_str(DECLARATIONS.trim_start());
    for (name, count, _) in FUNCTIONS.iter().filter(|(name, ..)| *name != "if") {
        let takes = match *count {
            ANY => "*values: Any".to_string(),
            1 => "x: Any, /".into(),
            count => {
                let names = ["x", "low", "high"].iter().take(count);
                names.map(|n| format!("{n}: Any")).collect::<Vec<_>>().join(", ") + ", /"
            }
        };
        let _ = writeln!(out, "\ndef {name}({takes}) -> Any: ...");
    }
    for kind in KINDS {
        if functions::layer(functions::called(kind.name)).is_some() {
            out.push_str(&layer(kind));
        }
    }
    out
}

fn layer(kind: &Kind) -> String {
    let inputs = functions::inputs(kind);
    let mut takes = vec![];
    if inputs.any {
        takes.push("*x: Any".to_string());
    }
    let optional = |required: bool| if required { "" } else { " = ..." };
    let named = matches!(kind.takes, Takes::Named(_));
    let (first, later): (Vec<_>, Vec<_>) = if named {
        inputs.names.iter().partition(|(_, required)| *required)
    } else {
        inputs.names.iter().partition(|(name, _)| *name != "usual" && *name != "total")
    };
    takes.extend(first.iter().map(|(name, _)| format!("{name}: Any")));
    let (mut settings, mut rest) = (vec![], vec![]);
    for setting in kind.settings {
        let of = match setting.allows {
            Allows::Whole(_) | Allows::Width => "int",
            Allows::Word(_) | Allows::Formula => "str",
            Allows::Shrink => "float | str",
            Allows::Share | Allows::Number | Allows::Size | Allows::Fraction => "float",
            Allows::Correlation => "float",
        };
        let text = format!("{}: {of}{}", setting.key, optional(setting.required));
        let second = setting.required && settings.is_empty() && later.is_empty() && !inputs.any;
        if second {
            settings.push(text);
        } else {
            rest.push(text);
        }
    }
    takes.extend(settings);
    if !inputs.any {
        takes.push("*".into());
    }
    takes.extend(later.iter().map(|(name, _)| format!("{name}: Any = ...")));
    rest.sort_by_key(|text| text.ends_with("..."));
    takes.extend(rest);
    if kind.takes_among() {
        takes.push("among: Any = ...".into());
    }
    if kind.takes_by() {
        takes.push("by: Any = ...".into());
    }
    takes.push("width: int = ...".into());
    let gives = match kind.gives {
        Gives::Weights => "Weights",
        Gives::Risk => "Risk",
        Gives::Factors => "Factors",
        _ => "Any",
    };
    let (name, about) = (functions::called(kind.name), kind.about);
    let mut about = about.to_string();
    about[..1].make_ascii_uppercase();
    let takes = takes.join(", ");
    format!("\ndef {name}({takes}) -> {gives}:\n    \"\"\"{about}.\"\"\"\n")
}
