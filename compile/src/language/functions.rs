//! The functions that a script can call, from the same tables as the rest of the compiler.

use crate::formula;
use crate::layers::{Kind, Takes, KINDS};

/// Layer types that are something else in a script, and what.
pub const INSTEAD: &[(&str, &str)] = &[
    ("ratio", "write a / b"),
    ("difference", "write a - b"),
    ("fill", "write first(x, 0)"),
    ("formula", "write the arithmetic itself"),
    ("trees", "import the trained model and call it: ranker(a, b)"),
    ("linear", "import the trained model and call it: ranker(a, b)"),
    ("network", "import the trained model and call it: ranker(a, b)"),
    ("states", "import the trained model and call it: regime(a, state=0, history=60)"),
    ("custom", "import the path of the code and call it: filter(a)"),
];

/// Everything else that has a meaning of its own.
pub const SPECIAL: &[&str] =
    &["account", "float32", "group", "memory", "model", "nan", "now", "output", "pipe", "previous"];

/// Values of the clock and the account, which need no pipe(...).
pub const CLOCK: &[&str] = &["sessions", "minutes", "weekday", "day", "month", "year", "days"];
pub const ACCOUNT: &[&str] = &["equity", "cash"];

/// The function for a type of layer. `return` is a word of Python.
pub fn called(kind: &'static str) -> &'static str {
    if kind == "return" {
        "change"
    } else {
        kind
    }
}

/// A layer with a function of its own. Logarithms are arithmetic.
pub fn layer(name: &str) -> Option<&'static Kind> {
    let own = |k: &&Kind| {
        called(k.name) == name
            && !INSTEAD.iter().any(|(kind, _)| *kind == k.name)
            && arithmetic(k.name).is_none()
    };
    KINDS.iter().find(own)
}

/// How many values a function of formulas takes. None if there is no such function.
pub fn arithmetic(name: &str) -> Option<usize> {
    let found = formula::FUNCTIONS.iter().find(|(known, ..)| *known == name && name != "if");
    found.map(|(_, count, _)| *count)
}

/// Every name that a script cannot give to something of its own.
pub fn words() -> Vec<&'static str> {
    const TYPES: &[&str] = &[
        "Symbols", "Market", "Weights", "Risk", "Factors", "Pipe", "int", "float", "bool", "str",
        "tuple",
    ];
    let mut words: Vec<_> = KINDS.iter().map(|k| called(k.name)).collect();
    words.extend(formula::FUNCTIONS.iter().map(|(name, ..)| *name).filter(|name| *name != "if"));
    words.extend(super::types::TRAINED.iter().map(|(name, _)| *name));
    words.extend(SPECIAL.iter().chain(TYPES));
    words.sort_unstable();
    words.dedup();
    words
}

/// Whether a word has a meaning in a script. Some layer types only have one in a recipe.
pub fn is_built_in(name: &str) -> bool {
    words().binary_search(&name).is_ok() && !INSTEAD.iter().any(|(kind, _)| *kind == name)
}

/// What an input of a layer is called, and whether it has to be given.
pub struct Inputs {
    pub names: Vec<(&'static str, bool)>,
    /// Any number of them, without names.
    pub any: bool,
}

pub fn inputs(kind: &Kind) -> Inputs {
    let given = |names: &[&'static str]| names.iter().map(|n| (*n, true)).collect();
    let names = match kind.takes {
        Takes::Any => return Inputs { names: vec![], any: true },
        Takes::Named(slots) => slots.iter().map(|s| (s.name, s.required)).collect(),
        Takes::One | Takes::Field => given(&["x"]),
        Takes::Pipe(_) => given(&["pipe"]),
        Takes::Two if kind.name == "rebalance" => given(&["new", "held"]),
        Takes::Two => given(&["x", "y"]),
        Takes::TwoOrThree => vec![("market", true), ("symbols", true), ("usual", false)],
        Takes::Four => given(&["score", "held", "enter", "stay"]),
        Takes::OneOrTwo => vec![("x", true), ("total", false)],
    };
    Inputs { names, any: false }
}
