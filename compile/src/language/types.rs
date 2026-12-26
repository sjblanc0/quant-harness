//! The types that a script can write.

use std::fmt;

use super::syntax::{Expr, What};
use super::Fault;
use crate::recipe::Per;

#[derive(Debug, Clone, PartialEq)]
pub enum Type {
    /// `Symbols[...]` or `Market[...]`: values that change while the model runs.
    Values {
        per: Per,
        truth: bool,
    },
    Weights,
    Risk,
    Factors,
    // Known when compiling.
    Whole,
    Number,
    Truth,
    Text,
    /// Something trained, by the type of its layer. Empty if that is not known yet.
    Trained(&'static str),
    Pipe,
    Several(Vec<Type>),
}

pub const TRAINED: &[(&str, &str)] = &[
    ("Trees", "trees"),
    ("Linear", "linear"),
    ("Network", "network"),
    ("States", "states"),
    ("Custom", "custom"),
];

const KNOWN: &str = "Symbols[float], Symbols[bool], Market[float], Market[bool], Weights, Risk, \
                     Factors, Trees, Linear, Network, States, Custom, Pipe, int, float, bool or str";

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Type::Values { per, truth } => {
                let per = if *per == Per::Symbol { "Symbols" } else { "Market" };
                return write!(f, "{per}[{}]", if *truth { "bool" } else { "float" });
            }
            Type::Weights => "Weights",
            Type::Risk => "Risk",
            Type::Factors => "Factors",
            Type::Whole => "int",
            Type::Number => "float",
            Type::Truth => "bool",
            Type::Text => "str",
            Type::Trained(kind) => {
                TRAINED.iter().find(|(_, k)| k == kind).map_or("a trained model", |(name, _)| name)
            }
            Type::Pipe => "Pipe",
            Type::Several(types) => {
                let types: Vec<_> = types.iter().map(Type::to_string).collect();
                return write!(f, "tuple[{}]", types.join(", "));
            }
        })
    }
}

/// Reads a type as it is written. `tuple[...]` is only for what a function gives.
pub fn read(expr: &Expr, result: bool) -> Result<Type, Fault> {
    let wrong = |why: String| Err(Fault::new(expr.place, why));
    match &expr.what {
        What::Name(name) => Ok(match name.as_str() {
            "Weights" => Type::Weights,
            "Risk" => Type::Risk,
            "Factors" => Type::Factors,
            "int" => Type::Whole,
            "float" => Type::Number,
            "bool" => Type::Truth,
            "str" => Type::Text,
            "Pipe" => Type::Pipe,
            "Symbols" | "Market" => {
                return wrong(format!("write {name}[float] or {name}[bool]"));
            }
            _ => match TRAINED.iter().find(|(known, _)| known == name) {
                Some((_, kind)) => Type::Trained(kind),
                None => return wrong(format!("there is no type {name}; use {KNOWN}")),
            },
        }),
        What::Index(base, inner) => {
            let What::Name(base) = &base.what else { return wrong(format!("use {KNOWN}")) };
            let per = match base.as_str() {
                "Symbols" => Per::Symbol,
                "Market" => Per::Market,
                "tuple" if result => {
                    let parts = match &inner.what {
                        What::Tuple(parts) => &parts[..],
                        _ => std::slice::from_ref(&**inner),
                    };
                    let types: Result<Vec<_>, _> = parts.iter().map(|p| read(p, false)).collect();
                    return Ok(Type::Several(types?));
                }
                "tuple" => return wrong("only a function can give several values".into()),
                _ => return wrong(format!("there is no type {base}[...]; use {KNOWN}")),
            };
            match &inner.what {
                What::Name(of) if of == "float" => Ok(Type::Values { per, truth: false }),
                What::Name(of) if of == "bool" => Ok(Type::Values { per, truth: true }),
                _ => wrong(format!("write {base}[float] or {base}[bool]")),
            }
        }
        _ => wrong(format!("use {KNOWN}")),
    }
}
