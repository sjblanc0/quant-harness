//! The types of values that change while a model runs. Scripts do not write them.

use std::fmt;

use crate::recipe::Per;

#[derive(Debug, Clone, PartialEq)]
pub enum Type {
    Values { per: Per, truth: bool },
    Weights,
    Risk,
    Factors,
}

/// Layers that can be trained, in recipes.
pub const TRAINED: &[&str] = &["trees", "linear", "network", "states", "custom"];

/// As in "x is one number per symbol".
impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Type::Values { per: Per::Symbol, truth: false } => "one number per symbol",
            Type::Values { per: Per::Symbol, truth: true } => "one condition per symbol",
            Type::Values { per: Per::Market, truth: false } => "one number for the market",
            Type::Values { per: Per::Market, truth: true } => "one condition for the market",
            Type::Weights => "a portfolio",
            Type::Risk => "a covariance matrix",
            Type::Factors => "a set of factor loadings",
        })
    }
}
