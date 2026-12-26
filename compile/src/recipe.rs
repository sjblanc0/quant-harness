//! What a person writes: pipes, layers and an output. See docs/strata-format.md.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub name: String,
    pub decide: String,
    /// From this moment of the session on, decide to hold nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flat_from: Option<String>,
    pub pipes: BTreeMap<String, Pipe>,
    pub layers: BTreeMap<String, Layer>,
    /// Named sets of symbols.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub groups: BTreeMap<String, Group>,
    /// What the next decision will know of this one, by name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub memory: BTreeMap<String, Saved>,
    pub output: Output,
}

/// A named input: what the data looks like, never where it comes from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pipe {
    pub fields: Vec<String>,
    pub per: Per,
    pub every: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_age: Option<String>,
    /// How far back to look for the earlier values of irregular data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history: Option<String>,
    #[serde(default)]
    pub if_missing: IfMissing,
    #[serde(default, skip_serializing_if = "Gaps::skipped")]
    pub gaps: Gaps,
    #[serde(default, skip_serializing_if = "Source::is_feed")]
    pub from: Source,
}

/// What a row without all of its values is to a symbol.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gaps {
    /// Not one of its bars: looking back passes over it.
    #[default]
    Skip,
    /// A bar with missing values, so that every symbol has the same bars.
    Keep,
}

impl Gaps {
    fn skipped(&self) -> bool {
        *self == Gaps::Skip
    }
}

/// Where a pipe's values come from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// A feed that the deployment connects.
    #[default]
    Feed,
    /// Whoever runs the model fills it with what is held now.
    Portfolio,
    /// Whoever runs the model fills it with the date and time of the decision.
    Clock,
}

impl Source {
    fn is_feed(&self) -> bool {
        *self == Source::Feed
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Per {
    Symbol,
    Market,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IfMissing {
    #[default]
    Wait,
    SkipSymbol,
    SkipDecision,
    Blank,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Layer {
    #[serde(rename = "type")]
    pub kind: String,
    pub of: Inputs,
    /// Only compare symbols for which this is true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub among: Option<String>,
    /// Only compare symbols that have the same value here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<String>,
    /// Trained data. Several are averaged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Names>,
    /// What the trained data calls the inputs, if not by their own names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features: Option<Vec<String>>,
    #[serde(flatten)]
    pub settings: BTreeMap<String, Value>,
}

/// Its symbols, or every symbol that is in none of the other groups it names.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged, expecting = "a group is a list of symbols, or except = ...")]
pub enum Group {
    Symbols(Vec<String>),
    Except(Except),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Except {
    pub except: Names,
}

/// A layer whose newest values are kept for later decisions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Saved {
    pub layer: String,
    pub per: Per,
    /// What the first decision finds, and a symbol that is new. Missing if it is left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<f64>,
}

/// "a" or ["a", "b"].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged, expecting = "write one name, or a list of names")]
pub enum Names {
    One(String),
    Many(Vec<String>),
}

/// Inputs in order, or each by the name of what it is for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged, expecting = "of takes an input, a list of them, or inputs by name")]
pub enum Inputs {
    Names(Names),
    Named(BTreeMap<String, Given>),
}

/// An input, or a number that is the same for all symbols.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged, expecting = "an input is the name of one, or a number")]
pub enum Given {
    Input(String),
    Number(f64),
}

impl Inputs {
    /// What is given in order. Empty if the inputs have names.
    pub fn list(&self) -> &[String] {
        match self {
            Inputs::Names(names) => names.list(),
            Inputs::Named(_) => &[],
        }
    }
}

impl Names {
    pub fn list(&self) -> &[String] {
        match self {
            Names::One(name) => std::slice::from_ref(name),
            Names::Many(names) => names,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    pub weights: String,
}
