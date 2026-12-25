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
    /// Whoever runs the model fills it with the weights held now.
    Portfolio,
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
    pub of: Names,
    /// Trained data. Several are averaged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Names>,
    #[serde(flatten)]
    pub settings: BTreeMap<String, Value>,
}

/// "a" or ["a", "b"].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Names {
    One(String),
    Many(Vec<String>),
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
