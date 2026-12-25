//! What a model remembers from one decision to the next.
//!
//! A recipe names the layers whose newest values are saved. The next decision reads them back as
//! `memory.NAME`, and each decision so far counts as one bar.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::recipe::Per;
use crate::{Model, Result};

/// How inputs refer to it. No pipe or layer can have this name.
pub(crate) const MEMORY: &str = "memory";

/// Saved values. Empty before the first decision.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Memory {
    /// The columns of what is kept per symbol. Another version may trade other symbols.
    symbols: Vec<String>,
    /// By name: one row for each decision, oldest first.
    values: BTreeMap<String, Vec<Vec<Option<f64>>>>,
}

/// Saved values by name and column, newest first: how layers read them.
pub(crate) type Recalled = BTreeMap<String, Vec<Vec<f64>>>;

impl Memory {
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn to_text(&self) -> String {
        serde_json::to_string(self).expect("numbers and names are always valid JSON")
    }

    pub fn from_text(text: &str) -> Result<Memory> {
        serde_json::from_str(text).map_err(|e| format!("the memory cannot be read: {e}").into())
    }

    /// The part that a model uses, lined up with its own symbols. Whatever is not there begins
    /// with its starting value.
    pub(crate) fn recall(&self, model: &Model) -> Recalled {
        let place: BTreeMap<&str, usize> =
            self.symbols.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
        let recall = |(name, saved): (&String, &crate::Saved)| {
            let (width, columns): (usize, Vec<Option<usize>>) = match saved.per {
                Per::Market => (1, vec![Some(0)]),
                Per::Symbol => {
                    let old = |symbol: &String| place.get(symbol.as_str()).copied();
                    (self.symbols.len(), model.universe().iter().map(old).collect())
                }
            };
            let rows = self.values.get(name).filter(|rows| rows.iter().all(|r| r.len() == width));
            let rows = rows.map_or(&[][..], |rows| rows);
            let column = |old: Option<usize>| match old {
                Some(old) if !rows.is_empty() => {
                    rows.iter().rev().map(|row| row[old].unwrap_or(f64::NAN)).collect()
                }
                _ => vec![saved.start.unwrap_or(f64::NAN)],
            };
            (name.clone(), columns.into_iter().map(column).collect())
        };
        model.recipe().memory.iter().map(recall).collect()
    }

    /// What was recalled and the newest values, no more than later decisions look back at.
    pub(crate) fn save(
        model: &Model,
        recalled: Recalled,
        layers: &BTreeMap<String, Vec<f64>>,
    ) -> Memory {
        let mut values = BTreeMap::new();
        for (name, columns) in recalled {
            let newest = &layers[&model.recipe().memory[&name].layer];
            let old = columns.iter().map(Vec::len).max().unwrap_or(0);
            let keep = model.plan().memory[&name].min(old + 1);
            let known = |v: f64| v.is_finite().then_some(v);
            let row = |age: usize| match age {
                0 => newest.iter().map(|v| known(*v)).collect(),
                _ => columns.iter().map(|c| c.get(age - 1).and_then(|v| known(*v))).collect(),
            };
            values.insert(name, (0..keep).rev().map(row).collect());
        }
        let symbols = if values.is_empty() { vec![] } else { model.universe().to_vec() };
        Memory { symbols, values }
    }
}
