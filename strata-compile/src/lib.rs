//! Strata: layered trading models as one checked binary file.
//!
//! [`build`] turns a recipe and trained data into a [`Model`], [`Model::to_bytes`] and
//! [`Model::from_bytes`] move it to and from a file. Reading repeats every check that building
//! makes, so a file that could not have been compiled cannot be loaded either.

mod file;
mod graph;
mod layers;
mod recipe;
mod run;
mod trees;
mod units;

use std::collections::BTreeMap;
use std::path::Path;
use std::{fmt, fs, process};

pub use file::{Model, FORMAT};
pub use graph::{PipePlan, Plan};
pub use recipe::{IfMissing, Layer, Names, Output, Per, Pipe, Recipe};
pub use run::{Feed, Outcome};
pub use trees::{Forest, Transform, Tree};

/// Everything wrong with a recipe or a file, one line each.
#[derive(Debug, Clone, PartialEq)]
pub struct Problems(pub Vec<String>);

impl fmt::Display for Problems {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0.join("\n"))
    }
}

impl std::error::Error for Problems {}

impl From<String> for Problems {
    fn from(problem: String) -> Self {
        Problems(vec![problem])
    }
}

pub type Result<T> = std::result::Result<T, Problems>;

/// The name and meaning of every layer type.
pub fn layer_types() -> impl Iterator<Item = (&'static str, &'static str)> {
    layers::KINDS.iter().map(|k| (k.name, k.about))
}

/// Compile a recipe. `data` holds the trained files its layers name, as LightGBM model text.
pub fn build(
    recipe: &str,
    data: &BTreeMap<String, String>,
    universe: Vec<String>,
    through: &str,
) -> Result<Model> {
    let recipe: Recipe = toml::from_str(recipe).map_err(|e| {
        let line = e.span().map(|at| recipe[..at.start].matches('\n').count() + 1);
        let place = line.map_or("recipe".to_string(), |line| format!("recipe, line {line}"));
        Problems::from(format!("{place}: {}", e.message().replace('\n', ", ")))
    })?;
    let mut problems = vec![];
    let mut forests = BTreeMap::new();
    for (name, text) in data {
        match Forest::from_lightgbm(text) {
            Ok(forest) => drop(forests.insert(name.clone(), forest)),
            Err(e) => problems.push(format!("data {name:?}: {e}")),
        }
    }
    if !problems.is_empty() {
        return Err(Problems(problems));
    }
    Model::new(recipe, forests, universe, through.to_string())
}

/// Write a file in one step, so nobody ever reads half a model.
pub fn write(path: &Path, bytes: &[u8]) -> std::result::Result<(), String> {
    let part = path.with_extension(format!("{}.part", process::id()));
    let done = fs::write(&part, bytes).and_then(|()| fs::rename(&part, path));
    done.map_err(|e| {
        let _ = fs::remove_file(&part);
        format!("{}: {e}", path.display())
    })
}
