//! Strata: layered trading models as one checked binary file.
//!
//! [`build`] turns a recipe and trained data into a [`Model`], [`Model::to_bytes`] and
//! [`Model::from_bytes`] move it to and from a file. Reading repeats every check that building
//! makes, so a file that could not have been compiled cannot be loaded either.

mod blocks;
mod bytes;
mod cli;
mod construct;
mod custom;
mod data;
mod file;
mod formula;
mod graph;
mod language;
mod layers;
mod matrix;
mod memory;
mod network;
mod normal;
mod recipe;
mod run;
mod states;
mod trees;
mod units;

use std::collections::BTreeMap;
use std::path::Path;
use std::{fmt, fs, process};

use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::Value;

pub use cli::{cli, cli_with, summary, Order, Said};
pub use custom::Custom;
pub use data::{Data, Linear};
pub use file::{Model, FORMAT};
pub use graph::{PipePlan, Plan};
#[doc(hidden)]
pub use language::syntax_of;
pub use language::{check, stubs, trained_kind, words, Checked, Given, Script, Supply};
pub use memory::Memory;
pub use network::{Network, Shape};
pub use recipe::{
    Except, Gaps, Group, IfMissing, Layer, Names, Output, Per, Pipe, Recipe, Saved, Source,
};
pub use run::{Feed, Outcome};
pub use states::States;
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

/// Compile a recipe, written in TOML or as JSON. `data` holds what its layers were trained to, by
/// name: LightGBM model text, a linear model or states as JSON, an ONNX network, or WebAssembly.
pub fn build(
    recipe: &str,
    data: &BTreeMap<String, Vec<u8>>,
    universe: Vec<String>,
    through: &str,
) -> Result<Model> {
    build_with(recipe, data, universe, through, &Widths::default())
}

/// How many bits the results of layers keep, 32 or 64, chosen when compiling.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Widths {
    /// For layers whose recipe does not say.
    pub all: Option<u64>,
    /// By layer; these replace what the recipe says.
    pub layers: BTreeMap<String, u64>,
}

/// The same as [`build`], with widths. The file records them like any other setting.
pub fn build_with(
    recipe: &str,
    data: &BTreeMap<String, Vec<u8>>,
    universe: Vec<String>,
    through: &str,
    widths: &Widths,
) -> Result<Model> {
    let mut recipe = read(recipe)?;
    if let Some(name) = widths.layers.keys().find(|name| !recipe.layers.contains_key(*name)) {
        return Err(format!("width: there is no layer {name:?}").into());
    }
    for (name, layer) in &mut recipe.layers {
        if let Some(bits) = widths.layers.get(name) {
            layer.settings.insert("width".into(), (*bits).into());
        } else if let Some(bits) = widths.all {
            layer.settings.entry("width".into()).or_insert(bits.into());
        }
    }
    let mut problems = vec![];
    let mut trained = BTreeMap::new();
    for (name, bytes) in data {
        match Data::read(bytes) {
            Ok(data) => drop(trained.insert(name.clone(), data)),
            Err(e) => problems.push(format!("data {name:?}: {e}")),
        }
    }
    if !problems.is_empty() {
        return Err(Problems(problems));
    }
    let model = Model::new(recipe, trained, universe, through.to_string())?;
    for (layer, runners) in model.runners() {
        for runner in runners {
            runner.check_separate().map_err(|e| format!("layer {layer:?}: {e}"))?;
        }
    }
    Ok(model)
}

fn read(recipe: &str) -> Result<Recipe> {
    let plain: Value = parse(recipe)?;
    if !blocks::used(&plain) {
        return parse(recipe); // again, because a problem then has a line
    }
    let recipe = blocks::expand(plain)?;
    let layers = recipe["layers"].as_object().into_iter().flatten();
    let wrong = layers.filter_map(|(name, layer)| {
        let problem = Layer::deserialize(layer).err()?;
        Some(format!("layer {name:?}: {problem}"))
    });
    let wrong: Vec<String> = wrong.collect();
    if !wrong.is_empty() {
        return Err(Problems(wrong));
    }
    serde_json::from_value(recipe).map_err(|e| format!("recipe: {e}").into())
}

/// A recipe as JSON, with the layers of its blocks in their place.
pub fn expand(recipe: &str) -> Result<String> {
    Ok(serde_json::to_string(&read(recipe)?).expect("a recipe is always valid JSON"))
}

fn parse<T: DeserializeOwned>(recipe: &str) -> Result<T> {
    if recipe.trim_start().starts_with('{') {
        return serde_json::from_str(recipe).map_err(|e| format!("recipe: {e}").into());
    }
    toml::from_str(recipe).map_err(|e| {
        let line = e.span().map(|at| recipe[..at.start].matches('\n').count() + 1);
        let place = line.map_or("recipe".to_string(), |line| format!("recipe, line {line}"));
        Problems::from(format!("{place}: {}", e.message().replace('\n', ", ")))
    })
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
