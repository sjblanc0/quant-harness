//! Recipes in these tests are TOML, which is easier to read and to change than JSON.

use std::collections::BTreeMap;

use strata::{Model, Result, Widths};

#[allow(dead_code)] // not every test file uses both
pub fn build(
    recipe: &str,
    data: &BTreeMap<String, Vec<u8>>,
    universe: Vec<String>,
    through: &str,
) -> Result<Model> {
    build_with(recipe, data, universe, through, &Widths::default())
}

pub fn build_with(
    recipe: &str,
    data: &BTreeMap<String, Vec<u8>>,
    universe: Vec<String>,
    through: &str,
    widths: &Widths,
) -> Result<Model> {
    let recipe: serde_json::Value = toml::from_str(recipe).expect("the recipe of a test is TOML");
    strata::build_with(&recipe.to_string(), data, universe, through, widths)
}
