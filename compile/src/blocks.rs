//! Blocks: layers that are written once and used several times, with other settings.
//!
//! They are only a way of writing. Each use is replaced by the layers themselves before anything is
//! checked, so files and the runner know nothing of them. The layer `mean` of a use called `slow`
//! becomes `slow.mean`, and the block's output becomes `slow` itself.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::memory::MEMORY;
use crate::{Problems, Result};

/// So that blocks that use blocks cannot grow without end.
const MOST_LAYERS: usize = 10_000;
const DEEPEST: usize = 20;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Block {
    /// Settings that every use has to give, and those it may give.
    #[serde(default)]
    needs: Vec<String>,
    #[serde(default)]
    defaults: Map<String, Value>,
    layers: Map<String, Value>,
    #[serde(default)]
    memory: Map<String, Value>,
    /// The layer that goes by the name of the use.
    #[serde(default)]
    output: Option<String>,
}

/// Whether a recipe has blocks, or tries to use one.
pub fn used(recipe: &Value) -> bool {
    let uses = |layer: &Value| layer.get("block").is_some();
    let layers = recipe.get("layers").and_then(Value::as_object);
    recipe.get("blocks").is_some() || layers.is_some_and(|l| l.values().any(uses))
}

/// The same recipe without blocks.
pub fn expand(mut recipe: Value) -> Result<Value> {
    let Some(whole) = recipe.as_object_mut() else { return Ok(recipe) };
    let mut out = Expanded::default();
    if let Some(blocks) = whole.remove("blocks") {
        let Value::Object(blocks) = blocks else {
            return Err("blocks has to be a table".to_string().into());
        };
        for (name, block) in blocks {
            match serde_json::from_value(block) {
                Ok(block) => drop(out.blocks.insert(name, block)),
                Err(e) => out.problems.push(format!("block {name:?}: {e}")),
            }
        }
    }
    for (name, block) in &out.blocks {
        out.problems.extend(block.problems().into_iter().map(|p| format!("block {name:?}: {p}")));
    }
    if !out.problems.is_empty() {
        return Err(Problems(out.problems));
    }
    let Some(Value::Object(layers)) = whole.remove("layers") else {
        return Err("recipe: it has no layers".to_string().into());
    };
    let blocks = std::mem::take(&mut out.blocks);
    for (name, layer) in layers {
        out.add(&blocks, name, layer, &mut vec![]);
    }

    // References to a layer that got the name of its use.
    let aliases = &out.aliases;
    let known = |name: &str| -> String {
        let mut name = name;
        while let Some(other) = aliases.get(name) {
            name = other;
        }
        name.to_string()
    };
    let mut layers = Map::new();
    for (name, mut layer) in out.layers {
        in_references(&mut layer, &known);
        if layers.insert(known(&name), layer).is_some() {
            out.problems.push(format!("layer {:?}: there are two of them", known(&name)));
        }
    }
    let mut memory = match whole.remove("memory") {
        Some(Value::Object(memory)) => memory,
        Some(_) => return Err("memory has to be a table".to_string().into()),
        None => Map::new(),
    };
    for (name, saved) in out.memory {
        if memory.insert(name.clone(), saved).is_some() {
            out.problems.push(format!("memory {name:?}: there are two of them"));
        }
    }
    for saved in memory.values_mut() {
        in_text(saved.get_mut("layer"), &known);
    }
    in_text(whole.get_mut("output").and_then(|o| o.get_mut("weights")), &known);
    if !out.problems.is_empty() {
        return Err(Problems(out.problems));
    }
    whole.insert("layers".into(), Value::Object(layers));
    if !memory.is_empty() {
        whole.insert("memory".into(), Value::Object(memory));
    }
    Ok(recipe)
}

impl Block {
    fn problems(&self) -> Vec<String> {
        let mut found = vec![];
        let known: Vec<&String> = self.needs.iter().chain(self.defaults.keys()).collect();
        let parts = self.layers.values().chain(self.memory.values());
        let text: Vec<String> = parts.map(Value::to_string).collect();
        let used: BTreeSet<&str> = text.iter().flat_map(|t| mentions(t)).collect();
        for name in self.needs.iter().filter(|n| self.defaults.contains_key(*n)) {
            found.push(format!("{name:?} is in needs and in defaults"));
        }
        if known.iter().any(|n| *n == "block") {
            found.push("\"block\" cannot be a setting".into());
        }
        for name in known.iter().filter(|n| !used.contains(n.as_str())) {
            found.push(format!("no layer uses its setting \"${name}\""));
        }
        for name in used.iter().filter(|u| !known.iter().any(|n| n == *u)) {
            found.push(format!("\"${name}\" is neither in needs nor in defaults"));
        }
        if let Some(output) = self.output.iter().find(|o| !self.layers.contains_key(*o)) {
            found.push(format!("output: it has no layer {output:?}"));
        }
        found
    }
}

#[derive(Default)]
struct Expanded {
    blocks: BTreeMap<String, Block>,
    layers: Vec<(String, Value)>,
    memory: Vec<(String, Value)>,
    aliases: BTreeMap<String, String>,
    problems: Vec<String>,
}

impl Expanded {
    /// Adds a layer, or the layers of a block if it uses one. `inside` lists the blocks around it.
    fn add(
        &mut self,
        blocks: &BTreeMap<String, Block>,
        name: String,
        layer: Value,
        inside: &mut Vec<String>,
    ) {
        if self.layers.len() >= MOST_LAYERS {
            if self.layers.len() == MOST_LAYERS {
                self.problems.push(format!("its blocks give more than {MOST_LAYERS} layers"));
                self.layers.push((name, layer));
            }
            return;
        }
        let place = format!("layer {name:?}");
        let Some(wanted) = layer.get("block") else {
            self.layers.push((name, layer));
            return;
        };
        let Some((wanted, block)) = wanted.as_str().and_then(|w| blocks.get_key_value(w)) else {
            return self.problems.push(format!("{place}: there is no block {wanted}"));
        };
        if inside.contains(wanted) || inside.len() >= DEEPEST {
            let path = inside.join(", ");
            return self
                .problems
                .push(format!("{place}: block {wanted:?} is inside itself: {path}"));
        }
        if name.contains('-') {
            let why = "its layers can be in formulas, where '-' means minus";
            return self
                .problems
                .push(format!("{place}: use no '-' in the name of a block: {why}"));
        }
        let mut settings = block.defaults.clone();
        for (key, value) in layer.as_object().expect("it has a key").clone() {
            if key == "block" {
                continue;
            }
            if !block.needs.contains(&key) && !block.defaults.contains_key(&key) {
                let known: Vec<_> =
                    block.needs.iter().chain(block.defaults.keys()).cloned().collect();
                let known = known.join(", ");
                self.problems.push(format!(
                    "{place}: block {wanted:?} has no setting {key:?}; it has {known}"
                ));
                continue;
            }
            settings.insert(key, value);
        }
        let missing: Vec<_> = block.needs.iter().filter(|n| !settings.contains_key(*n)).collect();
        if !missing.is_empty() {
            return self.problems.push(format!("{place}: block {wanted:?} needs {missing:?}"));
        }

        // First the block's own names, and then the settings, whose names are from outside.
        let own = |reference: &str| -> String {
            let (head, rest) = reference.split_once('.').unwrap_or((reference, ""));
            if block.layers.contains_key(head) {
                return format!("{name}.{reference}");
            }
            if head == MEMORY && block.memory.contains_key(rest) {
                return format!("{MEMORY}.{name}.{rest}");
            }
            reference.to_string()
        };
        let mut fill = |value: &mut Value| {
            if let Err(e) = fill(value, &settings, false) {
                self.problems.push(format!("{place}: block {wanted:?}: {e}"));
            }
        };
        let mut layers = vec![];
        for (inner, layer) in &block.layers {
            let mut layer = layer.clone();
            in_references(&mut layer, &own);
            fill(&mut layer);
            layers.push((format!("{name}.{inner}"), layer));
        }
        for (saved, what) in &block.memory {
            let mut what = what.clone();
            in_text(what.get_mut("layer"), &own);
            fill(&mut what);
            self.memory.push((format!("{name}.{saved}"), what));
        }
        if let Some(output) = &block.output {
            self.aliases.insert(format!("{name}.{output}"), name.clone());
        }
        inside.push(wanted.clone());
        for (name, layer) in layers {
            self.add(blocks, name, layer, inside);
        }
        inside.pop();
    }
}

fn in_text(value: Option<&mut Value>, change: &dyn Fn(&str) -> String) {
    if let Some(Value::String(text)) = value {
        // A setting stands for a name from outside.
        if !text.starts_with('$') {
            *text = change(text);
        }
    }
}

/// Changes every name of an input in a layer.
fn in_references(layer: &mut Value, change: &dyn Fn(&str) -> String) {
    fn all(value: &mut Value, change: &dyn Fn(&str) -> String) {
        match value {
            Value::Array(values) => values.iter_mut().for_each(|v| all(v, change)),
            Value::Object(values) => values.values_mut().for_each(|v| all(v, change)),
            _ => in_text(Some(value), change),
        }
    }
    let Some(layer) = layer.as_object_mut() else { return };
    let block = layer.contains_key("block");
    let formula = layer.get("type").is_some_and(|t| t == "formula");
    for (key, value) in layer {
        match key.as_str() {
            "type" | "block" => {}
            "value" if formula => {
                if let Value::String(text) = value {
                    *text = in_formula(text, change);
                }
            }
            // Any setting of a block may be the name of a layer.
            "of" | "among" | "by" => all(value, change),
            _ if block => all(value, change),
            _ => {}
        }
    }
}

/// Splits a formula into names, and what is between them. Settings start with "$".
fn words(text: &str) -> Vec<&str> {
    let part = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'.';
    let bytes = text.as_bytes();
    let (mut words, mut start) = (vec![], 0);
    for at in 1..=bytes.len() {
        // "$" begins a new word, and the word goes on after it.
        let ends = at == bytes.len()
            || bytes[at] == b'$'
            || part(bytes[at]) != (part(bytes[at - 1]) || bytes[at - 1] == b'$');
        if ends && text.is_char_boundary(at) {
            words.push(&text[start..at]);
            start = at;
        }
    }
    words
}

fn in_formula(text: &str, change: &dyn Fn(&str) -> String) -> String {
    let name = |w: &str| w.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_');
    words(text).iter().map(|w| if name(w) { change(w) } else { w.to_string() }).collect()
}

/// The settings that a text mentions, such as `$fast`.
fn mentions(text: &str) -> impl Iterator<Item = &str> {
    text.split('$').skip(1).map(|rest| &rest[..setting(rest)])
}

/// How long the name of a setting at the start of a text is.
fn setting(text: &str) -> usize {
    let part = |c: char| c.is_ascii_alphanumeric() || c == '_';
    text.find(|c| !part(c)).unwrap_or(text.len())
}

/// Puts settings in the place of their names. One that is all of a text can be of any type.
fn fill(
    value: &mut Value,
    settings: &Map<String, Value>,
    formula: bool,
) -> std::result::Result<(), String> {
    match value {
        Value::Array(values) => values.iter_mut().try_for_each(|v| fill(v, settings, false)),
        Value::Object(values) => {
            let formula = values.get("type").is_some_and(|t| t == "formula");
            values.iter_mut().try_for_each(|(k, v)| fill(v, settings, formula && k == "value"))
        }
        Value::String(text) if text.contains('$') => {
            let find = |name: &str| {
                settings.get(name).ok_or(format!("\"${name}\" is neither in needs nor in defaults"))
            };
            if let Some(name) = text.strip_prefix('$').filter(|n| setting(n) == n.len()) {
                let found = find(name)?;
                if !formula || found.is_string() {
                    *value = found.clone();
                    return Ok(());
                }
            }
            let mut parts = text.split('$');
            let mut out = parts.next().unwrap_or_default().to_string();
            for part in parts {
                let (name, rest) = part.split_at(setting(part));
                let given = match find(name)? {
                    Value::String(text) => text.clone(),
                    Value::Array(_) | Value::Object(_) => {
                        return Err(format!(
                            "\"${name}\" is a list or table, so it cannot be part of a text"
                        ))
                    }
                    other => other.to_string(),
                };
                let plain = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '.';
                // Whatever is more than a name or a number stays together.
                match formula && !given.chars().all(plain) {
                    true => out.push_str(&format!("({given})")),
                    false => out.push_str(&given),
                }
                out.push_str(rest);
            }
            *text = out;
            Ok(())
        }
        _ => Ok(()),
    }
}
