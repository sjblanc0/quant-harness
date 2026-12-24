//! Checks that pipes and layers fit together, and works out what follows from them.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::layers::{Blanks, Gives, Kind, Takes};
use crate::recipe::{IfMissing, Per, Recipe};
use crate::trees::Forest;
use crate::{units, Problems, Result};

/// What the compiler works out from a recipe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    /// Every layer, after the layers it uses.
    pub order: Vec<String>,
    pub pipes: BTreeMap<String, PipePlan>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipePlan {
    /// How many of its newest bars a decision uses.
    pub bars: u64,
    /// Every layer that depends on it, directly or through others.
    pub feeds: Vec<String>,
}

enum Source<'a> {
    Pipe(&'a str),
    Layer(&'a str),
}

/// What flows between layers.
#[derive(Clone, PartialEq)]
struct Flow {
    per: Per,
    weights: bool,
    blank: bool,
    /// Seconds between bars. None if there is no regular step to look back over.
    step: Option<u64>,
}

pub fn check(recipe: &Recipe, forests: &BTreeMap<String, Forest>) -> Result<Plan> {
    let mut problems = vec![];
    let mut note = |place: &str, problem: String| problems.push(format!("{place}: {problem}"));

    if let Err(e) = units::name(&recipe.name) {
        note("name", e);
    }
    if let Err(e) = units::schedule(&recipe.decide) {
        note("recipe", e);
    }
    for (name, pipe) in &recipe.pipes {
        let place = format!("pipe {name:?}");
        for text in std::iter::once(name).chain(&pipe.fields) {
            if let Err(e) = units::name(text) {
                note(&place, e);
            }
        }
        let distinct: BTreeSet<_> = pipe.fields.iter().collect();
        if distinct.is_empty() || distinct.len() != pipe.fields.len() {
            note(&place, "fields must be a list without repeats".into());
        }
        let step = pipe_step(&pipe.every).unwrap_or_else(|e| {
            note(&place, format!("every = {e}, or \"irregular\""));
            None
        });
        match pipe.max_age.as_deref().map(units::duration) {
            Some(Err(e)) => note(&place, format!("max_age = {e}")),
            Some(Ok(age)) if step.is_some_and(|step| age < step) => {
                note(&place, "max_age is shorter than every, so its data is always too old".into())
            }
            _ => {}
        }
        if recipe.layers.contains_key(name) {
            note(&place, "a layer has the same name".into());
        }
    }

    // What each layer uses. Later checks need all of this to be right.
    let mut sources: BTreeMap<&str, Vec<Source>> = BTreeMap::new();
    let mut kinds: BTreeMap<&str, (&Kind, u64)> = BTreeMap::new();
    let mut used: BTreeSet<&str> = BTreeSet::from([recipe.output.weights.as_str()]);
    let mut fields: BTreeSet<(&str, &str)> = BTreeSet::new();
    let mut data: BTreeSet<&str> = BTreeSet::new();
    for (name, layer) in &recipe.layers {
        let place = format!("layer {name:?}");
        if let Err(e) = units::name(name) {
            note(&place, e);
        }
        let kind = match Kind::find(&layer.kind) {
            Ok(kind) => kind,
            Err(e) => {
                note(&place, e);
                continue;
            }
        };
        match kind.lookback(layer) {
            Ok(back) => drop(kinds.insert(name, (kind, back))),
            Err(e) => note(&place, e),
        }
        let of = layer.of.list();
        let count = match kind.takes {
            Takes::One | Takes::Pipe(_) => of.len() == 1,
            Takes::Two => of.len() == 2,
            Takes::Any => !of.is_empty(),
        };
        if !count {
            note(&place, format!("{} cannot take {} inputs", kind.name, of.len()));
        }
        let mut found = vec![];
        for reference in of {
            let (head, field) = match reference.split_once('.') {
                Some((head, field)) => (head, Some(field)),
                None => (reference.as_str(), None),
            };
            let wanted = match kind.takes {
                Takes::Pipe(wanted) => Some(wanted),
                _ => None,
            };
            let source = match (recipe.pipes.get(head), field, wanted) {
                (Some(pipe), None, Some(wanted)) => {
                    let missing = wanted.iter().find(|w| !pipe.fields.iter().any(|f| f == *w));
                    if let Some(missing) = missing {
                        Err(format!("pipe {head:?} has no field {missing:?}"))
                    } else {
                        fields.extend(wanted.iter().map(|w| (head, *w)));
                        Ok(Source::Pipe(head))
                    }
                }
                (Some(pipe), Some(field), None) => {
                    if pipe.fields.iter().any(|f| f == field) {
                        fields.insert((head, field));
                        Ok(Source::Pipe(head))
                    } else {
                        Err(format!("pipe {head:?} has no field {field:?}"))
                    }
                }
                (Some(_), None, None) => Err(format!(
                    "{head:?} is a whole pipe; name a field, such as \"{head}.{}\"",
                    recipe.pipes[head].fields.first().map_or("close", |f| f)
                )),
                (_, _, Some(wanted)) => Err(format!(
                    "{} takes a whole pipe with {}, not {reference:?}",
                    kind.name,
                    wanted.join(" and ")
                )),
                (None, None, _) if recipe.layers.contains_key(head) => {
                    used.insert(head);
                    Ok(Source::Layer(head))
                }
                _ => Err(format!("there is no pipe or layer {head:?}")),
            };
            match source {
                Ok(source) => found.push(source),
                Err(e) => note(&place, e),
            }
        }
        sources.insert(name, found);

        let files = layer.data.as_ref().map_or(&[][..], |d| d.list());
        if kind.trained == files.is_empty() {
            let word = if kind.trained { "needs" } else { "does not take" };
            note(&place, format!("{} {word} data", kind.name));
        }
        for file in files {
            data.insert(file);
            match forests.get(file) {
                None => note(&place, format!("no data was given for {file:?}")),
                Some(forest) => {
                    if let Err(e) = forest.fits(of) {
                        note(&place, e);
                    }
                }
            }
        }
    }

    for (name, pipe) in &recipe.pipes {
        for field in &pipe.fields {
            if !fields.contains(&(name.as_str(), field.as_str())) {
                note(&format!("pipe {name:?}"), format!("no layer uses its field {field:?}"));
            }
        }
    }
    for name in recipe.layers.keys().filter(|n| !used.contains(n.as_str())) {
        note(&format!("layer {name:?}"), "nothing uses it".into());
    }
    for name in forests.keys().filter(|n| !data.contains(n.as_str())) {
        note(&format!("data {name:?}"), "no layer uses it".into());
    }
    let output = recipe.output.weights.as_str();
    if !recipe.layers.contains_key(output) {
        note("output", format!("there is no layer {output:?}"));
    }
    if !problems.is_empty() {
        return Err(Problems(problems));
    }

    let order = sort(&sources)?;
    flow(recipe, &order, &sources, &kinds)?;
    Ok(plan(recipe, &order, &sources, &kinds))
}

fn pipe_step(every: &str) -> std::result::Result<Option<u64>, String> {
    if every == "irregular" {
        return Ok(None);
    }
    units::duration(every).map(Some)
}

fn sort<'a>(sources: &BTreeMap<&'a str, Vec<Source<'a>>>) -> Result<Vec<&'a str>> {
    let mut waiting: BTreeMap<&str, usize> = BTreeMap::new();
    let mut users: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (name, from) in sources {
        let layers = from.iter().filter_map(|s| match s {
            Source::Layer(l) => Some(*l),
            Source::Pipe(_) => None,
        });
        waiting.insert(name, 0);
        for layer in layers {
            *waiting.get_mut(name).unwrap() += 1;
            users.entry(layer).or_default().push(name);
        }
    }
    let mut ready: BTreeSet<&str> =
        waiting.iter().filter(|(_, n)| **n == 0).map(|(name, _)| *name).collect();
    let mut order = vec![];
    while let Some(name) = ready.pop_first() {
        order.push(name);
        for user in users.get(name).into_iter().flatten() {
            let left = waiting.get_mut(user).unwrap();
            *left -= 1;
            if *left == 0 {
                ready.insert(user);
            }
        }
    }
    if order.len() < sources.len() {
        let stuck: Vec<_> = sources.keys().filter(|n| !order.contains(n)).copied().collect();
        return Err(format!("layers depend on each other in a circle: {}", stuck.join(", ")).into());
    }
    Ok(order)
}

/// Follow the kind of value each layer gets and gives.
fn flow(
    recipe: &Recipe,
    order: &[&str],
    sources: &BTreeMap<&str, Vec<Source>>,
    kinds: &BTreeMap<&str, (&Kind, u64)>,
) -> Result<()> {
    let mut problems = vec![];
    let mut flows: BTreeMap<&str, Flow> = BTreeMap::new();
    for name in order {
        let (kind, back) = kinds[name];
        let inputs: Vec<Flow> = sources[name]
            .iter()
            .map(|source| match source {
                Source::Layer(layer) => flows[layer].clone(),
                Source::Pipe(pipe) => {
                    let pipe = &recipe.pipes[*pipe];
                    Flow {
                        per: pipe.per,
                        weights: false,
                        blank: pipe.if_missing == IfMissing::Blank,
                        step: pipe_step(&pipe.every).unwrap_or(None),
                    }
                }
            })
            .collect();
        let mut note = |problem: String| problems.push(format!("layer {name:?}: {problem}"));
        let per_symbol = inputs.iter().any(|f| f.per == Per::Symbol);
        let blank = inputs.iter().any(|f| f.blank);
        let step = inputs[0].step.filter(|_| inputs.iter().all(|f| f.step == inputs[0].step));
        if inputs.iter().any(|f| f.weights) {
            note(format!("{} cannot take weights", kind.name));
        }
        if kind.across_symbols && !per_symbol {
            note(format!("{} needs one value per symbol, not one for the market", kind.name));
        }
        if back > 0 && step.is_none() {
            note(format!("{} looks back over bars, but its input has no regular bars", kind.name));
        }
        if kind.blanks == Blanks::Refuse && blank {
            note(format!(
                "{} cannot take missing values, and a pipe with if_missing = \"blank\" reaches it",
                kind.name
            ));
        }
        let per = match kind.gives {
            Gives::Market => Per::Market,
            _ if per_symbol => Per::Symbol,
            _ => Per::Market,
        };
        let weights = kind.gives == Gives::Weights;
        flows
            .insert(name, Flow { per, weights, blank: blank && kind.blanks == Blanks::Pass, step });
    }
    let output = recipe.output.weights.as_str();
    if !flows[output].weights {
        problems.push(format!("output: layer {output:?} does not give weights"));
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(Problems(problems))
    }
}

fn plan(
    recipe: &Recipe,
    order: &[&str],
    sources: &BTreeMap<&str, Vec<Source>>,
    kinds: &BTreeMap<&str, (&Kind, u64)>,
) -> Plan {
    // From the output back: a layer needs as much of its input as its users need of it, and
    // whatever it looks back over.
    let mut layer_bars: BTreeMap<&str, u64> = BTreeMap::new();
    let mut pipe_bars: BTreeMap<&str, u64> = BTreeMap::new();
    for name in order.iter().rev() {
        let need = layer_bars.get(name).copied().unwrap_or(1) + kinds[name].1;
        for source in &sources[name] {
            let bars = match source {
                Source::Layer(layer) => layer_bars.entry(layer).or_default(),
                Source::Pipe(pipe) => pipe_bars.entry(pipe).or_default(),
            };
            *bars = need.max(*bars);
        }
    }
    let pipes = recipe.pipes.keys().map(|pipe| {
        let mut reached: BTreeSet<&str> = BTreeSet::new();
        for name in order {
            let touched = sources[name].iter().any(|source| match source {
                Source::Layer(layer) => reached.contains(layer),
                Source::Pipe(p) => p == pipe,
            });
            if touched {
                reached.insert(name);
            }
        }
        let feeds = order.iter().filter(|n| reached.contains(*n)).map(|n| n.to_string()).collect();
        (pipe.clone(), PipePlan { bars: pipe_bars[pipe.as_str()], feeds })
    });
    Plan { order: order.iter().map(|n| n.to_string()).collect(), pipes: pipes.collect() }
}
