//! Checks that pipes and layers fit together, and works out what follows from them.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::data::Data;
use crate::layers::{Blanks, Gives, Kind, Settings, Slot, Takes, Wants};
use crate::memory::MEMORY;
use crate::recipe::{
    Gaps, Given, Group, IfMissing, Inputs, Layer, Per, Pipe, Recipe, Source as From,
};
use crate::{units, Problems, Result};

/// What the compiler works out from a recipe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    /// Every layer, after the layers it uses.
    pub order: Vec<String>,
    pub pipes: BTreeMap<String, PipePlan>,
    /// By name: how many decisions are remembered.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub memory: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipePlan {
    /// How many of its newest bars a decision uses.
    pub bars: usize,
    /// Set if a layer reads whole sessions: this many finished ones, and all of the current one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sessions: Option<usize>,
    /// Every layer that depends on it, directly or through others.
    pub feeds: Vec<String>,
}

/// One layer, ready to run: everything is looked up and checked.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    pub name: String,
    pub kind: &'static Kind,
    pub settings: Settings,
    pub inputs: Vec<Input>,
    /// What each input is for, if the layer takes them by name.
    pub slots: Vec<&'static str>,
    /// Which symbols it compares, and what has to be equal.
    pub among: Option<Input>,
    pub by: Option<Input>,
    pub data: Vec<String>,
    pub per: Per,
    /// The pipe whose bars it steps through, if it can be looked back over.
    pub pipe: Option<String>,
    /// Made of groups and numbers only, so it is the same for every bar.
    pub constant: bool,
    /// How many of its newest values are needed.
    pub rows: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Input {
    Field(String, String),
    Memory(String),
    /// For every symbol, 1 if it is in the group and 0 if not.
    Group(Vec<f64>),
    /// The same for every symbol and bar.
    Number(f64),
    /// An earlier step.
    Step(usize),
}

/// What a pipe with `from = "clock"` can have. Days of the week count from Monday, which is 0,
/// and sessions from a fixed day long ago.
const CLOCK: &[&str] = &["sessions", "minutes", "weekday", "day", "month", "year", "days"];

/// The most bars of one pipe that a decision may need.
const MOST_BARS: usize = 1_000_000;

type Kinds<'a> = BTreeMap<&'a str, (&'static Kind, Settings)>;

enum Source<'a> {
    Pipe(&'a str, Vec<&'a str>),
    Layer(&'a str),
    Memory(&'a str),
    Group(&'a str),
    Number(f64),
}

/// How a recipe gives an input.
enum Asked<'a> {
    Name(&'a str),
    Number(f64),
}

/// What flows between layers.
#[derive(Clone, PartialEq)]
struct Flow {
    per: Per,
    weights: bool,
    blank: bool,
    /// The pipe whose bars it steps through. None if there is only a newest value.
    pipe: Option<String>,
    /// Every symbol has the same bars.
    same_bars: bool,
    /// The same for every bar, so it goes with any pipe.
    constant: bool,
    /// Set if it has more than one value per symbol, which only some layers understand.
    matrix: Option<Wants>,
}

/// How inputs refer to a group.
const GROUP: &str = "group";

pub fn check(
    recipe: &Recipe,
    trained: &BTreeMap<String, Data>,
    universe: &[String],
) -> Result<(Plan, Vec<Step>)> {
    let mut problems = vec![];
    let mut note = |place: &str, problem: String| problems.push(format!("{place}: {problem}"));

    if let Err(e) = units::name(&recipe.name) {
        note("name", e);
    }
    if let Err(e) = units::schedule(&recipe.decide) {
        note("recipe", e);
    }
    if let Some(Err(e)) = recipe.flat_from.as_deref().map(units::anchor) {
        note("recipe", format!("flat_from = {e}"));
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
            Some(Ok(_)) if step.is_some() => note(
                &place,
                "max_age is for irregular data: a regular pipe only ever uses the bar that just ended".into(),
            ),
            _ => {}
        }
        match pipe.history.as_deref().map(units::duration) {
            Some(Err(e)) => note(&place, format!("history = {e}")),
            Some(Ok(_)) if step.is_some() => note(
                &place,
                "history is for irregular data: how many bars are needed follows from the layers"
                    .into(),
            ),
            _ => {}
        }
        if let Err(e) = built_in(pipe) {
            note(&place, e);
        }
        if pipe.gaps == Gaps::Keep && step.is_none() {
            note(&place, "gaps is for regular data".into());
        }
        if recipe.layers.keys().any(|layer| layer.split('.').next() == Some(name)) {
            note(&place, "a layer has the same name".into());
        }
    }
    for word in [MEMORY, GROUP] {
        for (kind, taken) in [
            ("pipe", recipe.pipes.contains_key(word)),
            ("layer", recipe.layers.keys().any(|l| l.split('.').next() == Some(word))),
        ] {
            if taken {
                note(&format!("{kind} {word:?}"), "the name is reserved".into());
            }
        }
    }
    let mut groups: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for name in recipe.groups.keys() {
        let place = format!("group {name:?}");
        if let Err(e) = units::name(name) {
            note(&place, e);
        }
        match members(recipe, name, universe) {
            Ok(found) => drop(groups.insert(name, found)),
            Err(e) => note(&place, e),
        }
    }

    // What each layer uses. Later checks need all of this to be right.
    let mut sources: BTreeMap<&str, Vec<Source>> = BTreeMap::new();
    let mut kinds: Kinds = BTreeMap::new();
    let mut used: BTreeSet<&str> = BTreeSet::from([recipe.output.weights.as_str()]);
    let mut fields: BTreeSet<(&str, &str)> = BTreeSet::new();
    let mut data: BTreeSet<&str> = BTreeSet::new();
    let mut recalled: BTreeSet<&str> = BTreeSet::new();
    let mut grouped: BTreeSet<&str> = BTreeSet::new();
    for group in recipe.groups.values() {
        if let Group::Except(rest) = group {
            grouped.extend(rest.except.list().iter().map(String::as_str));
        }
    }
    for (name, saved) in &recipe.memory {
        let place = format!("memory {name:?}");
        if let Err(e) = units::path(name) {
            note(&place, e);
        }
        if saved.start.is_some_and(|start| !start.is_finite()) {
            note(&place, "start should be a number; leave it out for a missing value".into());
        }
        match recipe.layers.get_key_value(&saved.layer) {
            Some((layer, _)) => drop(used.insert(layer)),
            None => note(&place, format!("there is no layer {:?}", saved.layer)),
        }
    }
    for (name, layer) in &recipe.layers {
        let place = format!("layer {name:?}");
        if let Err(e) = units::path(name) {
            note(&place, e);
        }
        let kind = match Kind::find(&layer.kind) {
            Ok(kind) => kind,
            Err(e) => {
                note(&place, e);
                continue;
            }
        };
        match kind.read(layer) {
            Ok(settings) => drop(kinds.insert(name, (kind, settings))),
            Err(e) => note(&place, e),
        }
        let of = layer.of.list();
        let count = match kind.takes {
            Takes::One | Takes::Field | Takes::Pipe(_) => of.len() == 1,
            Takes::Two => of.len() == 2,
            Takes::TwoOrThree => of.len() == 2 || of.len() == 3,
            Takes::Four => of.len() == 4,
            Takes::OneOrTwo => of.len() == 1 || of.len() == 2,
            Takes::Any => !of.is_empty(),
            Takes::Named(_) => true,
        };
        let named = named(kind, layer).unwrap_or_else(|e| {
            note(&place, e);
            vec![]
        });
        if !count && matches!(layer.of, Inputs::Names(_)) {
            note(&place, format!("{} cannot take {} inputs", kind.name, of.len()));
        }
        for (word, given, fits) in
            [("among", &layer.among, kind.takes_among()), ("by", &layer.by, kind.takes_by())]
        {
            if given.is_some() && !fits {
                note(&place, format!("{} does not take {word:?}", kind.name));
            }
        }
        let mut found = vec![];
        let choice =
            layer.among.iter().chain(&layer.by).map(|name| (Asked::Name(name), Takes::One));
        let listed = of.iter().map(|name| (Asked::Name(name), kind.takes));
        let named = named.into_iter().map(|(_, given)| match given {
            Given::Input(name) => (Asked::Name(name), Takes::One),
            Given::Number(n) => (Asked::Number(*n), Takes::One),
        });
        for (asked, takes) in listed.chain(named).chain(choice) {
            let reference = match asked {
                Asked::Name(name) => name,
                Asked::Number(n) => {
                    found.push(Source::Number(n));
                    continue;
                }
            };
            let (head, field) = match reference.split_once('.') {
                _ if recipe.layers.contains_key(reference) => (reference, None),
                Some((head, field)) => (head, Some(field)),
                None => (reference, None),
            };
            let wanted = match takes {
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
                        Ok(Source::Pipe(head, wanted.to_vec()))
                    }
                }
                (Some(pipe), Some(field), None) => {
                    if pipe.fields.iter().any(|f| f == field) {
                        fields.insert((head, field));
                        Ok(Source::Pipe(head, vec![field]))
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
                (_, _, None) if head == GROUP && takes != Takes::Field => {
                    match recipe.groups.get_key_value(field.unwrap_or_default()) {
                        Some((group, _)) => {
                            grouped.insert(group);
                            Ok(Source::Group(group))
                        }
                        None => Err(format!("there is no {reference:?}")),
                    }
                }
                (_, _, None) if head == MEMORY && takes != Takes::Field => {
                    let field = field.unwrap_or_default();
                    match recipe.memory.get_key_value(field) {
                        Some((saved, _)) => {
                            recalled.insert(saved);
                            Ok(Source::Memory(saved))
                        }
                        None => Err(format!("nothing is saved as {reference:?}")),
                    }
                }
                (None, None, _) if takes == Takes::Field => {
                    Err(format!("{} takes a pipe's field, not {reference:?}", kind.name))
                }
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
        if let Some(features) = &layer.features {
            if !kind.trained || features.len() != of.len() {
                note(&place, "features names the inputs of trained data, one by one".into());
            }
        }
        for file in files {
            data.insert(file);
            match trained.get(file) {
                None => note(&place, format!("no data was given for {file:?}")),
                Some(given) if given.kind() != kind.name => note(
                    &place,
                    format!(
                        "{file:?} is for a layer of type {:?}, not {:?}",
                        given.kind(),
                        kind.name
                    ),
                ),
                Some(given) => {
                    let features = layer.features.as_deref().unwrap_or(of);
                    if let Err(e) = given.fits(features) {
                        note(&place, e);
                    }
                    if let Data::States(states) = given {
                        let state = layer.settings.get("state").and_then(|s| s.as_u64());
                        if state.is_some_and(|s| s >= states.count() as u64) {
                            let last = states.count() - 1;
                            note(&place, format!("state: {file:?} has states 0 to {last}"));
                        }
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
    for name in recipe.memory.keys().filter(|n| !recalled.contains(n.as_str())) {
        note(&format!("memory {name:?}"), "no layer uses it".into());
    }
    for name in recipe.groups.keys().filter(|n| !grouped.contains(n.as_str())) {
        note(&format!("group {name:?}"), "no layer uses it".into());
    }
    for name in recipe.layers.keys().filter(|n| !used.contains(n.as_str())) {
        note(&format!("layer {name:?}"), "nothing uses it".into());
    }
    for name in trained.keys().filter(|n| !data.contains(n.as_str())) {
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
    let flows = flow(recipe, &order, &sources, &kinds)?;
    plan(recipe, &order, &sources, &groups, kinds, flows)
}

/// The inputs of a layer that takes them by name, in the order of its slots. Empty for others.
fn named<'a>(
    kind: &Kind,
    layer: &'a Layer,
) -> std::result::Result<Vec<(&'static Slot, &'a Given)>, String> {
    let slots = match (kind.takes, &layer.of) {
        (Takes::Named(slots), Inputs::Named(_)) => slots,
        (Takes::Named(slots), Inputs::Names(_)) => {
            let needed = slots.iter().filter(|s| s.required).map(|s| format!("{} = ...", s.name));
            let needed = needed.collect::<Vec<_>>().join(", ");
            return Err(format!("{} takes inputs by name, such as of = {{ {needed} }}", kind.name));
        }
        (_, Inputs::Named(_)) => return Err(format!("{} takes a list of inputs", kind.name)),
        _ => return Ok(vec![]),
    };
    let Inputs::Named(given) = &layer.of else { unreachable!("just matched") };
    if let Some(extra) = given.keys().find(|k| !slots.iter().any(|s| s.name == *k)) {
        let known: Vec<_> = slots.iter().map(|s| s.name).collect();
        let known = known.join(", ");
        return Err(format!("{} has no input {extra:?}; it has {known}", kind.name));
    }
    if let Some(slot) = slots.iter().find(|s| s.required && !given.contains_key(s.name)) {
        return Err(format!("{} needs the input {:?}", kind.name, slot.name));
    }
    let finite = |given: &Given| !matches!(given, Given::Number(n) if !n.is_finite());
    if let Some((name, _)) = given.iter().find(|(_, g)| !finite(g)) {
        return Err(format!("{name} has to be a finite number"));
    }
    Ok(slots.iter().filter_map(|s| Some((s, given.get(s.name)?))).collect())
}

/// For every symbol, 1 if it is in the group and 0 if not.
fn members(
    recipe: &Recipe,
    name: &str,
    universe: &[String],
) -> std::result::Result<Vec<f64>, String> {
    let listed = |symbols: &[String]| match symbols.iter().find(|s| !universe.contains(s)) {
        Some(stranger) => Err(format!("the model does not trade {stranger:?}")),
        None if symbols.is_empty() => Err("it has no symbols".into()),
        None => Ok(universe.iter().map(|s| f64::from(u8::from(symbols.contains(s)))).collect()),
    };
    let others = match &recipe.groups[name] {
        Group::Symbols(symbols) => return listed(symbols),
        Group::Except(rest) => rest.except.list(),
    };
    let mut found = vec![1.0; universe.len()];
    for other in others {
        let Some(Group::Symbols(symbols)) = recipe.groups.get(other) else {
            return Err(format!("except takes groups that list their symbols, not {other:?}"));
        };
        found.iter_mut().zip(listed(symbols)?).for_each(|(rest, other)| *rest -= *rest * other);
    }
    if !found.contains(&1.0) {
        return Err("no symbol is left for it".into());
    }
    Ok(found)
}

/// Pipes that whoever runs the model fills come in a few forms.
fn built_in(pipe: &Pipe) -> std::result::Result<(), String> {
    let (from, forms): (_, &[(Per, &[&str])]) = match pipe.from {
        From::Feed => return Ok(()),
        From::Portfolio => {
            ("portfolio", &[(Per::Symbol, &["weight"]), (Per::Market, &["equity", "cash"])])
        }
        From::Clock => ("clock", &[(Per::Market, CLOCK)]),
    };
    if pipe.every != "irregular" || pipe.max_age.is_some() || pipe.history.is_some() {
        return Err(format!(
            "from = {from:?} goes with every = \"irregular\", and no max_age or history"
        ));
    }
    let known = forms.iter().find(|(per, _)| *per == pipe.per).map_or(&[][..], |(_, f)| f);
    match pipe.fields.iter().find(|f| !known.contains(&f.as_str())) {
        None => Ok(()),
        Some(field) => {
            let has = forms.iter().map(|(per, fields)| {
                let per = if *per == Per::Symbol { "symbol" } else { "market" };
                format!("{} with per = {per:?}", fields.join(", "))
            });
            let has = has.collect::<Vec<_>>().join("; ");
            Err(format!("from = {from:?} has no field {field:?} like this; it has {has}"))
        }
    }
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
            _ => None,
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

/// Whether a layer that looks back takes only the newest value of this input.
fn takes_newest(kind: &Kind, input: usize) -> bool {
    kind.name == "exposures" && input >= 2
}

/// Whether the bars of the two are the same moments. Those of two pipes are if both keep every bar
/// of the exchange.
fn in_step(recipe: &Recipe, a: &Flow, b: &Flow) -> bool {
    let every = |f: &Flow| {
        let pipe = recipe.pipes.get(f.pipe.as_ref()?)?;
        (pipe.gaps == Gaps::Keep).then(|| units::duration(&pipe.every).ok())?
    };
    a.pipe == b.pipe || (every(a).is_some() && every(a) == every(b))
}

/// Follow the kind of value each layer gets and gives.
fn flow(
    recipe: &Recipe,
    order: &[&str],
    sources: &BTreeMap<&str, Vec<Source>>,
    kinds: &Kinds,
) -> Result<BTreeMap<String, Flow>> {
    let mut problems = vec![];
    let mut flows: BTreeMap<String, Flow> = BTreeMap::new();
    for name in order {
        let (kind, settings) = &kinds[name];
        let inputs: Vec<Flow> = sources[name]
            .iter()
            .map(|source| match source {
                Source::Layer(layer) => flows[*layer].clone(),
                Source::Memory(name) => Flow {
                    per: recipe.memory[*name].per,
                    weights: false,
                    blank: true,
                    pipe: Some(MEMORY.to_string()),
                    same_bars: true,
                    constant: false,
                    matrix: None,
                },
                Source::Group(_) | Source::Number(_) => Flow {
                    per: match source {
                        Source::Group(_) => Per::Symbol,
                        _ => Per::Market,
                    },
                    weights: false,
                    blank: false,
                    pipe: None,
                    same_bars: true,
                    constant: true,
                    matrix: None,
                },
                Source::Pipe(name, _) => {
                    let pipe = &recipe.pipes[*name];
                    Flow {
                        per: pipe.per,
                        weights: false,
                        blank: pipe.if_missing == IfMissing::Blank || pipe.gaps == Gaps::Keep,
                        same_bars: pipe.gaps == Gaps::Keep,
                        // What the harness fills itself is only known for now.
                        pipe: (pipe.from == From::Feed).then(|| name.to_string()),
                        constant: false,
                        matrix: None,
                    }
                }
            })
            .collect();
        let mut note = |problem: String| problems.push(format!("layer {name:?}: {problem}"));
        let per_symbol = inputs.iter().any(|f| f.per == Per::Symbol);
        let layer = &recipe.layers[*name];
        let choices = usize::from(layer.among.is_some()) + usize::from(layer.by.is_some());
        let (own, choice) = inputs.split_at(inputs.len() - choices);
        // A symbol without a value there is just not compared.
        let blank =
            own.iter().any(|f| f.blank) || (layer.by.is_some() && choice.iter().any(|f| f.blank));
        // A layer steps through the bars of what changes from bar to bar.
        let stepped = || {
            let newest = |i: usize| takes_newest(kind, i);
            inputs
                .iter()
                .enumerate()
                .filter(move |(i, f)| !f.constant && !newest(*i))
                .map(|(_, f)| f)
        };
        let main = stepped().next().unwrap_or(&inputs[0]);
        let same = stepped().all(|f| in_step(recipe, main, f));
        let pipe = main.pipe.clone().filter(|_| same);
        if inputs.iter().any(|f| f.weights) && !kind.takes_weights {
            note(format!("{} cannot take weights", kind.name));
        }
        if kind.across_symbols && !per_symbol {
            note(format!("{} needs one value per symbol, not one for the market", kind.name));
        }
        if let Some(odd) = choice.iter().find(|f| f.per == Per::Market || f.weights) {
            let what = if odd.weights { "weights" } else { "one for the market" };
            note(format!("among and by take one value per symbol, not {what}"));
        }
        let slots = match kind.takes {
            Takes::Named(_) => named(kind, layer).unwrap_or_default(),
            _ => vec![],
        };
        for (i, input) in inputs.iter().enumerate() {
            let slot = slots.get(i).map(|(slot, _)| *slot);
            let wanted =
                slot.map(|s| s.wants).filter(|w| matches!(w, Wants::Risk | Wants::Factors));
            if input.matrix != wanted {
                let what =
                    slot.map_or(kind.name.to_string(), |s| format!("{}: {}", kind.name, s.name));
                note(match wanted {
                    Some(Wants::Risk) => format!("{what} takes a layer of type covariance"),
                    Some(_) => format!("{what} takes a layer of type factors or loadings"),
                    None => format!("{what} cannot take several values per symbol, as covariance, factors and loadings give"),
                });
            }
            if slot.is_some_and(|s| s.wants == Wants::Market) && input.per == Per::Symbol {
                note(format!("{}: {} is one value for the market", kind.name, slot.unwrap().name));
            }
        }
        if slots.iter().any(|(s, _)| s.name == "cost")
            && !slots.iter().any(|(s, _)| s.name == "held")
        {
            note("optimize: cost is for changes from held, which is not given".into());
        }
        if kind.name == "residual" && own.len() < 2 {
            note(
                "residual takes what to explain, and at least one input to explain it with".into(),
            );
        }
        if kind.name == "exposures" && (own[0].per != Per::Market || own[1].per != Per::Symbol) {
            note("exposures takes a series for the market, then one for each symbol".into());
        }
        if kind.lines_up() && pipe.is_some() && !main.same_bars {
            let what = "needs every symbol to have the same bars: gaps = \"keep\"";
            note(format!("{} {what}", kind.name));
        }
        if settings.together() && !per_symbol {
            note(format!("{} takes symbols together, but no input has any", kind.name));
        }
        if (settings.lookback() > 0 || kind.takes == Takes::Field) && pipe.is_none() {
            let why = if same {
                "but its input only has a newest value (layers that compare symbols have more \
                 if their pipe has gaps = \"keep\"; what combines the memory with a pipe never has)"
            } else {
                "so all of its inputs have to come from the same pipe, or from pipes with equal \
                 bars and gaps = \"keep\""
            };
            note(format!("{} looks back over bars, {why}", kind.name));
        }
        if kind.blanks == Blanks::Refuse && blank {
            note(format!(
                "{} cannot take missing values, and a pipe with if_missing = \"blank\" or the \
                 memory reaches it; first(x, 0) in a formula replaces them",
                kind.name
            ));
        }
        if settings.within_session() && pipe.as_deref() == Some(MEMORY) {
            note("the memory has no sessions, so within does not apply".into());
        }
        let irregular = |p: &String| recipe.pipes.get(p).is_some_and(|p| p.every == "irregular");
        if (settings.within_session() || kind.takes == Takes::Field)
            && pipe.as_ref().is_some_and(irregular)
        {
            note(format!("{} is about sessions, which irregular data does not have", kind.name));
        }
        let per = match kind.gives {
            Gives::Market if layer.by.is_none() => Per::Market,
            _ if per_symbol => Per::Symbol,
            _ => Per::Market,
        };
        let weights = kind.gives == Gives::Weights;
        let matrix = match kind.gives {
            Gives::Risk => Some(Wants::Risk),
            Gives::Factors => Some(Wants::Factors),
            _ => None,
        };
        let blank = match kind.name {
            "formula" => settings.formula().can_be_missing(&|i| inputs[i].blank),
            _ => blank && kind.blanks == Blanks::Pass,
        };
        // Such as `not hedges`.
        let constant = kind.name == "formula" && inputs.iter().all(|f| f.constant);
        let same_bars = pipe.is_some() && main.same_bars;
        let steps = !kind.newest_only && (same_bars || !kind.needs_same_bars);
        let pipe = pipe.filter(|_| steps);
        flows.insert(
            name.to_string(),
            Flow { per, weights, blank, pipe, same_bars, constant, matrix },
        );
    }
    for (name, saved) in &recipe.memory {
        if flows[&saved.layer].per != saved.per {
            let gives = if saved.per == Per::Market { "one per symbol" } else { "a single value" };
            problems.push(format!("memory {name:?}: layer {:?} gives {gives}", saved.layer));
        }
    }
    for (name, saved) in recipe.memory.iter().filter(|(_, s)| flows[&s.layer].matrix.is_some()) {
        problems.push(format!(
            "memory {name:?}: layer {:?} gives several values per symbol",
            saved.layer
        ));
    }
    let output = recipe.output.weights.as_str();
    if !flows[output].weights {
        problems.push(format!("output: layer {output:?} does not give weights"));
    }
    if problems.is_empty() {
        Ok(flows)
    } else {
        Err(Problems(problems))
    }
}

fn plan<'a>(
    recipe: &Recipe,
    order: &[&'a str],
    sources: &BTreeMap<&'a str, Vec<Source<'a>>>,
    groups: &BTreeMap<&str, Vec<f64>>,
    mut kinds: Kinds<'a>,
    mut flows: BTreeMap<String, Flow>,
) -> Result<(Plan, Vec<Step>)> {
    // From the output back: a layer needs as much of its input as its users need of it, and
    // whatever it looks back over.
    let mut layer_bars: BTreeMap<&str, usize> = BTreeMap::new();
    let mut pipe_bars: BTreeMap<&str, usize> = BTreeMap::new();
    let mut sessions: BTreeMap<&str, usize> = BTreeMap::new();
    let mut memory: BTreeMap<String, usize> = BTreeMap::new();
    for name in order.iter().rev() {
        let (kind, settings) = &kinds[name];
        let own = *layer_bars.entry(name).or_insert(1);
        let need = own + settings.lookback();
        if need > MOST_BARS {
            let problem = format!("layer {name:?}: it needs more than {MOST_BARS} bars");
            return Err(problem.into());
        }
        for (i, source) in sources[name].iter().enumerate() {
            let need = if takes_newest(kind, i) { own } else { need };
            let bars = match source {
                Source::Layer(layer) => layer_bars.entry(layer).or_default(),
                Source::Memory(name) => memory.entry(name.to_string()).or_default(),
                Source::Group(_) | Source::Number(_) => continue,
                Source::Pipe(pipe, _) => {
                    if kind.takes == Takes::Field {
                        let past = sessions.entry(pipe).or_default();
                        *past = settings.whole("sessions").unwrap_or(0).max(*past);
                    }
                    pipe_bars.entry(pipe).or_default()
                }
            };
            *bars = need.max(*bars);
        }
    }
    let pipes = recipe.pipes.keys().map(|pipe| {
        let mut reached: BTreeSet<&str> = BTreeSet::new();
        for name in order {
            let touched = sources[name].iter().any(|source| match source {
                Source::Layer(layer) => reached.contains(layer),
                Source::Pipe(p, _) => p == pipe,
                Source::Memory(_) | Source::Group(_) | Source::Number(_) => false,
            });
            if touched {
                reached.insert(name);
            }
        }
        let feeds = order.iter().filter(|n| reached.contains(*n)).map(|n| n.to_string()).collect();
        let sessions = sessions.get(pipe.as_str()).copied();
        (pipe.clone(), PipePlan { bars: pipe_bars[pipe.as_str()], sessions, feeds })
    });
    let order_of = order.iter().map(|n| n.to_string()).collect();
    let plan = Plan { order: order_of, pipes: pipes.collect(), memory };

    let place: BTreeMap<&str, usize> = order.iter().enumerate().map(|(i, n)| (*n, i)).collect();
    let steps = order.iter().map(|name| {
        let (kind, settings) = kinds.remove(name).expect("every layer has a kind");
        let flow = flows.remove(*name).expect("every layer has a flow");
        let layer = &recipe.layers[*name];
        let inputs = sources[name].iter().flat_map(|source| match source {
            Source::Layer(layer) => vec![Input::Step(place[layer])],
            Source::Memory(name) => vec![Input::Memory(name.to_string())],
            Source::Group(name) => vec![Input::Group(groups[name].clone())],
            Source::Number(n) => vec![Input::Number(*n)],
            Source::Pipe(pipe, fields) => {
                fields.iter().map(|f| Input::Field(pipe.to_string(), f.to_string())).collect()
            }
        });
        let mut inputs: Vec<Input> = inputs.collect();
        let by = layer.by.as_ref().and_then(|_| inputs.pop());
        let among = layer.among.as_ref().and_then(|_| inputs.pop());
        let slots = named(kind, layer).unwrap_or_default();
        Step {
            slots: slots.iter().map(|(slot, _)| slot.name).collect(),
            name: name.to_string(),
            kind,
            settings,
            inputs,
            among,
            by,
            data: layer.data.as_ref().map_or(vec![], |d| d.list().to_vec()),
            per: flow.per,
            pipe: flow.pipe,
            constant: flow.constant,
            rows: layer_bars[name],
        }
    });
    let steps = steps.collect();
    Ok((plan, steps))
}
