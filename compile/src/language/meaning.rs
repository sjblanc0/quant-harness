//! What a script means: follows its lines, checks types, and collects the layers of a recipe.
//!
//! Nothing is computed here but fixed numbers. A value that changes while the model runs is a tree
//! of arithmetic on layers and fields, which becomes a formula once it needs a name.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use serde_json::{json, Map, Value as Json};

use super::functions::{self, ACCOUNT, CLOCK, INSTEAD, SPECIAL};
use super::syntax::{Argument, Does, Expr, Function, Imported, Statement, What};
use super::types::{self, Type};
use super::{syntax, Fault, Given, Place, Script, Supply};
use crate::formula::{Formula, ANY};
use crate::layers::{Gives, Kind, Takes, Wants};
use crate::recipe::Per;

/// Larger formulas are divided into several layers.
const LARGE: usize = 60;
const DEEP: usize = 20;
/// The most layers of a script, so that functions that call functions cannot fill the memory.
const MOST_LAYERS: usize = 10_000;

type Is<T> = Result<T, Fault>;

/// Finds another script by the name of its module: its file and text. None if it is not a script.
pub type Open<'a> = &'a dyn Fn(&str) -> Option<Result<(String, String), String>>;

#[derive(Debug, Clone)]
enum Value {
    Flow(Flow),
    Whole(i64),
    Number(f64),
    Truth(bool),
    Text(String),
    None,
    List(Vec<Value>),
    Pipe(usize),
    /// Trained data by name, averaged if there are several.
    Trained(Vec<String>, &'static str),
    Several(Vec<Value>),
    /// The script it is in, and what it is.
    Function(usize, Rc<Function>),
    /// Comes from Python, which was not run.
    Later,
    /// Something is wrong with it, which was already said.
    Broken,
}

/// Values that change while the model runs.
#[derive(Debug, Clone)]
struct Flow {
    tree: Tree,
    kind: Type,
}

#[derive(Debug, Clone, PartialEq)]
enum Tree {
    Number(f64),
    Of(Source),
    Call(&'static str, Vec<Tree>),
}

#[derive(Debug, Clone, PartialEq)]
enum Source {
    Layer(usize),
    Field(usize, String),
    Group(usize),
    Memory(usize),
}

impl Tree {
    fn size(&self) -> usize {
        match self {
            Tree::Call(_, parts) => 1 + parts.iter().map(Tree::size).sum::<usize>(),
            _ => 1,
        }
    }

    fn depth(&self) -> usize {
        match self {
            Tree::Call(_, parts) => 1 + parts.iter().map(Tree::depth).max().unwrap_or(0),
            _ => 1,
        }
    }

    fn sources<'a>(&'a self, found: &mut Vec<&'a Source>) {
        match self {
            Tree::Number(_) => {}
            Tree::Of(source) if found.contains(&source) => {}
            Tree::Of(source) => found.push(source),
            Tree::Call(_, parts) => parts.iter().for_each(|p| p.sources(found)),
        }
    }

    /// As a formula reads it.
    fn text(&self, name: &dyn Fn(&Source) -> String) -> String {
        match self {
            Tree::Number(n) if n.is_nan() => "nan".into(),
            Tree::Number(n) if *n < 0.0 => format!("(-{})", -n),
            Tree::Number(n) => n.to_string(),
            Tree::Of(source) => name(source),
            Tree::Call(sign, parts) => {
                let parts: Vec<_> = parts.iter().map(|p| p.text(name)).collect();
                match *sign {
                    "neg" => format!("(-{})", parts[0]),
                    "not" => format!("(not {})", parts[0]),
                    "+" | "-" | "*" | "/" | "%" | "^" | "<" | "<=" | ">" | ">=" | "==" | "!="
                    | "and" | "or" => format!("({} {sign} {})", parts[0], parts[1]),
                    _ => format!("{sign}({})", parts.join(", ")),
                }
            }
        }
    }
}

/// A layer before the names of its inputs are certain.
struct Draft {
    name: String,
    /// Empty if it depends on trained data that is not known.
    kind: &'static str,
    of: Of,
    among: Option<Source>,
    by: Option<Source>,
    data: Vec<String>,
    features: Vec<String>,
    settings: Map<String, Json>,
    gives: Gives,
    at: At,
}

enum Of {
    List(Vec<Source>),
    Named(Vec<(&'static str, Tree)>),
    Pipe(usize),
    Formula(Tree),
}

/// The script something is in, and where.
pub type At = (usize, Place);

#[derive(Default)]
struct Pipe {
    name: String,
    about: Map<String, Json>,
    fields: Vec<String>,
    used: BTreeSet<String>,
    market: bool,
    at: Option<At>,
    /// Belongs to another script, which may have more fields than this one needs.
    shared: bool,
}

struct Memory {
    name: String,
    /// Where to look for the value once everything there is defined.
    scope: usize,
    of: String,
    kind: Type,
    start: Option<f64>,
    layer: Option<usize>,
    at: At,
}

struct Known {
    value: Value,
    place: Place,
    used: bool,
}

/// The names of a script, or those inside one call of a function.
#[derive(Default)]
struct Scope {
    script: usize,
    names: BTreeMap<String, Known>,
    /// Goes before the names of its layers.
    prefix: String,
    /// Names that are defined further down, with their types if they say.
    later: BTreeMap<String, (Place, Option<Type>)>,
    /// Names in `previous`, which are used even if they are defined later.
    recalled: BTreeSet<String>,
    inside: bool,
}

#[derive(Default)]
pub struct Header {
    pub settings: Map<String, Json>,
    pub universe: Option<Vec<String>>,
    pub through: Option<String>,
    at: Option<At>,
}

pub struct Meaning<'a> {
    supply: &'a Supply,
    open: Open<'a>,
    pub scripts: Vec<Script>,
    /// By module: its scope.
    loaded: BTreeMap<String, usize>,
    loading: Vec<String>,
    scopes: Vec<Scope>,
    layers: Vec<Draft>,
    names: BTreeSet<String>,
    /// Layers that have the name of a line of the script. Others can still be renamed.
    bound: BTreeSet<usize>,
    pipes: Vec<Pipe>,
    groups: Vec<(String, Vec<String>, At)>,
    memory: Vec<Memory>,
    pub header: Header,
    output: Option<usize>,
    /// Whether there is an output, even if it depends on Python that was not run.
    ended: bool,
    calls: Vec<String>,
    /// Trained data that is used, and where each comes from.
    pub data: BTreeMap<String, Option<(String, String, usize)>>,
    pub faults: Vec<(usize, Fault)>,
    /// Modules that are Python, with the names to take from each.
    pub python: BTreeMap<String, BTreeSet<String>>,
    /// Whether anything depends on Python that was not run.
    pub waits: bool,
    pub unused: Vec<String>,
}

fn values(per: Per, truth: bool) -> Type {
    Type::Values { per, truth }
}

/// How to refer to an expression in a message.
fn said(expr: &Expr) -> String {
    match &expr.what {
        What::Name(name) => name.clone(),
        What::Field(of, name) => format!("{}.{name}", said(of)),
        What::Call(of, _) => format!("{}(...)", said(of)),
        _ => "this".into(),
    }
}

fn fault<T>(place: Place, why: impl Into<String>) -> Is<T> {
    Err(Fault::new(place, why))
}

impl Value {
    fn kind(&self) -> String {
        match self {
            Value::Flow(flow) => flow.kind.to_string(),
            Value::Whole(_) => "int".into(),
            Value::Number(_) => "float".into(),
            Value::Truth(_) => "bool".into(),
            Value::Text(_) => "str".into(),
            Value::None => "None".into(),
            Value::List(_) => "a list".into(),
            Value::Pipe(_) => "a whole pipe".into(),
            Value::Trained(_, kind) => Type::Trained(kind).to_string(),
            Value::Several(_) => "several values".into(),
            Value::Function(..) => "a function".into(),
            Value::Later | Value::Broken => "unknown".into(),
        }
    }

    fn number(&self) -> Option<f64> {
        match self {
            Value::Whole(n) => Some(*n as f64),
            Value::Number(n) => Some(*n),
            Value::Truth(yes) => Some(f64::from(u8::from(*yes))),
            _ => None,
        }
    }

    fn json(&self) -> Option<Json> {
        match self {
            Value::Whole(n) => Some(json!(n)),
            Value::Number(n) if n.is_finite() => Some(json!(n)),
            Value::Text(text) => Some(json!(text)),
            _ => None,
        }
    }

    fn read(json: &Json) -> Option<Value> {
        Some(match json {
            Json::Bool(yes) => Value::Truth(*yes),
            Json::Number(n) => match n.as_i64() {
                Some(n) => Value::Whole(n),
                None => Value::Number(n.as_f64()?),
            },
            Json::String(text) => Value::Text(text.clone()),
            Json::Array(parts) => {
                Value::List(parts.iter().map(Value::read).collect::<Option<_>>()?)
            }
            Json::Null | Json::Object(_) => return None,
        })
    }
}

impl<'a> Meaning<'a> {
    pub fn of(script: Script, supply: &'a Supply, open: Open<'a>) -> Self {
        let mut found = Meaning {
            supply,
            open,
            scripts: vec![],
            loaded: BTreeMap::new(),
            loading: vec![],
            scopes: vec![],
            layers: vec![],
            names: BTreeSet::new(),
            bound: BTreeSet::new(),
            pipes: vec![],
            groups: vec![],
            memory: vec![],
            header: Header::default(),
            output: None,
            ended: false,
            calls: vec![],
            data: BTreeMap::new(),
            faults: vec![],
            python: BTreeMap::new(),
            waits: false,
            unused: vec![],
        };
        found.script(script);
        if found.faults.is_empty() {
            let start = Place { line: 1, column: 1 };
            if found.header.at.is_none() {
                found.note(0, Fault::new(start, "a model starts with model(name=..., decide=...)"));
            } else if !found.ended {
                found.note(0, Fault::new(start, "a model ends with output(weights=...)"));
            }
        }
        found
    }

    fn note(&mut self, script: usize, fault: Fault) {
        // A function that is called twice has its problems twice.
        if !self.faults.contains(&(script, fault.clone())) {
            self.faults.push((script, fault));
        }
    }

    /// Follows a whole script, and gives its scope.
    fn script(&mut self, script: Script) -> usize {
        let number = self.scripts.len();
        let read = syntax::read(&script.text);
        self.scripts.push(script);
        let scope = self.scopes.len();
        self.scopes.push(Scope { script: number, ..Scope::default() });
        let statements = match read {
            Ok(statements) => statements,
            Err(faults) => {
                self.faults.extend(faults.into_iter().map(|f| (number, f)));
                return scope;
            }
        };
        self.look_ahead(scope, &statements);
        for statement in &statements {
            self.follow(scope, statement);
        }
        self.finish(scope);
        let whole = self.header.at.is_some() && self.ended;
        if number > 0 || !whole || !self.faults.is_empty() {
            return scope;
        }
        // Names in a function count as used, even if nothing calls it.
        let mut mentioned = BTreeSet::new();
        for statement in &statements {
            if let Does::Define(function) = &statement.does {
                function.body.iter().for_each(|s| mention(s, &mut mentioned));
                names_in(&function.result, &mut mentioned);
            }
        }
        self.unused(scope, &mentioned);
        scope
    }

    fn unused(&mut self, scope: usize, mentioned: &BTreeSet<String>) {
        let found = &self.scopes[scope];
        let script = found.script;
        let mut faults = vec![];
        for (name, known) in &found.names {
            if known.used || name.starts_with('_') || mentioned.contains(name) {
                continue;
            }
            match known.value {
                Value::Broken => {}
                Value::Function(..) => self.unused.push(name.clone()),
                _ => faults.push(Fault::new(known.place, format!("{name} is never used"))),
            }
        }
        faults.into_iter().for_each(|f| self.note(script, f));
    }

    fn look_ahead(&mut self, scope: usize, statements: &[Statement]) {
        for statement in statements {
            let Does::Assign { targets, kind, value } = &statement.does else { continue };
            let single = kind.as_ref().and_then(|k| types::read(k, false).ok());
            let several = match &value.what {
                What::Call(of, _) => match &of.what {
                    What::Name(function) => self.promises(scope, statements, function),
                    _ => None,
                },
                _ => None,
            };
            for (i, (name, place)) in targets.iter().enumerate() {
                let kind = match &several {
                    Some(Type::Several(types)) if targets.len() > 1 => types.get(i).cloned(),
                    Some(Type::Several(_)) => None,
                    Some(kind) if targets.len() == 1 => single.clone().or(Some(kind.clone())),
                    _ => single.clone(),
                };
                self.scopes[scope].later.entry(name.clone()).or_insert((*place, kind));
            }
        }
    }

    /// What a function says that it gives.
    fn promises(&self, scope: usize, statements: &[Statement], name: &str) -> Option<Type> {
        if let Some(kind) = functions::layer(name) {
            return (kind.gives == Gives::Weights).then_some(Type::Weights);
        }
        let here = statements.iter().find_map(|s| match &s.does {
            Does::Define(function) if function.name == name => Some(&function.gives),
            _ => None,
        });
        let known = || match self.find(scope, name) {
            Some((_, Known { value: Value::Function(_, function), .. })) => {
                types::read(&function.gives, true).ok()
            }
            _ => None,
        };
        here.map_or_else(known, |gives| types::read(gives, true).ok())
    }

    fn follow(&mut self, scope: usize, statement: &Statement) {
        let script = self.scopes[scope].script;
        let done = match &statement.does {
            Does::Define(function) => self.define(scope, function, statement.place),
            Does::Say(expr) => self.say(scope, expr),
            Does::Import { module, names } => {
                let done = self.import(scope, module, names, statement.place);
                if done.is_err() {
                    names.iter().for_each(|n| self.broken(scope, &n.local, n.place));
                }
                done
            }
            Does::Assign { targets, kind, value } => {
                let done = self.assign(scope, targets, kind.as_ref(), value);
                if done.is_err() {
                    targets.iter().for_each(|(name, place)| self.broken(scope, name, *place));
                }
                done
            }
        };
        if let Err(fault) = done {
            self.note(script, fault);
        }
    }

    /// Something is wrong with this name, so using it is not a problem as well.
    fn broken(&mut self, scope: usize, name: &str, place: Place) {
        let known = Known { value: Value::Broken, place, used: true };
        self.scopes[scope].names.entry(name.into()).or_insert(known);
    }

    /// Gives a name to a value, once.
    fn name(&mut self, scope: usize, name: &str, place: Place, value: Value) -> Is<()> {
        if name == "_" {
            return Ok(());
        }
        if functions::is_built_in(name) {
            return fault(place, format!("{name} is a word of Strata: choose another name"));
        }
        if let Some(known) = self.scopes[scope].names.get(name) {
            let line = known.place.line;
            let why = format!("{name} has a value since line {line}: give this one a new name");
            return fault(place, why);
        }
        let used = self.scopes[scope].recalled.contains(name);
        self.scopes[scope].names.insert(name.into(), Known { value, place, used });
        Ok(())
    }

    fn define(&mut self, scope: usize, function: &Function, place: Place) -> Is<()> {
        for parameter in &function.takes {
            types::read(&parameter.kind, false)?;
            if functions::is_built_in(&parameter.name) {
                let why = format!("{} is a word of Strata: choose another name", parameter.name);
                return fault(parameter.place, why);
            }
        }
        types::read(&function.gives, true)?;
        let script = self.scopes[scope].script;
        self.name(scope, &function.name, place, Value::Function(script, Rc::new(function.clone())))
    }

    fn import(&mut self, scope: usize, module: &str, names: &[Imported], place: Place) -> Is<()> {
        let there = self.loaded.get(module).copied();
        let opened = if there.is_some() { None } else { (self.open)(module) };
        let from = match (there, opened) {
            (Some(from), _) => Some(from),
            (None, Some(opened)) => {
                if self.loading.iter().any(|m| m == module) {
                    return fault(place, format!("{module} imports itself"));
                }
                let (file, text) = opened.or_else(|why| fault(place, why))?;
                self.loading.push(module.into());
                let from = self.script(Script { file, text });
                self.loading.pop();
                self.loaded.insert(module.into(), from);
                Some(from)
            }
            (None, None) => None,
        };
        for wanted in names {
            let value = match from {
                Some(from) => {
                    if !self.faults.is_empty()
                        && !self.scopes[from].names.contains_key(&wanted.name)
                    {
                        Value::Broken
                    } else {
                        match self.scopes[from].names.get_mut(&wanted.name) {
                            Some(known) => {
                                known.used = true;
                                known.value.clone()
                            }
                            None => {
                                let file = &self.scripts[self.scopes[from].script].file;
                                let why = format!("{file} does not define {}", wanted.name);
                                return fault(wanted.place, why);
                            }
                        }
                    }
                }
                None => self.take_python(scope, module, wanted)?,
            };
            self.name(scope, &wanted.local, wanted.place, value)?;
        }
        Ok(())
    }

    fn take_python(&mut self, scope: usize, module: &str, wanted: &Imported) -> Is<Value> {
        // Only the model's own script can have its data given from outside.
        let given = (self.scopes[scope].script == 0).then(|| self.supply.data.get(&wanted.local));
        if let Some(kind) = given.flatten() {
            self.data.insert(wanted.local.clone(), None);
            return Ok(Value::Trained(vec![wanted.local.clone()], kind));
        }
        self.python.entry(module.into()).or_default().insert(wanted.name.clone());
        let Some(module_has) = self.supply.modules.get(module) else {
            self.waits = true;
            return Ok(Value::Later);
        };
        let mut data = |kinds: &[&'static str]| {
            let alone = kinds.len() == 1;
            let mut names = vec![];
            for i in 0..kinds.len() {
                let mut name = if alone {
                    wanted.local.clone()
                } else {
                    format!("{}-{}", wanted.local, i + 1)
                };
                while self.data.contains_key(&name) {
                    name.push('_');
                }
                let from = (module.to_string(), wanted.name.clone(), i);
                self.data.insert(name.clone(), Some(from));
                names.push(name);
            }
            Value::Trained(names, kinds[0])
        };
        match module_has.get(&wanted.name) {
            Some(Given::Trained(kind)) => Ok(data(&[kind])),
            Some(Given::Several(kinds)) if kinds.iter().all(|k| k == &kinds[0]) => Ok(data(kinds)),
            Some(Given::Several(_)) => {
                fault(wanted.place, format!("{} mixes kinds of models", wanted.name))
            }
            Some(Given::Fixed(json)) => match Value::read(json) {
                Some(value) => Ok(value),
                None => fault(wanted.place, format!("{} cannot be used in a script", wanted.name)),
            },
            Some(Given::Refused(why)) => fault(wanted.place, why.clone()),
            None => fault(wanted.place, format!("{module} has no {}", wanted.name)),
        }
    }

    fn say(&mut self, scope: usize, expr: &Expr) -> Is<()> {
        let What::Call(of, arguments) = &expr.what else { return Ok(()) }; // text
        let main = self.scopes[scope].script == 0 && !self.scopes[scope].inside;
        match &of.what {
            What::Name(name) if name == "model" || name == "output" => {
                if !main {
                    let why = format!("{name}(...) belongs in the script of the model");
                    return fault(expr.place, why);
                }
                if name == "model" {
                    self.model(scope, expr.place, arguments)
                } else {
                    self.output(scope, expr.place, arguments)
                }
            }
            _ => fault(expr.place, "this line does nothing: give the value a name"),
        }
    }

    fn model(&mut self, scope: usize, place: Place, arguments: &[Argument]) -> Is<()> {
        if self.header.at.is_some() {
            return fault(place, "a script has one model(...)");
        }
        if self.scopes[scope].names.values().any(|k| !matches!(k.value, Value::Function(..)))
            && !self.layers.is_empty()
        {
            return fault(place, "model(...) goes before the layers");
        }
        self.header.at = Some((0, place));
        const KEYS: &[&str] = &["name", "decide", "flat_from", "universe", "through"];
        for argument in arguments {
            let Some(key) = argument.name.as_deref() else {
                return fault(
                    argument.place,
                    format!("say what it is: {}", KEYS.join("=, ") + "="),
                );
            };
            if !KEYS.contains(&key) {
                let why = format!("model has no {key}; it has {}", KEYS.join(", "));
                return fault(argument.place, why);
            }
            let value = self.value(scope, &argument.value, "")?;
            if matches!(value, Value::Later | Value::Broken) {
                continue;
            }
            let wrong = |what: &str| fault(argument.value.place, format!("{key} is {what}"));
            match (key, value) {
                ("universe", Value::List(symbols)) => {
                    let mut universe = vec![];
                    for symbol in symbols {
                        let Value::Text(symbol) = symbol else {
                            return wrong("a list of symbols in quotes");
                        };
                        universe.push(symbol);
                    }
                    self.header.universe = Some(universe);
                }
                ("universe", _) => return wrong("a list of symbols in quotes"),
                ("through", Value::Text(day)) => self.header.through = Some(day),
                (_, Value::Text(text)) => {
                    let checked = match key {
                        "decide" => crate::units::schedule(&text),
                        "flat_from" => crate::units::anchor(&text),
                        _ => crate::units::name(&text),
                    };
                    checked.or_else(|why| fault(argument.value.place, why))?;
                    drop(self.header.settings.insert(key.into(), json!(text)));
                }
                _ => return wrong("text, in quotes"),
            }
        }
        for key in ["name", "decide"] {
            if !arguments.iter().any(|a| a.name.as_deref() == Some(key)) {
                return fault(place, format!("model needs {key}=\"...\""));
            }
        }
        Ok(())
    }

    fn output(&mut self, scope: usize, place: Place, arguments: &[Argument]) -> Is<()> {
        if self.ended {
            return fault(place, "a script has one output(...)");
        }
        let [argument] = arguments else {
            return fault(place, "write output(weights=...)");
        };
        if argument.name.as_ref().is_some_and(|n| n != "weights") {
            return fault(argument.place, "write output(weights=...)");
        }
        let value = self.value(scope, &argument.value, "weights")?;
        let flow = match value {
            Value::Broken => return Ok(()),
            Value::Later => {
                self.ended = true;
                return Ok(());
            }
            Value::Flow(flow) if flow.kind == Type::Weights => flow,
            other => {
                let (name, kind) = (said(&argument.value), other.kind());
                let why = format!(
                    "output needs Weights, but {name} is {kind}: use weights({name}), or a function \
                     that builds a portfolio, such as long_short"
                );
                return fault(argument.value.place, why);
            }
        };
        let Tree::Of(Source::Layer(layer)) = flow.tree else {
            unreachable!("only layers give weights")
        };
        self.output = Some(layer);
        self.ended = true;
        Ok(())
    }

    fn assign(
        &mut self,
        scope: usize,
        targets: &[(String, Place)],
        kind: Option<&Expr>,
        value: &Expr,
    ) -> Is<()> {
        let from = self.layers.len();
        let kind = kind.map(|k| types::read(k, false)).transpose()?;
        let prefix = self.scopes[scope].prefix.clone();
        let full =
            |name: &str| if prefix.is_empty() { name.into() } else { format!("{prefix}.{name}") };
        let found = self.value(scope, value, &full(&targets[0].0))?;
        if let [(name, place)] = targets {
            return self.bind(scope, (name, *place), &full(name), found, kind, value, from);
        }
        let parts = match found {
            Value::Several(parts) if parts.len() == targets.len() => parts,
            Value::Several(parts) => {
                let why = format!("this gives {} values, not {}", parts.len(), targets.len());
                return fault(value.place, why);
            }
            Value::Later | Value::Broken => vec![found; targets.len()],
            other => {
                let why = format!("this gives one value, {}, not {}", other.kind(), targets.len());
                return fault(value.place, why);
            }
        };
        for ((name, place), part) in targets.iter().zip(parts) {
            self.bind(scope, (name, *place), &full(name), part, None, value, from)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn bind(
        &mut self,
        scope: usize,
        (name, place): (&str, Place),
        full: &str,
        value: Value,
        kind: Option<Type>,
        expr: &Expr,
        from: usize,
    ) -> Is<()> {
        let value = match kind {
            Some(kind) => self.fit(value, &kind, &|| said(expr), expr.place)?,
            None => value,
        };
        let value = match value {
            Value::Several(parts) => {
                let why = format!("this gives {} values: give each a name", parts.len());
                return fault(expr.place, why);
            }
            Value::None => return fault(expr.place, "None is not a value; a missing one is nan"),
            Value::Pipe(pipe) if self.pipes[pipe].name.is_empty() => {
                self.pipes[pipe].name = self.unique(full);
                Value::Pipe(pipe)
            }
            Value::Flow(Flow { tree, kind }) => {
                let tree = match tree {
                    // Its own layer, or one from inside the function that was just called.
                    Tree::Of(Source::Layer(layer)) => {
                        let free = layer >= from && self.bound.insert(layer);
                        if free && self.names.insert(full.into()) {
                            self.layers[layer].name = full.into();
                        }
                        Tree::Of(Source::Layer(layer))
                    }
                    Tree::Of(Source::Group(group)) if self.groups[group].0.is_empty() => {
                        self.groups[group].0 = self.unique(full);
                        Tree::Of(Source::Group(group))
                    }
                    Tree::Of(source) => Tree::Of(source),
                    tree => {
                        let at = (self.scopes[scope].script, place);
                        Tree::Of(Source::Layer(self.formula(tree, full, at)?))
                    }
                };
                Value::Flow(Flow { tree, kind })
            }
            other => other,
        };
        self.name(scope, name, place, value)
    }

    /// The end of a script or a function: what is remembered can be looked up now.
    fn finish(&mut self, scope: usize) {
        let script = self.scopes[scope].script;
        for i in 0..self.memory.len() {
            if self.memory[i].scope != scope {
                continue;
            }
            let Memory { of, kind, at, .. } = &self.memory[i];
            let (of, at) = (of.clone(), *at);
            let per = kind.clone();
            let Some(known) = self.scopes[scope].names.get(&of) else { continue };
            let place = known.place;
            let flow = match &known.value {
                Value::Flow(flow) => flow.clone(),
                Value::Later | Value::Broken => continue,
                _ => {
                    let why = format!("{of} never changes, so there is nothing to remember");
                    self.note(at.0, Fault::new(at.1, why));
                    continue;
                }
            };
            if per_of(&flow.kind) != per_of(&per) {
                let why = format!("{of} is {}, but was said to be {per}", flow.kind);
                self.note(script, Fault::new(place, why));
                continue;
            }
            let layer = match flow.tree {
                Tree::Of(Source::Layer(layer)) => Ok(layer),
                tree => {
                    let name = self.memory[i].name.clone();
                    self.formula(tree, &name, (script, place))
                }
            };
            match layer {
                Ok(layer) => self.memory[i].layer = Some(layer),
                Err(fault) => self.note(script, fault),
            }
        }
    }

    /// A name that no other layer has.
    fn unique(&mut self, wanted: &str) -> String {
        let mut name = wanted.to_string();
        let mut count = 1;
        while !self.names.insert(name.clone()) {
            count += 1;
            name = format!("{wanted}_{count}");
        }
        name
    }

    fn add(&mut self, draft: Draft) -> Is<usize> {
        if self.layers.len() == MOST_LAYERS {
            return fault(draft.at.1, format!("this gives more than {MOST_LAYERS} layers"));
        }
        let name = self.unique(&draft.name);
        self.layers.push(Draft { name, ..draft });
        Ok(self.layers.len() - 1)
    }

    fn formula(&mut self, tree: Tree, name: &str, at: At) -> Is<usize> {
        self.add(Draft {
            name: name.into(),
            kind: "formula",
            of: Of::Formula(tree),
            among: None,
            by: None,
            data: vec![],
            features: vec![],
            settings: Map::new(),
            gives: Gives::Values,
            at,
        })
    }

    /// What layers take: anything but arithmetic, which becomes a layer first.
    fn source(&mut self, tree: Tree, name: &str, at: At) -> Is<Source> {
        match tree {
            Tree::Of(source) => Ok(source),
            tree => Ok(Source::Layer(self.formula(tree, name, at)?)),
        }
    }

    fn find(&self, scope: usize, name: &str) -> Option<(usize, &Known)> {
        if let Some(known) = self.scopes[scope].names.get(name) {
            return Some((scope, known));
        }
        if !self.scopes[scope].inside {
            return None;
        }
        // The script that a function is in.
        let script = self.scopes[scope].script;
        let outer = self.scopes.iter().position(|s| s.script == script && !s.inside)?;
        self.scopes[outer].names.get(name).map(|known| (outer, known))
    }

    fn look_up(&mut self, scope: usize, name: &str, place: Place) -> Is<Value> {
        if let Some((at, _)) = self.find(scope, name) {
            let known = self.scopes[at].names.get_mut(name).expect("just found");
            known.used = true;
            return Ok(known.value.clone());
        }
        match name {
            "_" => return fault(place, "_ stands for a value that is not used: give it a name"),
            "nan" => return Ok(Value::Number(f64::NAN)),
            "account" | "now" => {
                let has =
                    if name == "now" { CLOCK.join(", ") } else { "weight, equity, cash".into() };
                return fault(
                    place,
                    format!(
                        "name one of its values, such as {name}.{}: it has {has}",
                        if name == "now" { "sessions" } else { "weight" }
                    ),
                );
            }
            _ => {}
        }
        if let Some((defined, _)) = self.scopes[scope].later.get(name) {
            let line = defined.line;
            return fault(
                place,
                format!(
                    "{name} has no value before line {line}; for its value at the last decision, \
                     write previous({name})"
                ),
            );
        }
        if functions::is_built_in(name) {
            return fault(place, format!("{name} is a function: call it, as in {name}(...)"));
        }
        if let Some((_, instead)) = INSTEAD.iter().find(|(known, _)| *known == name) {
            return fault(place, format!("{name} is not part of the language: {instead}"));
        }
        fault(place, format!("{name} is not defined{}", self.similar(scope, name)))
    }

    /// Something that was perhaps meant.
    fn similar(&self, scope: usize, name: &str) -> String {
        let mut known: Vec<&str> = self.scopes[scope].names.keys().map(String::as_str).collect();
        known.extend(self.scopes[0].names.keys().map(String::as_str));
        known.extend(crate::formula::FUNCTIONS.iter().map(|(n, ..)| *n).filter(|n| *n != "if"));
        known.extend(crate::layers::KINDS.iter().map(|k| functions::called(k.name)));
        known.extend(SPECIAL);
        if name == "return_" || name == "returns" || name == "pct_change" {
            return "; for a return over some bars, use change(x, bars)".into();
        }
        let closest = known.into_iter().map(|k| (distance(k, name), k)).min();
        match closest {
            Some((far, closest)) if far <= 1 + name.len() / 5 => {
                format!("; did you mean {closest}?")
            }
            _ => String::new(),
        }
    }

    /// `name` is for the layer that this becomes, or the start of the names of its parts.
    fn value(&mut self, scope: usize, expr: &Expr, name: &str) -> Is<Value> {
        let place = expr.place;
        match &expr.what {
            What::Name(word) => self.look_up(scope, word, place),
            What::Whole(n) => Ok(Value::Whole(*n)),
            What::Number(n) => Ok(Value::Number(*n)),
            What::Text(text) => Ok(Value::Text(text.clone())),
            What::Truth(yes) => Ok(Value::Truth(*yes)),
            What::None => Ok(Value::None),
            What::List(parts) => {
                let parts: Is<Vec<_>> = parts.iter().map(|p| self.piece(scope, p, name)).collect();
                let parts = parts?;
                if let Some(i) = parts.iter().position(|p| matches!(p, Value::Flow(_))) {
                    let What::List(exprs) = &expr.what else { unreachable!() };
                    let why = "a list has fixed values, such as symbols or trained models";
                    return fault(exprs[i].place, why);
                }
                Ok(Value::List(parts))
            }
            What::Tuple(parts) => {
                let parts: Is<Vec<_>> = parts.iter().map(|p| self.piece(scope, p, name)).collect();
                Ok(Value::Several(parts?))
            }
            What::Field(of, field) => self.field(scope, of, field, place),
            What::Index(..) => fault(place, "a type cannot be used as a value"),
            What::Call(of, arguments) => self.call(scope, of, arguments, name),
            What::One(sign, of) => {
                let value = self.piece(scope, of, name)?;
                match *sign {
                    "not" => self.combine("not", vec![(value, of)], place, scope, name),
                    "-" => self.combine("neg", vec![(value, of)], place, scope, name),
                    _ => match value {
                        value @ (Value::Whole(_) | Value::Number(_)) => Ok(value),
                        value => {
                            let zero = Expr { place, what: What::Whole(0) };
                            let both = vec![(value, &**of), (Value::Whole(0), &zero)];
                            self.combine("+", both, place, scope, name)
                        }
                    },
                }
            }
            What::Two(sign, a, b) => {
                let sign = if *sign == "**" { "^" } else { sign };
                let both =
                    vec![(self.piece(scope, a, name)?, &**a), (self.piece(scope, b, name)?, &**b)];
                self.combine(sign, both, place, scope, name)
            }
            What::Compare(first, rest) => {
                let mut left = (self.piece(scope, first, name)?, &**first);
                let mut found: Option<Value> = None;
                for (sign, next) in rest {
                    let right = (self.piece(scope, next, name)?, next);
                    let this = self.combine(sign, vec![left, right.clone()], place, scope, name)?;
                    found = Some(match found {
                        None => this,
                        Some(before) => self.combine(
                            "and",
                            vec![(before, expr), (this, expr)],
                            place,
                            scope,
                            name,
                        )?,
                    });
                    left = right;
                }
                Ok(found.expect("there is a comparison"))
            }
            What::Choice { condition, yes, no } => {
                let parts = vec![
                    (self.piece(scope, condition, name)?, &**condition),
                    (self.piece(scope, yes, name)?, &**yes),
                    (self.piece(scope, no, name)?, &**no),
                ];
                self.combine("if", parts, place, scope, name)
            }
        }
    }

    /// A part of a larger expression, whose layers have names of their own.
    fn piece(&mut self, scope: usize, expr: &Expr, name: &str) -> Is<Value> {
        let inner = self.part(expr, name);
        self.value(scope, expr, &inner)
    }

    fn field(&mut self, scope: usize, of: &Expr, field: &str, place: Place) -> Is<Value> {
        if let What::Name(name) = &of.what {
            if (name == "account" || name == "now") && self.find(scope, name).is_none() {
                let (pipe, per, known): (_, _, &[&str]) = match (name.as_str(), field) {
                    ("now", _) => ("now", Per::Market, CLOCK),
                    (_, "weight") => ("holdings", Per::Symbol, &["weight"]),
                    _ => ("account", Per::Market, ACCOUNT),
                };
                if !known.contains(&field) {
                    let known = if name == "now" {
                        CLOCK.join(", ")
                    } else {
                        "weight, equity, cash".into()
                    };
                    return fault(place, format!("{name} has no {field}; it has {known}"));
                }
                let pipe =
                    self.filled(pipe, per, if name == "now" { "clock" } else { "portfolio" });
                let fields = &mut self.pipes[pipe].fields;
                if !fields.iter().any(|f| f == field) {
                    fields.push(field.into());
                }
                let tree = Tree::Of(Source::Field(pipe, field.into()));
                return Ok(Value::Flow(Flow { tree, kind: values(per, false) }));
            }
        }
        match self.value(scope, of, "")? {
            Value::Pipe(pipe) => {
                let Pipe { fields, market, .. } = &self.pipes[pipe];
                if !fields.iter().any(|f| f == field) {
                    let why = format!("{} has no {field}; it has {}", said(of), fields.join(", "));
                    return fault(place, why);
                }
                let per = if *market { Per::Market } else { Per::Symbol };
                let tree = Tree::Of(Source::Field(pipe, field.into()));
                Ok(Value::Flow(Flow { tree, kind: values(per, false) }))
            }
            Value::Later => Ok(Value::Later),
            Value::Broken => Ok(Value::Broken),
            other => fault(place, format!("{} is {}, which has no parts", said(of), other.kind())),
        }
    }

    /// A pipe that the harness fills.
    fn filled(&mut self, name: &str, per: Per, from: &str) -> usize {
        let found = self.pipes.iter().position(|p| {
            p.about.get("from").is_some_and(|f| f == from) && p.market == (per == Per::Market)
        });
        found.unwrap_or_else(|| {
            let about = json!({
                "per": per, "every": "irregular", "from": from,
            });
            let name = self.unique(name);
            let Json::Object(about) = about else { unreachable!() };
            self.pipes.push(Pipe { name, about, market: per == Per::Market, ..Pipe::default() });
            self.pipes.len() - 1
        })
    }

    /// Arithmetic: on fixed numbers at once, otherwise as a part of a formula.
    fn combine(
        &mut self,
        sign: &'static str,
        parts: Vec<(Value, &Expr)>,
        place: Place,
        scope: usize,
        name: &str,
    ) -> Is<Value> {
        let conditions = match sign {
            "and" | "or" | "not" => parts.len(),
            "if" => 1,
            _ => 0,
        };
        if parts.iter().any(|(v, _)| matches!(v, Value::Broken)) {
            return Ok(Value::Broken);
        }
        let (mut per, mut truths, mut changes, mut later) = (Per::Market, vec![], false, false);
        for (i, (value, expr)) in parts.iter().enumerate() {
            let truth = match value {
                Value::Flow(flow) => {
                    changes = true;
                    match &flow.kind {
                        Type::Values { per: p, truth } => {
                            per = if *p == Per::Symbol { Per::Symbol } else { per };
                            *truth
                        }
                        Type::Weights => {
                            per = Per::Symbol;
                            false
                        }
                        kind => {
                            let why = format!(
                                "{} is {kind}, several values per symbol, which arithmetic cannot \
                                 take",
                                said(expr)
                            );
                            return fault(expr.place, why);
                        }
                    }
                }
                Value::Later => {
                    later = true;
                    i < conditions
                }
                Value::Truth(_) => true,
                Value::Whole(_) | Value::Number(_) => false,
                other => {
                    return fault(
                        expr.place,
                        format!("{} is {}, not a number", said(expr), other.kind()),
                    )
                }
            };
            if i < conditions && !truth {
                let (what, kind) = (said(expr), value.kind());
                let shown = if what == "this" { "x" } else { &what };
                let why =
                    format!("{what} is {kind}, not a condition: write {shown} > 0 or similar");
                return fault(expr.place, why);
            }
            truths.push(truth);
        }
        if later && !changes {
            return Ok(Value::Later);
        }
        let truth = match sign {
            "and" | "or" | "not" | "<" | "<=" | ">" | ">=" | "==" | "!=" | "missing" => true,
            "if" => truths[1] && truths[2],
            "first" => truths.iter().all(|t| *t),
            _ => false,
        };
        if !changes {
            return fixed(
                sign,
                &parts.into_iter().map(|(v, _)| v).collect::<Vec<_>>(),
                truth,
                place,
            );
        }
        let at = (self.scopes[scope].script, place);
        let mut trees = vec![];
        for (value, _) in parts {
            trees.push(match value {
                Value::Flow(flow) if flow.tree.size() > LARGE || flow.tree.depth() > DEEP => {
                    let name = format!("{name}.part");
                    Tree::Of(Source::Layer(self.formula(flow.tree, &name, at)?))
                }
                Value::Flow(flow) => flow.tree,
                other => Tree::Number(other.number().unwrap_or(1.0)),
            });
        }
        Ok(Value::Flow(Flow { tree: Tree::Call(sign, trees), kind: values(per, truth) }))
    }

    /// A value where a type is written: checked, and seen as that type from there on.
    fn fit(&self, value: Value, kind: &Type, what: &dyn Fn() -> String, place: Place) -> Is<Value> {
        let wrong = |hint: &str| {
            let what = what();
            fault(
                place,
                format!("{what} is {}, not {kind}{}", value.kind(), hint.replace("{}", &what)),
            )
        };
        match (&value, kind) {
            (Value::Broken | Value::Later, _) => {}
            (Value::Flow(flow), kind) if flow.kind == *kind => {}
            (Value::Flow(flow), Type::Values { per, truth }) => {
                let (own, own_truth) = match &flow.kind {
                    Type::Values { per, truth } => (*per, *truth),
                    Type::Weights => (Per::Symbol, false),
                    _ => return wrong(""),
                };
                if *truth && !own_truth {
                    return wrong(": did you mean {} > 0?");
                }
                if own != *per {
                    return wrong(match own {
                        Per::Symbol => ": use a function such as market_mean(...)",
                        Per::Market => "",
                    });
                }
                let kind = values(*per, *truth);
                return Ok(Value::Flow(Flow { tree: flow.tree.clone(), kind }));
            }
            (Value::Flow(_), Type::Weights) => {
                return wrong(": use weights({}), or build a portfolio")
            }
            (Value::Flow(_), Type::Whole | Type::Number | Type::Truth | Type::Text) => {
                return wrong(", which is fixed when compiling");
            }
            // The same for every symbol and bar.
            (Value::Whole(_) | Value::Number(_), Type::Values { truth: false, .. }) => {}
            (Value::Truth(_), Type::Values { .. } | Type::Truth) => {}
            (Value::Whole(n), Type::Number) => return Ok(Value::Number(*n as f64)),
            (Value::Whole(_), Type::Whole)
            | (Value::Number(_), Type::Number)
            | (Value::Text(_), Type::Text)
            | (Value::Pipe(_), Type::Pipe) => {}
            (Value::Trained(_, own), Type::Trained(kind)) if own == kind => {}
            _ => return wrong(""),
        }
        Ok(value)
    }

    fn call(&mut self, scope: usize, of: &Expr, arguments: &[Argument], name: &str) -> Is<Value> {
        let place = of.place;
        // Named after what is called, unless it has a name of its own.
        if let What::Name(word) = &of.what {
            if self.find(scope, word).is_none() {
                if let Some((_, instead)) = INSTEAD.iter().find(|(known, _)| *known == word) {
                    return fault(place, format!("{word} is not a function: {instead}"));
                }
                match word.as_str() {
                    "pipe" => return self.pipe(scope, place, arguments),
                    "group" => return self.group(scope, place, arguments),
                    "previous" => return self.previous(scope, place, arguments),
                    "float32" => return self.float32(scope, place, arguments, name),
                    "model" | "output" => {
                        return fault(place, format!("{word}(...) stands on a line of its own"));
                    }
                    "account" | "now" | "nan" | "memory" => {
                        return fault(place, format!("{word} is not a function"));
                    }
                    _ => {}
                }
                if let Some(count) = functions::arithmetic(word) {
                    return self.arithmetic(scope, word, count, arguments, place, name);
                }
                if let Some(kind) = functions::layer(word) {
                    return self.layer(scope, kind, word, arguments, place, name);
                }
                if functions::is_built_in(word) {
                    return fault(place, format!("{word} is a type, not a function"));
                }
            }
        }
        match self.value(scope, of, "")? {
            Value::Function(script, function) => {
                self.run(scope, script, &function, arguments, place, name)
            }
            Value::Trained(data, kind) => self.trained(scope, data, kind, arguments, place, name),
            Value::Later => self.trained(scope, vec![], "", arguments, place, name),
            Value::List(models) => {
                // Several trained models, as a list in the script itself.
                let (mut names, mut kinds) = (vec![], BTreeSet::new());
                for model in models {
                    match model {
                        Value::Trained(data, kind) => {
                            names.extend(data);
                            kinds.insert(kind);
                        }
                        Value::Later => {
                            return self.trained(scope, vec![], "", arguments, place, name)
                        }
                        _ => {
                            return fault(place, format!("{} is a list, not a function", said(of)))
                        }
                    }
                }
                if kinds.len() != 1 {
                    return fault(place, format!("{} needs models of one kind", said(of)));
                }
                let kind = kinds.pop_first().expect("one");
                self.trained(scope, names, kind, arguments, place, name)
            }
            Value::Broken => Ok(Value::Broken),
            other => fault(place, format!("{} is {}, not a function", said(of), other.kind())),
        }
    }

    fn arithmetic(
        &mut self,
        scope: usize,
        word: &str,
        count: usize,
        arguments: &[Argument],
        place: Place,
        name: &str,
    ) -> Is<Value> {
        if let Some(named) = arguments.iter().find(|a| a.name.is_some()) {
            let key = named.name.as_ref().expect("just found");
            return fault(
                named.place,
                format!("{word} has no {key}: give its values without names"),
            );
        }
        if arguments.is_empty() || (count != ANY && arguments.len() != count) {
            let wanted = if count == ANY { "values".into() } else { format!("{count} value(s)") };
            return fault(place, format!("{word} takes {wanted}, not {}", arguments.len()));
        }
        let mut parts = vec![];
        for argument in arguments {
            let inner = self.part(&argument.value, name);
            parts.push((self.value(scope, &argument.value, &inner)?, &argument.value));
        }
        let word = crate::formula::FUNCTIONS.iter().find(|(n, ..)| *n == word).expect("found").0;
        self.combine(word, parts, place, scope, name)
    }

    /// The name for a layer inside an expression.
    fn part(&self, expr: &Expr, name: &str) -> String {
        match &expr.what {
            What::Call(of, _) => match &of.what {
                What::Name(word) if !name.is_empty() => format!("{name}.{word}"),
                What::Name(word) => word.clone(),
                _ => name.into(),
            },
            _ => name.into(),
        }
    }

    fn pipe(&mut self, scope: usize, place: Place, arguments: &[Argument]) -> Is<Value> {
        if self.scopes[scope].inside {
            return fault(place, "a pipe belongs at the top of the script, not in a function");
        }
        const KEYS: &[&str] = &["per", "every", "gaps", "if_missing", "max_age", "history"];
        let (mut about, mut fields) = (Map::new(), vec![]);
        for argument in arguments {
            let value = match self.value(scope, &argument.value, "")? {
                Value::Text(text) => text,
                Value::Broken => return Ok(Value::Broken),
                other => {
                    let why = format!("write it in quotes: this is {}", other.kind());
                    return fault(argument.value.place, why);
                }
            };
            match argument.name.as_deref() {
                None => fields.push(value),
                Some(key) if KEYS.contains(&key) => drop(about.insert(key.into(), json!(value))),
                Some(key) => {
                    let why = format!("pipe has no {key}; it has {}", KEYS.join(", "));
                    return fault(argument.place, why);
                }
            }
        }
        if fields.is_empty() {
            return fault(
                place,
                "name the fields first: pipe(\"close\", per=\"symbol\", every=\"1D\")",
            );
        }
        let market = match about.get("per").and_then(Json::as_str) {
            Some("symbol") => false,
            Some("market") => true,
            _ => return fault(place, "pipe needs per=\"symbol\" or per=\"market\""),
        };
        if !about.contains_key("every") {
            return fault(place, "pipe needs every=\"1D\", another length, or \"irregular\"");
        }
        let script = self.scopes[scope].script;
        let at = Some((script, place));
        self.pipes.push(Pipe { about, fields, market, at, shared: script > 0, ..Pipe::default() });
        Ok(Value::Pipe(self.pipes.len() - 1))
    }

    fn group(&mut self, scope: usize, place: Place, arguments: &[Argument]) -> Is<Value> {
        let mut symbols = vec![];
        let mut add = |value: Value| match value {
            Value::Text(symbol) => {
                symbols.push(symbol);
                Ok(())
            }
            other => fault(place, format!("a group has symbols in quotes, not {}", other.kind())),
        };
        for argument in arguments {
            if argument.name.is_some() {
                return fault(argument.place, "a group only has symbols: group(\"SPY\", \"IWM\")");
            }
            match self.value(scope, &argument.value, "")? {
                Value::List(several) => several.into_iter().try_for_each(&mut add)?,
                Value::Later => add(Value::Text("?".into()))?,
                Value::Broken => return Ok(Value::Broken),
                other => add(other)?,
            }
        }
        if symbols.is_empty() {
            return fault(place, "a group has at least one symbol: group(\"SPY\", \"IWM\")");
        }
        self.groups.push((String::new(), symbols, (self.scopes[scope].script, place)));
        let tree = Tree::Of(Source::Group(self.groups.len() - 1));
        Ok(Value::Flow(Flow { tree, kind: values(Per::Symbol, true) }))
    }

    fn float32(
        &mut self,
        scope: usize,
        place: Place,
        arguments: &[Argument],
        name: &str,
    ) -> Is<Value> {
        let [Argument { name: None, value, .. }] = arguments else {
            return fault(place, "float32 takes one value");
        };
        match self.value(scope, value, &format!("{name}.exact"))? {
            Value::Flow(Flow { tree, kind: Type::Values { per, truth } }) => {
                let layer = self.formula(tree, name, (self.scopes[scope].script, place))?;
                self.layers[layer].settings.insert("width".into(), json!(32));
                let tree = Tree::Of(Source::Layer(layer));
                Ok(Value::Flow(Flow { tree, kind: values(per, truth) }))
            }
            other @ (Value::Later | Value::Broken) => Ok(other),
            other => fault(value.place, format!("float32 cannot take {}", other.kind())),
        }
    }

    fn previous(&mut self, scope: usize, place: Place, arguments: &[Argument]) -> Is<Value> {
        let usage = "write previous(x) or previous(x, start=0), where x is a name";
        let Some((first, rest)) = arguments.split_first() else { return fault(place, usage) };
        let What::Name(of) = &first.value.what else { return fault(first.value.place, usage) };
        if first.name.is_some() {
            return fault(first.place, usage);
        }
        let mut start = None;
        for argument in rest {
            if argument.name.as_deref() != Some("start") {
                return fault(argument.place, usage);
            }
            match self.value(scope, &argument.value, "")? {
                Value::Later => {}
                Value::Broken => return Ok(Value::Broken),
                value => match value.number() {
                    Some(number) if number.is_finite() => start = Some(number),
                    Some(_) => {}
                    None => {
                        let why = "start is a fixed number; for one that changes, write \
                                   first(previous(x), other)";
                        return fault(argument.value.place, why);
                    }
                },
            }
        }

        // Where it is defined, or will be.
        let here =
            self.scopes[scope].names.contains_key(of) || self.scopes[scope].later.contains_key(of);
        let outer = self.scopes[scope].script;
        let outer = self.scopes.iter().position(|s| s.script == outer && !s.inside);
        let home = if here { scope } else { outer.unwrap_or(scope) };
        let kind = match self.scopes[home].names.get_mut(of) {
            Some(known) => {
                known.used = true;
                match &known.value {
                    Value::Flow(flow) => flow.kind.clone(),
                    Value::Later | Value::Broken => return Ok(Value::Broken),
                    other => {
                        let why = format!(
                            "{of} is {}: only values that change can be remembered",
                            other.kind()
                        );
                        return fault(first.value.place, why);
                    }
                }
            }
            None => match self.scopes[home].later.get(of) {
                Some((_, Some(kind))) => kind.clone(),
                Some((defined, None)) => {
                    let why = format!(
                        "say what {of} is where it is defined, on line {}: {of}: Symbols[float] = \
                         ..., or Market[float]",
                        defined.line
                    );
                    return fault(first.value.place, why);
                }
                None => {
                    let similar = self.similar(scope, of);
                    return fault(first.value.place, format!("{of} is not defined{similar}"));
                }
            },
        };
        let kind = match kind {
            Type::Values { per, truth } => values(per, truth),
            Type::Weights => values(Per::Symbol, false),
            other => {
                let why = format!("{of} is {other}, which cannot be remembered");
                return fault(first.value.place, why);
            }
        };
        let at = (self.scopes[scope].script, place);
        let found = self.memory.iter().position(|m| m.scope == home && m.of == *of);
        let memory = match found {
            Some(found) if self.memory[found].start != start => {
                let line = self.memory[found].at.1.line;
                return fault(place, format!("previous({of}) has another start on line {line}"));
            }
            Some(found) => found,
            None => {
                let prefix = &self.scopes[home].prefix;
                let name = if prefix.is_empty() { of.clone() } else { format!("{prefix}.{of}") };
                let (of, kind) = (of.clone(), kind.clone());
                self.memory.push(Memory { name, scope: home, of, kind, start, layer: None, at });
                self.memory.len() - 1
            }
        };
        self.scopes[home].recalled.insert(of.clone());
        Ok(Value::Flow(Flow { tree: Tree::Of(Source::Memory(memory)), kind }))
    }

    /// Calls a function of the script: its lines, with their own names, for this use.
    fn run(
        &mut self,
        scope: usize,
        script: usize,
        function: &Rc<Function>,
        arguments: &[Argument],
        place: Place,
        name: &str,
    ) -> Is<Value> {
        let called = &function.name;
        let key = format!("{script}.{called}");
        if self.calls.contains(&key) {
            return fault(place, format!("{called} cannot use itself"));
        }
        let takes: Vec<&str> = function.takes.iter().map(|p| p.name.as_str()).collect();
        let mut given: Vec<Option<&Argument>> = vec![None; takes.len()];
        for (i, argument) in arguments.iter().enumerate() {
            let slot = match &argument.name {
                None if i < takes.len() => i,
                None => {
                    let why =
                        format!("{called} takes {} value(s), not {}", takes.len(), arguments.len());
                    return fault(argument.place, why);
                }
                Some(key) => match takes.iter().position(|t| t == key) {
                    Some(slot) => slot,
                    None => {
                        let why = format!("{called} has no {key}; it has {}", takes.join(", "));
                        return fault(argument.place, why);
                    }
                },
            };
            if given[slot].is_some() {
                return fault(argument.place, format!("{} is given twice", takes[slot]));
            }
            given[slot] = Some(argument);
        }

        let prefix = if name.is_empty() { called.clone() } else { name.to_string() };
        let taken = |p: &str| self.scopes.iter().any(|s| s.inside && s.prefix == p);
        let prefix = (1..)
            .map(|n| if n == 1 { prefix.clone() } else { format!("{prefix}_{n}") })
            .find(|p| !taken(p))
            .expect("endless");
        let outer = self.scopes.iter().position(|s| s.script == script && !s.inside);
        let outer = outer.expect("a function is in a script");
        let mut names = BTreeMap::new();
        for (parameter, argument) in function.takes.iter().zip(given) {
            let kind = types::read(&parameter.kind, false)?;
            let inner = format!("{prefix}.{}", parameter.name);
            let value = match (argument, &parameter.default) {
                (Some(argument), _) => {
                    let value = self.value(scope, &argument.value, &inner)?;
                    let what =
                        || format!("{} of {called}: {}", parameter.name, said(&argument.value));
                    self.fit(value, &kind, &what, argument.value.place)?
                }
                (None, Some(default)) => {
                    let value = self.value(outer, default, &inner)?;
                    self.fit(value, &kind, &|| said(default), default.place)?
                }
                (None, None) => {
                    return fault(place, format!("{called} needs {}", parameter.name));
                }
            };
            // Arithmetic that is used more than once is worth a layer.
            let value = match value {
                Value::Flow(Flow { tree: tree @ Tree::Call(..), kind })
                    if times(function, &parameter.name) > 1 =>
                {
                    let at = (self.scopes[scope].script, place);
                    let tree = Tree::Of(Source::Layer(self.formula(tree, &inner, at)?));
                    Value::Flow(Flow { tree, kind })
                }
                value => value,
            };
            names.insert(
                parameter.name.clone(),
                Known { value, place: parameter.place, used: true },
            );
        }

        let inner = self.scopes.len();
        self.scopes.push(Scope {
            script,
            names,
            prefix: prefix.clone(),
            inside: true,
            ..Scope::default()
        });
        self.look_ahead(inner, &function.body);
        self.calls.push(key);
        let (before, first) = (self.faults.len(), self.layers.len());
        for statement in &function.body {
            self.follow(inner, statement);
        }
        let result = self.result(inner, function, name, &prefix);
        self.finish(inner);
        self.bound.retain(|layer| *layer < first); // the caller has names for the results
        self.calls.pop();
        if result.is_ok() && self.faults.len() == before {
            self.unused(inner, &BTreeSet::new());
        }
        match result {
            Ok(value) => Ok(value),
            Err(fault) => {
                self.note(script, fault);
                Ok(Value::Broken)
            }
        }
    }

    fn result(&mut self, inner: usize, function: &Function, name: &str, prefix: &str) -> Is<Value> {
        let gives = types::read(&function.gives, true)?;
        let result = &function.result;
        let name = if name.is_empty() { prefix } else { name };
        let value = self.value(inner, result, name)?;
        match (gives, value) {
            (_, value @ (Value::Broken | Value::Later)) => Ok(value),
            (Type::Several(kinds), Value::Several(values)) if kinds.len() == values.len() => {
                let What::Tuple(exprs) = &result.what else {
                    return fault(result.place, "list the values after return");
                };
                let mut fitted = vec![];
                for ((value, kind), expr) in values.into_iter().zip(&kinds).zip(exprs) {
                    fitted.push(self.fit(value, kind, &|| said(expr), expr.place)?);
                }
                Ok(Value::Several(fitted))
            }
            (Type::Several(kinds), value) => {
                let count = if let Value::Several(v) = &value { v.len() } else { 1 };
                let why =
                    format!("{} says it gives {} values, not {count}", function.name, kinds.len());
                fault(result.place, why)
            }
            (kind, Value::Several(values)) => {
                let why = format!(
                    "{} says it gives {kind}, not {} values: write -> tuple[...]",
                    function.name,
                    values.len()
                );
                fault(result.place, why)
            }
            (kind, value) => self.fit(value, &kind, &|| said(result), result.place),
        }
    }

    /// A fixed setting of a layer.
    fn setting(
        &mut self,
        scope: usize,
        key: &str,
        argument: &Argument,
        settings: &mut Map<String, Json>,
    ) -> Is<bool> {
        let place = argument.value.place;
        let value = match self.value(scope, &argument.value, "")? {
            Value::Broken => return Ok(false),
            Value::Later => {
                self.waits = true;
                return Ok(true);
            }
            Value::Flow(flow) => {
                let why = format!(
                    "{key} is fixed when compiling, but {} is {}",
                    said(&argument.value),
                    flow.kind
                );
                return fault(place, why);
            }
            value => value,
        };
        let Some(json) = value.json() else {
            return fault(place, format!("{key} cannot be {}", value.kind()));
        };
        if settings.insert(key.into(), json).is_some() {
            return fault(argument.place, format!("{key} is given twice"));
        }
        Ok(true)
    }

    /// Weights as plain values, for layers that do not take a portfolio.
    fn plain(&mut self, source: Source, takes_weights: bool, name: &str, at: At) -> Is<Source> {
        match source {
            Source::Layer(layer)
                if !takes_weights && self.layers[layer].gives == Gives::Weights =>
            {
                Ok(Source::Layer(self.formula(Tree::Of(source), &format!("{name}.weights"), at)?))
            }
            source => Ok(source),
        }
    }

    fn layer(
        &mut self,
        scope: usize,
        kind: &'static Kind,
        word: &str,
        arguments: &[Argument],
        place: Place,
        name: &str,
    ) -> Is<Value> {
        let at = (self.scopes[scope].script, place);
        let inputs = functions::inputs(kind);
        let named = matches!(kind.takes, Takes::Named(_));
        let optional = inputs.names.iter().any(|(_, required)| !required);
        let first_setting = kind.settings.iter().find(|s| s.required).map(|s| s.key);
        let mut settings = Map::new();
        let mut given: Vec<(&'static str, &Argument)> = vec![];
        let (mut among, mut by, mut sound) = (None, None, true);
        let known = || {
            let keys = inputs.names.iter().map(|(n, _)| *n).filter(|_| !inputs.any);
            let mut keys: Vec<_> = keys.chain(kind.settings.iter().map(|s| s.key)).collect();
            keys.extend(kind.takes_among().then_some("among"));
            keys.extend(kind.takes_by().then_some("by"));
            keys.push("width");
            keys.join(", ")
        };
        for (i, argument) in arguments.iter().enumerate() {
            match argument.name.as_deref() {
                None if inputs.any => given.push(("", argument)),
                None if i < inputs.names.len() && (named || inputs.names[i].1) => {
                    given.push((inputs.names[i].0, argument));
                }
                None if i == inputs.names.len() && !optional && first_setting.is_some() => {
                    let key = first_setting.expect("just checked");
                    sound &= self.setting(scope, key, argument, &mut settings)?;
                }
                None => {
                    let why = format!("say what this is; {word} has {}", known());
                    return fault(argument.place, why);
                }
                Some("among") if kind.takes_among() => among = Some(argument),
                Some("by") if kind.takes_by() => by = Some(argument),
                Some(key) => {
                    if let Some((input, _)) = inputs.names.iter().find(|(n, _)| *n == key) {
                        if given.iter().any(|(n, _)| n == input) {
                            return fault(argument.place, format!("{key} is given twice"));
                        }
                        given.push((input, argument));
                    } else if key == "width" || kind.settings.iter().any(|s| s.key == key) {
                        sound &= self.setting(scope, key, argument, &mut settings)?;
                    } else {
                        let why = format!("{word} has no {key}; it has {}", known());
                        return fault(argument.place, why);
                    }
                }
            }
        }
        if let Some((missing, _)) = inputs
            .names
            .iter()
            .find(|(n, required)| *required && !given.iter().any(|(g, _)| g == n))
        {
            return fault(place, format!("{word} needs {missing}; it has {}", known()));
        }
        if given.is_empty() {
            return fault(place, format!("{word} needs values to work on"));
        }
        if let Some(setting) =
            kind.settings.iter().find(|s| s.required && !settings.contains_key(s.key))
        {
            if sound && !self.waits {
                return fault(place, format!("{word} needs {}=...", setting.key));
            }
        }
        if !inputs.any {
            let order = |n: &str| inputs.names.iter().position(|(known, _)| *known == n);
            given.sort_by_key(|(n, _)| order(n));
        }

        // The inputs, each checked for what this layer takes.
        let (mut found, mut truths, mut per_symbol) = (vec![], vec![], false);
        for (input, argument) in given {
            let expr = &argument.value;
            let what = if input.is_empty() || input == "x" {
                word.to_string()
            } else {
                format!("{word}: {input}")
            };
            let inner = match &expr.what {
                What::Call(of, _) => format!("{name}.{}", said(of)),
                _ if input.is_empty() => format!("{name}.value"),
                _ => format!("{name}.{input}"),
            };
            let value = self.value(scope, expr, &inner)?;
            let wants = match kind.takes {
                Takes::Named(slots) => slots.iter().find(|s| s.name == input).map(|s| s.wants),
                _ => None,
            };
            if let Takes::Pipe(fields) = kind.takes {
                match value {
                    Value::Pipe(pipe) => {
                        if let Some(missing) =
                            fields.iter().find(|f| !self.pipes[pipe].fields.iter().any(|g| g == *f))
                        {
                            return fault(expr.place, format!("{} has no {missing}", said(expr)));
                        }
                        per_symbol = !self.pipes[pipe].market;
                        found.push((input, Tree::Of(Source::Field(pipe, String::new()))));
                        continue;
                    }
                    Value::Broken => return Ok(Value::Broken),
                    _ => {
                        let why =
                            format!("{word} takes a whole pipe with {}", fields.join(" and "));
                        return fault(expr.place, why);
                    }
                }
            }
            let flow = match value {
                Value::Broken => {
                    sound = false;
                    continue;
                }
                Value::Later if named => {
                    found.push((input, Tree::Number(1.0)));
                    continue;
                }
                Value::Later => return Ok(Value::Later),
                Value::Flow(flow) => flow,
                other if named && !matches!(wants, Some(Wants::Risk | Wants::Factors)) => {
                    match other.number() {
                        Some(number) if number.is_finite() => {
                            found.push((input, Tree::Number(number)));
                            continue;
                        }
                        _ => {
                            return fault(expr.place, format!("{what} cannot be {}", other.kind()))
                        }
                    }
                }
                other => {
                    let why = format!("{what} takes values that change, not {}", other.kind());
                    return fault(expr.place, why);
                }
            };
            let (per, truth) = match (&flow.kind, wants) {
                (Type::Risk, Some(Wants::Risk)) | (Type::Factors, Some(Wants::Factors)) => {
                    (Per::Market, false)
                }
                (_, Some(Wants::Risk)) => {
                    let why = format!("{what} needs Risk, from covariance(...), not {}", flow.kind);
                    return fault(expr.place, why);
                }
                (_, Some(Wants::Factors)) => {
                    let why = format!(
                        "{what} needs Factors, from factors(...) or loadings(...), not {}",
                        flow.kind
                    );
                    return fault(expr.place, why);
                }
                (Type::Values { per, truth }, _) => (*per, *truth),
                (Type::Weights, _) => (Per::Symbol, false),
                (other, _) => {
                    return fault(
                        expr.place,
                        format!("{what} cannot take {} ({other})", said(expr)),
                    );
                }
            };
            if wants == Some(Wants::Market) && per == Per::Symbol {
                let why = format!(
                    "{what} is one value for the market, but {} has one per symbol",
                    said(expr)
                );
                return fault(expr.place, why);
            }
            per_symbol |= per == Per::Symbol;
            truths.push(truth);
            let here = (at.0, expr.place);
            if kind.takes == Takes::Field && !matches!(flow.tree, Tree::Of(Source::Field(..))) {
                let why = format!(
                    "{word} reads whole sessions of a field, such as bars.volume, not {}",
                    said(expr)
                );
                return fault(expr.place, why);
            }
            let source = self.source(flow.tree, &inner, here)?;
            let source = self.plain(source, kind.takes_weights, &inner, here)?;
            found.push((input, Tree::Of(source)));
        }
        let mut choose = |me: &mut Self, given: Option<&Argument>, key: &str, truth: bool| {
            let Some(argument) = given else { return Ok(None) };
            let expr = &argument.value;
            let inner = format!("{name}.{key}");
            let value = me.value(scope, expr, &inner)?;
            let flow = match value {
                Value::Broken => {
                    sound = false;
                    return Ok(None);
                }
                Value::Flow(flow) => flow,
                Value::Later => return Ok(None),
                other => {
                    let why = format!("{key} takes one value per symbol, not {}", other.kind());
                    return fault(expr.place, why);
                }
            };
            let shown = said(expr);
            match flow.kind {
                Type::Values { per: Per::Symbol, truth: true } => {}
                Type::Values { per: Per::Symbol, .. } if !truth => {}
                other => {
                    let wanted = if truth { "Symbols[bool]" } else { "Symbols[float]" };
                    let hint = match other {
                        Type::Values { per: Per::Symbol, .. } if shown != "this" => {
                            format!(": did you mean {shown} > 0?")
                        }
                        _ => String::new(),
                    };
                    return fault(
                        expr.place,
                        format!("{key} needs {wanted}, but {shown} is {other}{hint}"),
                    );
                }
            }
            me.source(flow.tree, &inner, (at.0, expr.place)).map(Some)
        };
        let among = choose(self, among, "among", true)?;
        let by = choose(self, by, "by", false)?;
        if !sound {
            return Ok(Value::Broken);
        }
        if kind.across_symbols && !per_symbol && !named {
            let why = format!("{word} compares symbols, but this is one value for the market");
            return fault(place, why);
        }
        let of = match kind.takes {
            Takes::Pipe(_) => match &found[0].1 {
                Tree::Of(Source::Field(pipe, _)) => Of::Pipe(*pipe),
                _ => unreachable!("only pipes come here"),
            },
            Takes::Named(_) => Of::Named(found),
            _ => {
                let source = |(_, tree)| match tree {
                    Tree::Of(source) => source,
                    _ => unreachable!("only layers with named inputs take numbers"),
                };
                Of::List(found.into_iter().map(source).collect())
            }
        };
        let grouped = by.is_some();
        let result = match kind.gives {
            Gives::Weights => Type::Weights,
            Gives::Risk => Type::Risk,
            Gives::Factors => Type::Factors,
            Gives::Market if !grouped => values(Per::Market, false),
            _ => {
                let per = if per_symbol || kind.across_symbols { Per::Symbol } else { Per::Market };
                let truth = kind.name == "keep_top"
                    || (matches!(kind.name, "lag" | "rolling_max" | "rolling_min")
                        && truths == [true]);
                values(per, truth)
            }
        };
        let layer = self.add(Draft {
            name: if name.is_empty() { word.into() } else { name.into() },
            kind: kind.name,
            of,
            among,
            by,
            data: vec![],
            features: vec![],
            settings,
            gives: kind.gives,
            at,
        })?;
        Ok(Value::Flow(Flow { tree: Tree::Of(Source::Layer(layer)), kind: result }))
    }

    fn trained(
        &mut self,
        scope: usize,
        data: Vec<String>,
        kind: &'static str,
        arguments: &[Argument],
        place: Place,
        name: &str,
    ) -> Is<Value> {
        let at = (self.scopes[scope].script, place);
        let settings_of = |k: &str| {
            let kind = Kind::find(k).expect("trained layers are types");
            kind.settings.iter().map(|s| s.key).collect::<Vec<_>>()
        };
        let mut keys = match kind {
            "" => vec!["history", "symbols", "state"],
            kind => settings_of(kind),
        };
        keys.push("width");
        let takes_weights = kind.is_empty() || Kind::find(kind).is_ok_and(|k| k.takes_weights);
        let (mut settings, mut of, mut features) = (Map::new(), vec![], vec![]);
        let (mut per, mut sound) = (Per::Market, true);
        for argument in arguments {
            let expr = &argument.value;
            let feature = match (&argument.name, &expr.what) {
                (Some(key), _) if keys.contains(&key.as_str()) => {
                    sound &= self.setting(scope, key, argument, &mut settings)?;
                    continue;
                }
                (Some(key), _) => key.clone(),
                (None, What::Name(name) | What::Field(_, name)) => name.clone(),
                _ => {
                    let why = "give this input the name that it had in training: ranker(gap=a - b)";
                    return fault(expr.place, why);
                }
            };
            let inner = format!("{name}.{feature}");
            let flow = match self.value(scope, expr, &inner)? {
                Value::Flow(flow) => flow,
                Value::Later | Value::Broken => {
                    sound = false;
                    continue;
                }
                other => {
                    let why =
                        format!("a trained model takes values that change, not {}", other.kind());
                    return fault(expr.place, why);
                }
            };
            match flow.kind {
                Type::Values { per: Per::Market, .. } => {}
                Type::Values { .. } | Type::Weights => per = Per::Symbol,
                other => {
                    let why = format!("a trained model cannot take {other}");
                    return fault(expr.place, why);
                }
            }
            if features.contains(&feature) {
                return fault(argument.place, format!("{feature} is given twice"));
            }
            let here = (at.0, expr.place);
            let source = self.source(flow.tree, &inner, here)?;
            of.push(self.plain(source, takes_weights, &inner, here)?);
            features.push(feature);
        }
        if !sound {
            return Ok(Value::Broken);
        }
        if of.is_empty() {
            return fault(place, "a trained model needs inputs: ranker(a, b)");
        }
        let layer = self.add(Draft {
            name: if name.is_empty() { "score".into() } else { name.into() },
            kind,
            of: Of::List(of),
            among: None,
            by: None,
            data,
            features,
            settings,
            gives: Gives::Values,
            at,
        })?;
        let tree = Tree::Of(Source::Layer(layer));
        Ok(Value::Flow(Flow { tree, kind: values(per, false) }))
    }

    /// The recipe, and where each of its parts is in the scripts. Only for a script without faults.
    pub fn recipe(&mut self) -> (Json, BTreeMap<String, At>) {
        // From the output back, so that what a script only mentions is left out.
        let mut wanted: BTreeSet<usize> = BTreeSet::new();
        let mut remembered: BTreeSet<usize> = BTreeSet::new();
        let mut grouped: BTreeSet<usize> = BTreeSet::new();
        let mut next: Vec<usize> = self.output.into_iter().collect();
        while let Some(layer) = next.pop() {
            if !wanted.insert(layer) {
                continue;
            }
            let draft = &self.layers[layer];
            let mut sources = vec![];
            match &draft.of {
                Of::List(list) => sources.extend(list),
                Of::Formula(tree) => tree.sources(&mut sources),
                Of::Named(named) => named.iter().for_each(|(_, tree)| tree.sources(&mut sources)),
                Of::Pipe(pipe) => {
                    let Ok(Kind { takes: Takes::Pipe(fields), .. }) = Kind::find(draft.kind) else {
                        unreachable!("only these take pipes")
                    };
                    self.pipes[*pipe].used.extend(fields.iter().map(|f| f.to_string()));
                }
            }
            for source in sources.into_iter().chain(&draft.among).chain(&draft.by) {
                match source {
                    Source::Layer(layer) => next.push(*layer),
                    Source::Memory(memory) => {
                        remembered.insert(*memory);
                        next.extend(self.memory[*memory].layer);
                    }
                    Source::Group(group) => drop(grouped.insert(*group)),
                    Source::Field(pipe, field) => {
                        self.pipes[*pipe].used.insert(field.clone());
                    }
                }
            }
        }
        // Memory of its own layer may have used groups and pipes, which the loop has seen too.
        let name = |source: &Source| match source {
            Source::Layer(layer) => self.layers[*layer].name.clone(),
            Source::Field(pipe, field) => format!("{}.{field}", self.pipes[*pipe].name),
            Source::Group(group) => format!("group.{}", self.groups[*group].0),
            Source::Memory(memory) => format!("memory.{}", self.memory[*memory].name),
        };
        let mut places = BTreeMap::new();
        let (mut layers, mut pipes) = (Map::new(), Map::new());
        for layer in wanted {
            let draft = &self.layers[layer];
            let mut out = draft.settings.clone();
            out.insert("type".into(), json!(draft.kind));
            let of = match &draft.of {
                Of::List(list) => json!(list.iter().map(name).collect::<Vec<_>>()),
                Of::Pipe(pipe) => json!(self.pipes[*pipe].name),
                Of::Formula(tree) => {
                    out.insert("value".into(), json!(tree.text(&name)));
                    let mut sources = vec![];
                    tree.sources(&mut sources);
                    json!(sources.into_iter().map(name).collect::<Vec<_>>())
                }
                Of::Named(named) => named
                    .iter()
                    .map(|(key, tree)| {
                        let given = match tree {
                            Tree::Number(n) => json!(n),
                            Tree::Of(source) => json!(name(source)),
                            Tree::Call(..) => unreachable!("these are layers by now"),
                        };
                        (key.to_string(), given)
                    })
                    .collect::<Map<_, _>>()
                    .into(),
            };
            if let Some(features) = of.as_array().filter(|of| {
                !draft.features.is_empty()
                    && !of
                        .iter()
                        .map(|o| o.as_str())
                        .eq(draft.features.iter().map(|f| Some(f.as_str())))
            }) {
                debug_assert_eq!(features.len(), draft.features.len());
                out.insert("features".into(), json!(draft.features));
            }
            out.insert("of".into(), of);
            for (key, source) in [("among", &draft.among), ("by", &draft.by)] {
                if let Some(source) = source {
                    out.insert(key.into(), json!(name(source)));
                }
            }
            if !draft.data.is_empty() {
                out.insert("data".into(), json!(draft.data));
            }
            places.insert(format!("layer {:?}", draft.name), draft.at);
            layers.insert(draft.name.clone(), out.into());
        }
        for pipe in &self.pipes {
            if pipe.used.is_empty() && (pipe.shared || pipe.at.is_none()) {
                continue;
            }
            let mut out = pipe.about.clone();
            let fields = pipe.fields.iter().filter(|f| !pipe.shared || pipe.used.contains(*f));
            out.insert("fields".into(), json!(fields.collect::<Vec<_>>()));
            if let Some(at) = pipe.at {
                places.insert(format!("pipe {:?}", pipe.name), at);
            }
            pipes.insert(pipe.name.clone(), out.into());
        }
        let mut recipe = self.header.settings.clone();
        let output = self.output.map(|o| self.layers[o].name.clone());
        recipe.insert("output".into(), json!({ "weights": output }));
        recipe.insert("pipes".into(), pipes.into());
        recipe.insert("layers".into(), layers.into());
        let groups = grouped.into_iter().map(|g| {
            let (name, symbols, at) = &self.groups[g];
            places.insert(format!("group {name:?}"), *at);
            (name.clone(), json!(symbols))
        });
        let groups: Map<_, _> = groups.collect();
        let memory = remembered.into_iter().filter_map(|m| {
            let Memory { name, kind, start, layer, at, .. } = &self.memory[m];
            places.insert(format!("memory {name:?}"), *at);
            let mut out = json!({ "layer": self.layers[(*layer)?].name, "per": per_of(kind) });
            if let Some(start) = start {
                out["start"] = json!(start);
            }
            Some((name.clone(), out))
        });
        let memory: Map<_, _> = memory.collect();
        for (key, part) in [("groups", groups), ("memory", memory)] {
            if !part.is_empty() {
                recipe.insert(key.into(), part.into());
            }
        }
        (recipe.into(), places)
    }

    /// Only what a layer in use needs.
    pub fn used_data(&self, recipe: &Json) -> BTreeSet<String> {
        let layers = recipe["layers"].as_object().into_iter().flatten();
        let data = layers.filter_map(|(_, l)| l["data"].as_array()).flatten();
        data.filter_map(|d| d.as_str().map(String::from)).collect()
    }
}

fn per_of(kind: &Type) -> Per {
    match kind {
        Type::Values { per: Per::Market, .. } => Per::Market,
        _ => Per::Symbol,
    }
}

/// Works out fixed numbers when compiling, by the rules that formulas have.
fn fixed(sign: &'static str, parts: &[Value], truth: bool, place: Place) -> Is<Value> {
    if sign == "if" {
        let Value::Truth(yes) = parts[0] else { unreachable!("checked") };
        return Ok(parts[if yes { 1 } else { 2 }].clone());
    }
    let whole = |v: &Value| if let Value::Whole(n) = v { Some(*n) } else { None };
    let all: Option<Vec<i64>> = parts.iter().map(whole).collect();
    if let Some(all) = all {
        let exact = match (sign, &all[..]) {
            ("+", [a, b]) => a.checked_add(*b),
            ("-", [a, b]) => a.checked_sub(*b),
            ("*", [a, b]) => a.checked_mul(*b),
            ("neg", [a]) => a.checked_neg(),
            ("%", [a, b]) => a.checked_rem_euclid(*b),
            ("^", [a, b]) => u32::try_from(*b).ok().and_then(|b| a.checked_pow(b)),
            ("min", all) => all.iter().min().copied(),
            ("max", all) => all.iter().max().copied(),
            ("abs", [a]) => a.checked_abs(),
            ("first", [a, ..]) => Some(*a),
            _ => None,
        };
        if let Some(n) = exact {
            return Ok(Value::Whole(n));
        }
    }
    let numbers = parts.iter().map(|p| Tree::Number(p.number().expect("checked"))).collect();
    let text = Tree::Call(sign, numbers).text(&|_| unreachable!("there are only numbers"));
    let number = Formula::read(&text, &[]).or_else(|why| fault(place, why))?.at(&|_| f64::NAN);
    if truth {
        return Ok(Value::Truth(number != 0.0));
    }
    if number.is_infinite() {
        return fault(place, "this is not a finite number");
    }
    let rounds = matches!(sign, "floor" | "ceil" | "round" | "count");
    if rounds && number.abs() < 1e15 {
        return Ok(Value::Whole(number as i64));
    }
    Ok(Value::Number(number))
}

fn mention(statement: &Statement, found: &mut BTreeSet<String>) {
    match &statement.does {
        Does::Assign { value, .. } | Does::Say(value) => names_in(value, found),
        Does::Import { .. } | Does::Define(_) => {}
    }
}

fn names_in(expr: &Expr, found: &mut BTreeSet<String>) {
    each_name(expr, &mut |name| {
        found.insert(name.into());
    });
}

fn each_name(expr: &Expr, tell: &mut dyn FnMut(&str)) {
    match &expr.what {
        What::Name(name) => tell(name),
        What::List(parts) | What::Tuple(parts) => parts.iter().for_each(|p| each_name(p, tell)),
        What::Field(of, _) | What::One(_, of) => each_name(of, tell),
        What::Index(a, b) | What::Two(_, a, b) => {
            each_name(a, tell);
            each_name(b, tell);
        }
        What::Call(of, arguments) => {
            each_name(of, tell);
            arguments.iter().for_each(|a| each_name(&a.value, tell));
        }
        What::Compare(first, rest) => {
            each_name(first, tell);
            rest.iter().for_each(|(_, v)| each_name(v, tell));
        }
        What::Choice { condition, yes, no } => {
            [condition, yes, no].into_iter().for_each(|p| each_name(p, tell));
        }
        What::Whole(_) | What::Number(_) | What::Text(_) | What::Truth(_) | What::None => {}
    }
}

/// How often a function uses one of its parameters.
fn times(function: &Function, name: &str) -> usize {
    let mut count = 0;
    let mut tell = |other: &str| count += usize::from(other == name);
    for statement in &function.body {
        if let Does::Assign { value, .. } = &statement.does {
            each_name(value, &mut tell);
        }
    }
    each_name(&function.result, &mut tell);
    count
}

/// How many letters have to change between two words.
fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.chars().enumerate() {
        let mut corner = i;
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let changed = corner + usize::from(x != *y);
            corner = row[j + 1];
            row[j + 1] = changed.min(row[j] + 1).min(corner + 1);
        }
    }
    row[b.len()]
}
