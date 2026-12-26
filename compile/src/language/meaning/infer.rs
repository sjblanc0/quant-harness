//! What `previous(x)` is while `x` has no value yet, from the lines that define it.
//!
//! A value can depend on itself, so each line is looked at again until nothing changes. This only
//! says what something would be if it is right. Mistakes are found when the lines are followed.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use super::*;

#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    /// Not known, or only known to depend on itself.
    Open,
    /// A number or a condition that is known when compiling.
    Fixed {
        truth: bool,
    },
    Values {
        per: Per,
        truth: bool,
    },
    Weights,
    Pipe(Per),
    Several(Vec<Shape>),
    Function(usize, Rc<Function>),
    Trained,
    /// A covariance matrix or factor loadings.
    Known(Type),
    /// Text or a list.
    Other,
}

pub type Shapes = BTreeMap<String, Shape>;

/// Where names are looked up: first among these, then in a scope, then around it.
struct View<'v> {
    names: Shapes,
    scope: usize,
    around: Option<&'v View<'v>>,
}

#[derive(Default)]
struct Calls {
    /// By function and what it was given, so that each is only looked at once.
    known: BTreeMap<String, Shape>,
    open: BTreeSet<String>,
}

impl Shape {
    fn of(value: &Value, pipes: &[Pipe]) -> Shape {
        match value {
            Value::Flow(flow) => match &flow.kind {
                Type::Values { per, truth } => Shape::Values { per: *per, truth: *truth },
                Type::Weights => Shape::Weights,
                kind => Shape::Known(kind.clone()),
            },
            Value::Whole(_) | Value::Number(_) => Shape::Fixed { truth: false },
            Value::Truth(_) => Shape::Fixed { truth: true },
            Value::Pipe(pipe) => Shape::Pipe(per(pipes[*pipe].market)),
            Value::Trained(..) => Shape::Trained,
            Value::Several(parts) => {
                Shape::Several(parts.iter().map(|p| Shape::of(p, pipes)).collect())
            }
            Value::Function(script, function) => Shape::Function(*script, function.clone()),
            Value::List(parts) if parts.iter().any(|p| matches!(p, Value::Trained(..))) => {
                Shape::Trained
            }
            Value::Text(_) | Value::List(_) => Shape::Other,
            Value::None | Value::Later | Value::Broken => Shape::Open,
        }
    }

    fn per_symbol(&self) -> bool {
        matches!(self, Shape::Values { per: Per::Symbol, .. } | Shape::Weights)
            || *self == Shape::Pipe(Per::Symbol)
    }

    fn truth(&self) -> bool {
        matches!(self, Shape::Values { truth: true, .. } | Shape::Fixed { truth: true })
    }

    /// The type to remember it as.
    pub fn kind(&self) -> Type {
        match self {
            Shape::Values { per, truth } => values(*per, *truth),
            Shape::Fixed { truth } => values(Per::Market, *truth),
            Shape::Weights => Type::Weights,
            Shape::Known(kind) => kind.clone(),
            _ => values(Per::Market, false),
        }
    }
}

fn per(market: bool) -> Per {
    if market {
        Per::Market
    } else {
        Per::Symbol
    }
}

/// Arithmetic, by the rules of [`Meaning::combine`].
fn combined(sign: &str, parts: &[Shape]) -> Shape {
    let results = if sign == "if" { &parts[1.min(parts.len())..] } else { parts };
    let known: Vec<_> = results.iter().filter(|p| **p != Shape::Open).collect();
    let truth = match sign {
        "and" | "or" | "not" | "<" | "<=" | ">" | ">=" | "==" | "!=" | "missing" => true,
        "if" | "first" if known.is_empty() => return Shape::Open,
        "if" | "first" => known.iter().all(|p| p.truth()),
        _ => false,
    };
    if parts.iter().all(|p| matches!(p, Shape::Fixed { .. })) {
        return Shape::Fixed { truth };
    }
    Shape::Values { per: per(!parts.iter().any(Shape::per_symbol)), truth }
}

impl Meaning<'_> {
    /// What each name will be that `lines` define in this scope, as far as it has no value yet.
    pub(super) fn infer(&self, scope: usize, lines: &[Statement]) -> Shapes {
        let names = BTreeMap::new();
        let mut view = View { names, scope, around: None };
        let script = self.scopes[scope].script;
        self.settle(&mut view, script, lines, &mut Calls::default());
        view.names
    }

    fn settle(&self, view: &mut View, script: usize, lines: &[Statement], calls: &mut Calls) {
        let mut targets = 0;
        for line in lines {
            match &line.does {
                Does::Define(function) => {
                    let shape = Shape::Function(script, Rc::new(function.clone()));
                    view.names.entry(function.name.clone()).or_insert(shape);
                }
                Does::Assign { targets: names, .. } => targets += names.len(),
                _ => {}
            }
        }
        // Each name changes at most three times: to a condition, a number, and one per symbol.
        for _ in 0..=3 * targets {
            let mut changed = false;
            let mut done = BTreeSet::new();
            for line in lines {
                let Does::Assign { targets, value } = &line.does else { continue };
                let shape = self.shape(view, value, calls);
                for (i, (name, _)) in targets.iter().enumerate() {
                    if !done.insert(name) {
                        continue; // a second value for a name is a mistake
                    }
                    let part = match &shape {
                        _ if targets.len() == 1 => shape.clone(),
                        Shape::Several(parts) => parts.get(i).cloned().unwrap_or(Shape::Open),
                        _ => Shape::Open,
                    };
                    if view.names.get(name) != Some(&part) {
                        view.names.insert(name.clone(), part);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
            if view.around.is_none() {
                calls.known.clear(); // functions can use names of the script
            }
        }
    }

    fn named(&self, view: &View, name: &str) -> Option<Shape> {
        if let Some((_, known)) = self.find(view.scope, name) {
            if view.around.is_none() {
                return Some(Shape::of(&known.value, &self.pipes));
            }
        }
        if let Some(shape) = view.names.get(name) {
            return Some(shape.clone());
        }
        match view.around {
            Some(around) => self.named(around, name),
            None => None,
        }
    }

    fn shape(&self, view: &View, expr: &Expr, calls: &mut Calls) -> Shape {
        let mut each = |parts: &[&Expr]| -> Vec<Shape> {
            parts.iter().map(|p| self.shape(view, p, calls)).collect()
        };
        match &expr.what {
            What::Name(name) if name == "nan" => Shape::Fixed { truth: false },
            What::Name(name) => self.named(view, name).unwrap_or(Shape::Open),
            What::Whole(_) | What::Number(_) => Shape::Fixed { truth: false },
            What::Truth(_) => Shape::Fixed { truth: true },
            What::Text(_) => Shape::Other,
            What::None => Shape::Open,
            What::List(parts) | What::Tuple(parts) => {
                let found = each(&parts.iter().collect::<Vec<_>>());
                match &expr.what {
                    What::Tuple(_) => Shape::Several(found),
                    _ if found.contains(&Shape::Trained) => Shape::Trained,
                    _ => Shape::Other,
                }
            }
            What::Field(of, field) => {
                if let What::Name(name) = &of.what {
                    if (name == "account" || name == "now") && self.named(view, name).is_none() {
                        return Shape::Values { per: per(field != "weight"), truth: false };
                    }
                }
                match self.shape(view, of, calls) {
                    Shape::Pipe(per) => Shape::Values { per, truth: false },
                    _ => Shape::Open,
                }
            }
            What::One("not", of) => combined("not", &each(&[of])),
            What::One(_, of) => combined("neg", &each(&[of])),
            What::Two(sign, a, b) => combined(sign, &each(&[a, b])),
            What::Compare(first, rest) => {
                let mut parts = vec![&**first];
                parts.extend(rest.iter().map(|(_, value)| value));
                combined("<", &each(&parts))
            }
            What::Choice { condition, yes, no } => combined("if", &each(&[condition, yes, no])),
            What::Call(of, arguments) => self.called(view, of, arguments, calls),
        }
    }

    fn called(&self, view: &View, of: &Expr, arguments: &[Argument], calls: &mut Calls) -> Shape {
        let own = match &of.what {
            What::Name(name) => self.named(view, name),
            _ => None,
        };
        let given: Vec<(Option<&str>, Shape)> = arguments
            .iter()
            .map(|a| (a.name.as_deref(), self.shape(view, &a.value, calls)))
            .collect();
        let inputs = given.iter().filter(|(name, _)| !matches!(name, Some("among" | "by")));
        let per_symbol = inputs.clone().any(|(_, shape)| shape.per_symbol());
        match own {
            Some(Shape::Function(script, function)) => {
                return self.result_of(view, script, &function, given, calls);
            }
            Some(_) => return Shape::Values { per: per(!per_symbol), truth: false }, // trained
            None => {}
        }
        let What::Name(word) = &of.what else {
            return Shape::Values { per: per(!per_symbol), truth: false };
        };
        let first = given.first().map_or(Shape::Open, |(_, shape)| shape.clone());
        match word.as_str() {
            "pipe" => {
                let market = arguments.iter().any(|a| {
                    a.name.as_deref() == Some("per")
                        && a.value.what == What::Text("market".to_string())
                });
                return Shape::Pipe(per(market));
            }
            "group" => return Shape::Values { per: Per::Symbol, truth: true },
            "float32" => return first,
            "previous" => {
                return match first {
                    Shape::Weights => Shape::Values { per: Per::Symbol, truth: false },
                    Shape::Fixed { truth } => Shape::Values { per: Per::Market, truth },
                    other => other,
                }
            }
            _ => {}
        }
        if functions::arithmetic(word).is_some() {
            let parts: Vec<_> = given.into_iter().map(|(_, shape)| shape).collect();
            return combined(word, &parts);
        }
        let Some(kind) = functions::layer(word) else { return Shape::Open };
        let grouped = arguments.iter().any(|a| a.name.as_deref() == Some("by"));
        match kind.gives {
            Gives::Weights => Shape::Weights,
            Gives::Risk => Shape::Known(Type::Risk),
            Gives::Factors => Shape::Known(Type::Factors),
            Gives::Market if !grouped => Shape::Values { per: Per::Market, truth: false },
            _ => {
                let truth = gives_truth(kind, first.truth());
                Shape::Values { per: per(!per_symbol && !kind.across_symbols), truth }
            }
        }
    }

    fn result_of(
        &self,
        view: &View,
        script: usize,
        function: &Function,
        given: Vec<(Option<&str>, Shape)>,
        calls: &mut Calls,
    ) -> Shape {
        let Some(outer) = self.scopes.iter().position(|s| s.script == script && !s.inside) else {
            return Shape::Open;
        };
        // Names of the script, which can be further down if this is the script that is inferred.
        let mut around = view;
        while let Some(next) = around.around {
            around = next;
        }
        let mut root = View { names: Shapes::new(), scope: outer, around: None };
        if self.scopes[around.scope].script == script {
            root.names.extend(around.names.iter().filter_map(|(name, shape)| {
                let whole = around.scope == outer || matches!(shape, Shape::Function(..));
                whole.then(|| (name.clone(), shape.clone()))
            }));
        }
        let mut names = Shapes::new();
        for (i, parameter) in function.takes.iter().enumerate() {
            let named = |(name, _): &&(Option<&str>, Shape)| *name == Some(&*parameter.name);
            let found = given.get(i).filter(|(name, _)| name.is_none());
            let shape = match (found.or_else(|| given.iter().find(named)), &parameter.default) {
                (Some((_, shape)), _) => shape.clone(),
                (None, Some(default)) => self.shape(&root, default, calls),
                (None, None) => Shape::Open,
            };
            names.insert(parameter.name.clone(), shape);
        }
        let key = format!("{script}.{} {names:?}", function.name);
        if let Some(known) = calls.known.get(&key) {
            return known.clone();
        }
        let name = format!("{script}.{}", function.name);
        if !calls.open.insert(name.clone()) {
            return Shape::Open; // it uses itself, which is a mistake
        }
        let mut inner = View { names, scope: outer, around: Some(&root) };
        self.settle(&mut inner, script, &function.body, calls);
        let shape = self.shape(&inner, &function.result, calls);
        calls.open.remove(&name);
        calls.known.insert(key, shape.clone());
        shape
    }
}
