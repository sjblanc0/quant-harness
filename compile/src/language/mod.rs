//! The language that models are written in: a part of Python's syntax, read here and never run.

mod functions;
mod meaning;
mod stubs;
mod syntax;
#[cfg(test)]
mod tests;
mod tokens;
mod types;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::{build_with, Model, Problems, Result, Widths};
use meaning::{At, Meaning};
pub use stubs::stubs;

/// Where something is in a script. Both count from 1, and columns count characters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    pub line: usize,
    pub column: usize,
}

/// Something wrong with a script.
#[derive(Debug, Clone, PartialEq)]
pub struct Fault {
    pub place: Place,
    pub why: String,
}

impl Fault {
    pub fn new(place: Place, why: impl Into<String>) -> Fault {
        Fault { place, why: why.into() }
    }

    /// The problem, and below it the line with a mark where it is.
    pub fn explain(&self, file: &str, text: &str) -> String {
        let Place { line, column } = self.place;
        let mut out = format!("{file}:{line}:{column}: {}", self.why);
        let shown = text.lines().nth(line - 1).unwrap_or_default().trim_end();
        if !shown.is_empty() {
            let indent = shown.chars().take_while(|c| *c == ' ').count();
            let mark = " ".repeat((column - 1).saturating_sub(indent.min(column - 1)));
            let (line, mark) = part(shown.trim_start(), mark.len());
            out.push_str(&format!("\n    {line}\n    {}^", " ".repeat(mark)));
        }
        out
    }
}

/// The part of a long line around a column, and the column in it.
fn part(line: &str, column: usize) -> (String, usize) {
    const WIDTH: usize = 100;
    let length = line.chars().count();
    if length <= WIDTH {
        return (line.into(), column);
    }
    let from = column.saturating_sub(WIDTH / 2).min(length - WIDTH);
    let (before, after) = (if from > 0 { "..." } else { "" }, length > from + WIDTH);
    let shown: String = line.chars().skip(from).take(WIDTH).collect();
    let end = if after { "..." } else { "" };
    (format!("{before}{shown}{end}"), column - from + before.len())
}

/// A file of the language.
#[derive(Debug, Clone)]
pub struct Script {
    /// What messages call it.
    pub file: String,
    pub text: String,
}

/// What a name imported from Python turned out to be.
#[derive(Debug, Clone, PartialEq)]
pub enum Given {
    /// A trained model, by the type of its layer.
    Trained(&'static str),
    Several(Vec<&'static str>),
    /// Text, a number or a list of them.
    Fixed(Value),
    /// Something that a script cannot use, and why.
    Refused(String),
}

/// What a script takes from outside. Nothing is needed to check one.
#[derive(Debug, Clone, Default)]
pub struct Supply {
    /// Trained data by the name that the script uses: the type of its layer. It replaces an import.
    pub data: BTreeMap<String, &'static str>,
    /// What the Python modules it imports have.
    pub modules: BTreeMap<String, BTreeMap<String, Given>>,
}

/// A script and those it imports, with every type checked.
#[derive(Debug, Clone)]
pub struct Checked {
    /// The same model as pipes, layers and an output.
    pub recipe: Value,
    pub universe: Option<Vec<String>>,
    pub through: Option<String>,
    /// Trained data that it uses. From Python: module, name, and which of a list.
    pub data: BTreeMap<String, Option<(String, String, usize)>>,
    /// The Python modules it imports, and what from each.
    pub python: BTreeMap<String, BTreeSet<String>>,
    /// Set if it depends on Python that has not been run, so that some checks are left.
    pub waits: bool,
    /// Functions that nothing calls. Only their syntax is checked.
    pub unused: Vec<String>,
    scripts: Vec<Script>,
    places: BTreeMap<String, At>,
}

/// The function that makes a type of layer, if there is one.
pub(crate) fn called(kind: &'static str) -> Option<&'static str> {
    let name = functions::called(kind);
    functions::layer(name).map(|_| name)
}

/// The names that have a meaning of their own in a script.
pub fn words() -> Vec<&'static str> {
    functions::words()
}

/// The type of a layer that can be trained, by its name.
pub fn trained_kind(name: &str) -> Option<&'static str> {
    types::TRAINED.iter().copied().find(|kind| *kind == name)
}

/// Follow a script. Other scripts are looked up in `folder`.
pub fn check(script: Script, folder: &Path, supply: &Supply) -> Result<Checked> {
    let open = |module: &str| open(folder, module);
    let mut meaning = Meaning::of(script, supply, &open);
    if !meaning.faults.is_empty() {
        let mut faults = std::mem::take(&mut meaning.faults);
        faults.sort_by_key(|(script, fault)| (*script, fault.place.line, fault.place.column));
        let explain = |(script, fault): (usize, Fault)| {
            let Script { file, text } = &meaning.scripts[script];
            fault.explain(file, text)
        };
        return Err(Problems(faults.into_iter().map(explain).collect()));
    }
    let (recipe, places) = meaning.recipe();
    let used = meaning.used_data(&recipe);
    let mut data = std::mem::take(&mut meaning.data);
    data.retain(|name, _| used.contains(name));
    Ok(Checked {
        recipe,
        universe: meaning.header.universe.take(),
        through: meaning.header.through.take(),
        data,
        python: std::mem::take(&mut meaning.python),
        waits: meaning.waits,
        unused: std::mem::take(&mut meaning.unused),
        scripts: std::mem::take(&mut meaning.scripts),
        places,
    })
}

/// Another script, or None if the module is not one.
fn open(folder: &Path, module: &str) -> Option<std::result::Result<(String, String), String>> {
    let path: PathBuf = module.split('.').collect();
    let (script, python) = (path.with_extension("strata"), path.with_extension("py"));
    let file = folder.join(&script);
    if !file.is_file() {
        return None;
    }
    if folder.join(&python).is_file() {
        let (script, python) = (script.display(), python.display());
        return Some(Err(format!("there are both {script} and {python}: rename one of them")));
    }
    let shown = file.display().to_string();
    Some(match fs::read_to_string(&file) {
        Ok(text) => Ok((shown, text)),
        Err(e) => Err(format!("{shown}: {e}")),
    })
}

impl Checked {
    /// Compile it. What is given here replaces what the script says.
    pub fn build(
        &self,
        data: &BTreeMap<String, Vec<u8>>,
        universe: Option<Vec<String>>,
        through: Option<&str>,
        widths: &Widths,
    ) -> Result<Model> {
        if self.waits {
            let modules: Vec<_> = self.python.keys().cloned().collect();
            let modules = modules.join(", ");
            return Err(format!(
                "{} imports {modules} from Python, which only the Python package strata can run; \
                 or give the trained models with --data",
                self.scripts[0].file
            )
            .into());
        }
        let missing = |what: &str| {
            let file = &self.scripts[0].file;
            Problems::from(format!("{file}: say {what} in model(...), or when compiling"))
        };
        let universe = universe.or_else(|| self.universe.clone());
        let universe = universe.ok_or_else(|| missing("universe=[...]"))?;
        let through = through.or(self.through.as_deref());
        let through = through.ok_or_else(|| missing("through=\"YYYY-MM-DD\""))?;
        build_with(&self.recipe.to_string(), data, universe, through, widths)
            .map_err(|problems| self.locate(problems))
    }

    /// Adds where in the script each problem is.
    pub fn locate(&self, problems: Problems) -> Problems {
        let locate = |problem: String| {
            let at = self.places.iter().find_map(|(what, at)| {
                problem.strip_prefix(what.as_str())?.starts_with(": ").then_some(at)
            });
            let Some((script, place)) = at else {
                return format!("{}: {problem}", self.scripts[0].file);
            };
            let Script { file, text } = &self.scripts[*script];
            Fault::new(*place, problem).explain(file, text)
        };
        Problems(problems.0.into_iter().map(locate).collect())
    }
}

/// The syntax of a script as JSON. Only for tests, which compare it with Python's own reading.
#[doc(hidden)]
pub fn syntax_of(file: &str, text: &str) -> Result<String> {
    match syntax::read(text) {
        Ok(script) => Ok(syntax::to_json(&script).to_string()),
        Err(faults) => Err(explain(&faults, file, text)),
    }
}

fn explain(faults: &[Fault], file: &str, text: &str) -> Problems {
    Problems(faults.iter().map(|fault| fault.explain(file, text)).collect())
}
