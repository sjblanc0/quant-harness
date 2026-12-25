//! The language that models are written in: a part of Python's syntax, read here and never run.

mod syntax;
mod tokens;

use crate::{Problems, Result};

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
            out.push_str(&format!("\n    {}\n    {mark}^", shown.trim_start()));
        }
        out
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
