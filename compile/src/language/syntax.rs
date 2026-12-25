//! Reads a script into a tree. The syntax is a part of Python's: see docs/language.md.

use serde_json::{json, Value};

use super::tokens::{split, Token};
use super::{Fault, Place};

/// Deepest nesting, so that a hostile script cannot exhaust the stack.
const DEEPEST: usize = 60;
/// Most operators of one strength in a row, for the same reason.
const LONGEST: usize = 200;

#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    pub place: Place,
    pub what: What,
}

#[derive(Debug, Clone, PartialEq)]
pub enum What {
    Name(String),
    Whole(i64),
    Number(f64),
    Text(String),
    Truth(bool),
    None,
    List(Vec<Expr>),
    Tuple(Vec<Expr>),
    /// `value.name`
    Field(Box<Expr>, String),
    /// `value[index]`, which only types have.
    Index(Box<Expr>, Box<Expr>),
    Call(Box<Expr>, Vec<Argument>),
    /// `-`, `+` or `not`
    One(&'static str, Box<Expr>),
    Two(&'static str, Box<Expr>, Box<Expr>),
    /// `a < b <= c`: the first value, and each comparison with what follows it.
    Compare(Box<Expr>, Vec<(&'static str, Expr)>),
    /// `yes if condition else no`
    Choice {
        condition: Box<Expr>,
        yes: Box<Expr>,
        no: Box<Expr>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Argument {
    pub place: Place,
    pub name: Option<String>,
    pub value: Expr,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Statement {
    pub place: Place,
    pub does: Does,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Does {
    Import {
        module: String,
        names: Vec<Imported>,
    },
    /// `a = value`, `a: Type = value` or `a, b = value`
    Assign {
        targets: Vec<(String, Place)>,
        kind: Option<Expr>,
        value: Expr,
    },
    Define(Function),
    /// A call that stands alone, or text that documents the script.
    Say(Expr),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Imported {
    pub place: Place,
    pub name: String,
    /// What the script calls it.
    pub local: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    pub name: String,
    pub takes: Vec<Parameter>,
    pub gives: Expr,
    pub body: Vec<Statement>,
    pub result: Expr,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Parameter {
    pub place: Place,
    pub name: String,
    pub kind: Expr,
    pub default: Option<Expr>,
}

/// Python's words that a script cannot use, and what to do instead.
const REFUSED: &[(&str, &str)] = &[
    ("if", "write a value that depends on a condition instead: x = a if condition else b"),
    ("elif", "write a value that depends on a condition instead: x = a if condition else b"),
    ("else", "there is no value before it that depends on a condition"),
    ("for", "there are no loops: write the lines out, or a function for what repeats"),
    ("while", "there are no loops: write the lines out, or a function for what repeats"),
    ("class", "there are no classes: use a function, or a pipe(...) for an input"),
    ("lambda", "define a function with def instead"),
    ("import", "write from FILE import NAME"),
    ("del", "names cannot be removed"),
    ("pass", "a function needs a return"),
    ("try", "nothing can fail while a model runs: use missing(x) and first(x, y)"),
    ("except", "nothing can fail while a model runs: use missing(x) and first(x, y)"),
    ("finally", "nothing can fail while a model runs: use missing(x) and first(x, y)"),
    ("raise", "nothing can fail while a model runs: use missing(x) and first(x, y)"),
    ("assert", "nothing can fail while a model runs: use missing(x) and first(x, y)"),
    ("with", "a script only describes a model"),
    ("async", "a script only describes a model"),
    ("await", "a script only describes a model"),
    ("yield", "a script only describes a model"),
    ("global", "names of the script can be read in every function, and none can be changed"),
    ("nonlocal", "names of the script can be read in every function, and none can be changed"),
    ("break", "there are no loops"),
    ("continue", "there are no loops"),
    ("in", "compare with == and join with or"),
    ("is", "compare with =="),
];

/// Words with a meaning of their own, which are no names.
const WORDS: &[&str] =
    &["and", "or", "not", "def", "return", "from", "as", "True", "False", "None"];

pub fn read(text: &str) -> Result<Vec<Statement>, Vec<Fault>> {
    let tokens = split(text).map_err(|fault| vec![fault])?;
    let mut reader = Reader { tokens, at: 0, depth: 0 };
    let (mut script, mut faults) = (vec![], vec![]);
    while *reader.peek() != Token::End {
        match reader.statement(false) {
            Ok(statement) => script.push(statement),
            Err(fault) => {
                faults.push(fault);
                reader.recover();
            }
        }
    }
    if faults.is_empty() {
        Ok(script)
    } else {
        Err(faults)
    }
}

struct Reader {
    tokens: Vec<(Token, Place)>,
    at: usize,
    depth: usize,
}

type Read<T> = Result<T, Fault>;

impl Reader {
    fn peek(&self) -> &Token {
        &self.tokens[self.at].0
    }

    fn place(&self) -> Place {
        self.tokens[self.at].1
    }

    fn next(&mut self) -> Token {
        let token = self.peek().clone();
        if token != Token::End {
            self.at += 1;
        }
        token
    }

    fn sees(&self, sign: &str) -> bool {
        matches!(self.peek(), Token::Sign(s) if *s == sign)
    }

    fn take(&mut self, sign: &str) -> bool {
        let there = self.sees(sign);
        self.at += usize::from(there);
        there
    }

    fn sees_word(&self, word: &str) -> bool {
        matches!(self.peek(), Token::Name(w) if w == word)
    }

    fn take_word(&mut self, word: &str) -> bool {
        let there = self.sees_word(word);
        self.at += usize::from(there);
        there
    }

    fn need(&mut self, sign: &str) -> Read<()> {
        match self.take(sign) {
            true => Ok(()),
            false => Err(self.surprise(&format!("{sign} is missing before"))),
        }
    }

    /// Explains why the next token does not fit.
    fn surprise(&self, before: &str) -> Fault {
        let place = self.place();
        let what = match self.peek() {
            Token::Name(word) => {
                if let Some((_, instead)) = REFUSED.iter().find(|(w, _)| w == word) {
                    return Fault::new(place, format!("{word} cannot be used here: {instead}"));
                }
                word.clone()
            }
            Token::Whole(n) => n.to_string(),
            Token::Number(n) => n.to_string(),
            Token::Text(text) => format!("{text:?}"),
            Token::Sign(sign) => {
                let instead = match *sign {
                    "^" => "for a power, write **",
                    "&" => "write and",
                    "|" => "write or",
                    "~" => "write not",
                    "//" => "write floor(a / b)",
                    "+=" | "-=" | "*=" | "/=" | "%=" | "**=" | "//=" | "@=" | "&=" | "|="
                    | "^=" | ">>=" | "<<=" => {
                        "a name keeps its value: give the new value a new name"
                    }
                    ":=" => "give it a name on a line of its own",
                    ";" => "write each statement on a line of its own",
                    "{" => "there are no dictionaries or sets: use lists or named arguments",
                    "@" => "there are no decorators, and * multiplies",
                    _ => "",
                };
                if !instead.is_empty() {
                    return Fault::new(place, format!("{sign} cannot be used here: {instead}"));
                }
                sign.to_string()
            }
            Token::Line | Token::Dedent | Token::End => "the end of the line".into(),
            Token::Indent => {
                return Fault::new(place, "this line is indented, but follows no def");
            }
        };
        Fault::new(place, format!("{before} {what}"))
    }

    /// Goes to the next statement that is not indented, to look for more problems there.
    fn recover(&mut self) {
        loop {
            match self.peek() {
                Token::End => return,
                Token::Line => {
                    self.at += 1;
                    let mut deep = 0;
                    if *self.peek() == Token::Indent {
                        loop {
                            match self.next() {
                                Token::Indent => deep += 1,
                                Token::Dedent => deep -= 1,
                                Token::End => return,
                                _ => {}
                            }
                            if deep == 0 {
                                break;
                            }
                        }
                    }
                    while *self.peek() == Token::Dedent {
                        self.at += 1;
                    }
                    return;
                }
                _ => self.at += 1,
            }
        }
    }

    fn name(&mut self, what: &str) -> Read<(String, Place)> {
        let place = self.place();
        match self.peek() {
            Token::Name(word) if !WORDS.contains(&word.as_str()) => {
                if REFUSED.iter().any(|(w, _)| w == word) {
                    return Err(self.surprise(""));
                }
                let word = word.clone();
                self.at += 1;
                Ok((word, place))
            }
            _ => Err(self.surprise(&format!("{what} is missing before"))),
        }
    }

    fn line(&mut self) -> Read<()> {
        match self.peek() {
            Token::Line => {
                self.at += 1;
                Ok(())
            }
            _ => Err(self.surprise("the line should end before")),
        }
    }

    fn statement(&mut self, inside: bool) -> Read<Statement> {
        let place = self.place();
        let Token::Name(word) = self.peek().clone() else {
            if *self.peek() == Token::Indent {
                return Err(self.surprise(""));
            }
            return self.simple(place);
        };
        match word.as_str() {
            "from" if inside => Err(Fault::new(place, "imports go to the top of the script")),
            "from" => self.import(place),
            "def" if inside => {
                Err(Fault::new(place, "a function cannot be defined inside another"))
            }
            "def" => self.define(place),
            "return" => Err(Fault::new(place, "return is the last line of a function")),
            _ => self.simple(place),
        }
    }

    fn import(&mut self, place: Place) -> Read<Statement> {
        self.at += 1;
        if self.sees(".") || self.sees("...") {
            let why = "write the name of the file without dots before it; it is looked up next to \
                       the script";
            return Err(Fault::new(self.place(), why));
        }
        let mut module = self.name("the name of a file")?.0;
        while self.take(".") {
            module = format!("{module}.{}", self.name("a name")?.0);
        }
        if !self.take_word("import") {
            return Err(self.surprise("import is missing before"));
        }
        if self.sees("*") {
            return Err(Fault::new(self.place(), "list the names to import instead of *"));
        }
        let inside = self.take("(");
        let mut names = vec![];
        loop {
            let (name, place) = self.name("a name")?;
            let local = if self.take_word("as") { self.name("a name")?.0 } else { name.clone() };
            names.push(Imported { place, name, local });
            if !self.take(",") || (inside && self.sees(")")) {
                break;
            }
        }
        if inside {
            self.need(")")?;
        }
        self.line()?;
        Ok(Statement { place, does: Does::Import { module, names } })
    }

    fn define(&mut self, place: Place) -> Read<Statement> {
        self.at += 1;
        let name = self.name("the name of the function")?.0;
        self.need("(")?;
        let mut takes: Vec<Parameter> = vec![];
        while !self.take(")") {
            if self.sees("*") || self.sees("**") || self.sees("/") {
                let why = "a function takes a fixed list of values, each with a name";
                return Err(Fault::new(self.place(), why));
            }
            let (name, place) = self.name("a name")?;
            if takes.iter().any(|p| p.name == name) {
                return Err(Fault::new(place, format!("{name} is there twice")));
            }
            if !self.take(":") {
                let why = format!("write the type of {name}, such as {name}: Symbols[float]");
                return Err(Fault::new(place, why));
            }
            let kind = self.kind()?;
            let default = if self.take("=") { Some(self.value()?) } else { None };
            if default.is_none() && takes.last().is_some_and(|p| p.default.is_some()) {
                let why = format!("{name} has no default, so it goes before those that have one");
                return Err(Fault::new(place, why));
            }
            takes.push(Parameter { place, name, kind, default });
            if !self.take(",") {
                self.need(")")?;
                break;
            }
        }
        if !self.take("->") {
            let why = format!("write what {name} gives, such as -> Symbols[float]");
            return Err(Fault::new(self.place(), why));
        }
        let gives = self.kind()?;
        self.need(":")?;
        if *self.peek() != Token::Line {
            // `def f(x: float) -> float: return x`
            let result = self.give()?;
            let does = Does::Define(Function { name, takes, gives, body: vec![], result });
            return Ok(Statement { place, does });
        }
        self.at += 1;
        if *self.peek() != Token::Indent {
            return Err(Fault::new(self.place(), "indent the lines of the function"));
        }
        self.at += 1;
        let mut body = vec![];
        let result = loop {
            if self.sees_word("return") {
                break self.give()?;
            }
            if *self.peek() == Token::Dedent {
                let why = format!("{name} needs a return as its last line");
                return Err(Fault::new(place, why));
            }
            body.push(self.statement(true)?);
        };
        if *self.peek() != Token::Dedent {
            return Err(Fault::new(self.place(), "nothing can follow the return of a function"));
        }
        self.at += 1;
        Ok(Statement { place, does: Does::Define(Function { name, takes, gives, body, result }) })
    }

    fn give(&mut self) -> Read<Expr> {
        if !self.take_word("return") {
            return Err(self.surprise("return is missing before"));
        }
        let result = self.values()?;
        self.line()?;
        Ok(result)
    }

    fn simple(&mut self, place: Place) -> Read<Statement> {
        let first = self.values()?;
        let kind = if self.sees(":") {
            if !matches!(first.what, What::Name(_)) {
                return Err(Fault::new(place, "only a single name can have a type"));
            }
            self.at += 1;
            Some(self.kind()?)
        } else {
            None
        };
        if !self.take("=") {
            if let (Some(_), What::Name(name)) = (&kind, &first.what) {
                return Err(Fault::new(place, format!("{name} has a type, but no value")));
            }
            if let What::Name(_) | What::Call(..) | What::Text(_) = first.what {
                self.line()?;
                return match first.what {
                    What::Name(_) => Err(Fault::new(place, "this line does nothing")),
                    _ => Ok(Statement { place, does: Does::Say(first) }),
                };
            }
            self.line()?;
            return Err(Fault::new(place, "this line does nothing: give the value a name"));
        }
        let parts = match first.what {
            What::Tuple(parts) => parts,
            _ => vec![first],
        };
        let mut targets: Vec<(String, Place)> = vec![];
        for part in parts {
            let What::Name(name) = part.what else {
                return Err(Fault::new(part.place, "only a name can be given a value"));
            };
            if name != "_" && targets.iter().any(|(other, _)| *other == name) {
                return Err(Fault::new(part.place, format!("{name} is there twice")));
            }
            targets.push((name, part.place));
        }
        let value = self.values()?;
        if self.sees("=") {
            return Err(Fault::new(self.place(), "give one name a value per line"));
        }
        self.line()?;
        Ok(Statement { place, does: Does::Assign { targets, kind, value } })
    }

    /// A type: `float`, `Symbols[float]` or `tuple[Weights, float]`.
    fn kind(&mut self) -> Read<Expr> {
        let place = self.place();
        let word = match self.peek() {
            Token::Name(word) if word == "None" => {
                return Err(Fault::new(place, "a function gives a value"))
            }
            _ => self.name("a type")?.0,
        };
        let base = Expr { place, what: What::Name(word) };
        if !self.take("[") {
            return Ok(base);
        }
        self.deeper(|r| {
            let start = r.place();
            let mut parts = vec![r.kind()?];
            while r.take(",") {
                parts.push(r.kind()?);
            }
            r.need("]")?;
            let inner = match parts.len() {
                1 => parts.remove(0),
                _ => Expr { place: start, what: What::Tuple(parts) },
            };
            Ok(Expr { place, what: What::Index(Box::new(base), Box::new(inner)) })
        })
    }

    /// One value, or several with commas between them.
    fn values(&mut self) -> Read<Expr> {
        let place = self.place();
        let first = self.value()?;
        if !self.sees(",") {
            return Ok(first);
        }
        let mut parts = vec![first];
        while self.take(",") {
            if matches!(self.peek(), Token::Line | Token::Sign("=" | ")")) {
                break;
            }
            parts.push(self.value()?);
        }
        Ok(Expr { place, what: What::Tuple(parts) })
    }

    fn deeper<T>(&mut self, read: impl FnOnce(&mut Self) -> Read<T>) -> Read<T> {
        self.depth += 1;
        if self.depth > DEEPEST {
            return Err(Fault::new(self.place(), "this is nested too deeply: use more lines"));
        }
        let out = read(self);
        self.depth -= 1;
        out
    }

    fn value(&mut self) -> Read<Expr> {
        self.deeper(|r| {
            let yes = r.either()?;
            if !r.take_word("if") {
                return Ok(yes);
            }
            let condition = r.either()?;
            if !r.take_word("else") {
                return Err(r.surprise("else is missing before"));
            }
            let no = r.value()?;
            let (condition, yes, no) = (Box::new(condition), Box::new(yes), Box::new(no));
            Ok(Expr { place: yes.place, what: What::Choice { condition, yes, no } })
        })
    }

    fn longer(&self, length: usize) -> Read<usize> {
        match length {
            LONGEST => Err(Fault::new(self.place(), "this is too long: use more lines")),
            _ => Ok(length + 1),
        }
    }

    fn either(&mut self) -> Read<Expr> {
        self.words("or", |r| r.words("and", Self::negated))
    }

    fn words(&mut self, word: &'static str, next: fn(&mut Self) -> Read<Expr>) -> Read<Expr> {
        let mut left = next(self)?;
        let mut length = 0;
        while self.take_word(word) {
            length = self.longer(length)?;
            left = two(word, left, next(self)?);
        }
        Ok(left)
    }

    fn negated(&mut self) -> Read<Expr> {
        let place = self.place();
        if !self.take_word("not") {
            return self.compared();
        }
        let value = self.deeper(Self::negated)?;
        Ok(Expr { place, what: What::One("not", Box::new(value)) })
    }

    fn compared(&mut self) -> Read<Expr> {
        let first = self.sum()?;
        let mut rest = vec![];
        loop {
            let found = ["<=", ">=", "==", "!=", "<", ">"].into_iter().find(|s| self.take(s));
            match found {
                Some(sign) => rest.push((sign, self.sum()?)),
                None if rest.is_empty() => return Ok(first),
                None => break,
            }
        }
        Ok(Expr { place: first.place, what: What::Compare(Box::new(first), rest) })
    }

    fn chain(&mut self, signs: &[&'static str], next: fn(&mut Self) -> Read<Expr>) -> Read<Expr> {
        let mut left = next(self)?;
        let mut length = 0;
        while let Some(sign) = signs.iter().find(|s| self.take(s)) {
            length = self.longer(length)?;
            left = two(sign, left, next(self)?);
        }
        Ok(left)
    }

    fn sum(&mut self) -> Read<Expr> {
        self.chain(&["+", "-"], |r| r.chain(&["*", "/", "%"], Self::signed))
    }

    fn signed(&mut self) -> Read<Expr> {
        let place = self.place();
        let Some(sign) = ["-", "+"].into_iter().find(|s| self.take(s)) else {
            return self.power();
        };
        let value = self.deeper(Self::signed)?;
        Ok(Expr { place, what: What::One(sign, Box::new(value)) })
    }

    fn power(&mut self) -> Read<Expr> {
        let base = self.postfix()?;
        if !self.take("**") {
            return Ok(base);
        }
        let exponent = self.deeper(Self::signed)?;
        Ok(two("**", base, exponent))
    }

    fn postfix(&mut self) -> Read<Expr> {
        let mut value = self.single()?;
        let mut length = 0;
        loop {
            let place = value.place;
            length = self.longer(length)?;
            if self.take(".") {
                let name = self.name("a name")?.0;
                value = Expr { place, what: What::Field(Box::new(value), name) };
            } else if self.sees("(") {
                self.at += 1;
                let arguments = self.deeper(Self::arguments)?;
                value = Expr { place, what: What::Call(Box::new(value), arguments) };
            } else if self.sees("[") {
                let why = "values have no [...]: use lag(x, bars) for an earlier value, or \
                           among= to choose symbols";
                return Err(Fault::new(self.place(), why));
            } else {
                return Ok(value);
            }
        }
    }

    fn arguments(&mut self) -> Read<Vec<Argument>> {
        let mut found: Vec<Argument> = vec![];
        while !self.take(")") {
            let place = self.place();
            if self.sees("*") || self.sees("**") {
                return Err(Fault::new(place, "write the arguments out instead of using *"));
            }
            let named = matches!(self.peek(), Token::Name(_))
                && matches!(self.tokens[self.at + 1].0, Token::Sign("="));
            let name = if named {
                let name = self.name("a name")?.0;
                self.at += 1;
                Some(name)
            } else {
                None
            };
            if let Some(name) = &name {
                if found.iter().any(|a| a.name.as_ref() == Some(name)) {
                    return Err(Fault::new(place, format!("{name} is given twice")));
                }
            }
            if name.is_none() && found.last().is_some_and(|a| a.name.is_some()) {
                return Err(Fault::new(place, "values without a name go before those with one"));
            }
            found.push(Argument { place, name, value: self.value()? });
            if self.sees_word("for") {
                return Err(self.surprise(""));
            }
            if !self.take(",") {
                self.need(")")?;
                break;
            }
        }
        Ok(found)
    }

    fn single(&mut self) -> Read<Expr> {
        let place = self.place();
        let what = match self.peek().clone() {
            Token::Whole(n) => What::Whole(n),
            Token::Number(n) => What::Number(n),
            Token::Text(mut text) => {
                // Python joins texts that follow each other.
                while let Token::Text(more) = &self.tokens[self.at + 1].0 {
                    text.push_str(more);
                    self.at += 1;
                }
                What::Text(text)
            }
            Token::Name(word) => match word.as_str() {
                "True" => What::Truth(true),
                "False" => What::Truth(false),
                "None" => What::None,
                _ => What::Name(self.name("a value")?.0),
            },
            Token::Sign("(") => {
                self.at += 1;
                if self.sees(")") {
                    return Err(Fault::new(place, "there is nothing between the brackets"));
                }
                let inner = self.values()?;
                self.need(")")?;
                return Ok(Expr { place, ..inner });
            }
            Token::Sign("[") => {
                self.at += 1;
                let mut parts = vec![];
                while !self.sees("]") {
                    parts.push(self.value()?);
                    if self.sees_word("for") {
                        return Err(self.surprise(""));
                    }
                    if !self.take(",") {
                        break;
                    }
                }
                self.need("]")?;
                return Ok(Expr { place, what: What::List(parts) });
            }
            _ => return Err(self.surprise("a value is missing before")),
        };
        if !matches!(what, What::Name(_)) {
            self.at += 1;
        }
        Ok(Expr { place, what })
    }
}

fn two(sign: &'static str, left: Expr, right: Expr) -> Expr {
    Expr { place: left.place, what: What::Two(sign, Box::new(left), Box::new(right)) }
}

/// The tree in the form that tests compare with Python's own.
pub fn to_json(script: &[Statement]) -> Value {
    script.iter().map(statement).collect()
}

fn statement(statement: &Statement) -> Value {
    match &statement.does {
        Does::Import { module, names } => {
            let names: Vec<_> = names.iter().map(|n| json!([n.name, n.local])).collect();
            json!(["from", module, names])
        }
        Does::Assign { targets, kind, value } => {
            let targets: Vec<_> = targets.iter().map(|(name, _)| name).collect();
            json!(["=", targets, kind.as_ref().map(expr), expr(value)])
        }
        Does::Define(f) => {
            let takes: Vec<_> = f
                .takes
                .iter()
                .map(|p| json!([p.name, expr(&p.kind), p.default.as_ref().map(expr)]))
                .collect();
            json!(["def", f.name, takes, expr(&f.gives), to_json(&f.body), expr(&f.result)])
        }
        Does::Say(value) => json!(["say", expr(value)]),
    }
}

fn expr(value: &Expr) -> Value {
    let all = |parts: &[Expr]| parts.iter().map(expr).collect::<Vec<_>>();
    match &value.what {
        What::Name(name) => json!(["name", name]),
        What::Whole(n) => json!(["int", n]),
        What::Number(n) => json!(["float", n]),
        What::Text(text) => json!(["text", text]),
        What::Truth(yes) => json!(yes),
        What::None => Value::Null,
        What::List(parts) => json!(["list", all(parts)]),
        What::Tuple(parts) => json!(["tuple", all(parts)]),
        What::Field(of, name) => json!([".", expr(of), name]),
        What::Index(of, index) => json!(["[]", expr(of), expr(index)]),
        What::Call(of, arguments) => {
            let arguments: Vec<_> =
                arguments.iter().map(|a| json!([a.name, expr(&a.value)])).collect();
            json!(["call", expr(of), arguments])
        }
        What::One(sign, of) => json!([sign, expr(of)]),
        What::Two(sign, a, b) => json!([sign, expr(a), expr(b)]),
        What::Compare(first, rest) => {
            let rest: Vec<_> = rest.iter().map(|(sign, v)| json!([sign, expr(v)])).collect();
            json!(["compare", expr(first), rest])
        }
        What::Choice { condition, yes, no } => {
            json!(["if", expr(condition), expr(yes), expr(no)])
        }
    }
}
