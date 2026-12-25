//! Arithmetic on a layer's inputs, such as `if(volume > 0, log(high / low), nan)`.
//!
//! A formula works on one symbol and one bar at a time. It is data, not a program: it has no loops
//! and no names but those of its layer's inputs, so running one always ends.

/// Longest formula, and deepest nesting, so that a hostile file cannot exhaust the stack.
const MOST_TEXT: usize = 4000;
const DEEPEST: usize = 60;

#[derive(Debug, Clone, PartialEq)]
pub enum Formula {
    Number(f64),
    Input(usize),
    Call(Op, Vec<Formula>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Op {
    Add,
    Subtract,
    Multiply,
    Divide,
    Remainder,
    Power,
    Negate,
    Less,
    LessOrEqual,
    More,
    MoreOrEqual,
    Equal,
    Unequal,
    And,
    Or,
    Not,
    Abs,
    Exp,
    Log,
    Log1p,
    Sqrt,
    Floor,
    Min,
    Max,
    Missing,
    If,
    First,
}

/// Any number of inputs.
const ANY: usize = usize::MAX;

/// Name, number of inputs.
const FUNCTIONS: &[(&str, usize, Op)] = &[
    ("abs", 1, Op::Abs),
    ("exp", 1, Op::Exp),
    ("log", 1, Op::Log),
    ("log1p", 1, Op::Log1p),
    ("sqrt", 1, Op::Sqrt),
    ("floor", 1, Op::Floor),
    ("min", 2, Op::Min),
    ("max", 2, Op::Max),
    ("missing", 1, Op::Missing),
    ("if", 3, Op::If),
    ("first", ANY, Op::First),
];

impl Formula {
    /// `inputs` are the names a formula may use. It has to use each of them.
    pub fn read(text: &str, inputs: &[String]) -> Result<Formula, String> {
        let wrong = |why: String| format!("value = {text:?}: {why}");
        if text.len() > MOST_TEXT {
            return Err(format!("value is longer than {MOST_TEXT} characters"));
        }
        let mut reader = Reader { tokens: split(text).map_err(wrong)?, at: 0, depth: 0, inputs };
        let formula = reader.either().map_err(wrong)?;
        if let Some(token) = reader.tokens.get(reader.at) {
            return Err(wrong(format!("{token:?} is not expected there")));
        }
        match inputs.iter().enumerate().find(|(i, _)| !formula.uses(*i)) {
            Some((_, name)) => Err(wrong(format!("it does not use {name:?}"))),
            None => Ok(formula),
        }
    }

    fn uses(&self, input: usize) -> bool {
        match self {
            Formula::Number(_) => false,
            Formula::Input(i) => *i == input,
            Formula::Call(_, parts) => parts.iter().any(|p| p.uses(input)),
        }
    }

    /// Missing values stay missing, except that comparing with one is false.
    pub fn at(&self, inputs: &dyn Fn(usize) -> f64) -> f64 {
        let (op, parts) = match self {
            Formula::Number(n) => return *n,
            Formula::Input(i) => return inputs(*i),
            Formula::Call(op, parts) => (op, parts),
        };
        if *op == Op::First {
            return parts.iter().map(|p| p.at(inputs)).find(|v| !v.is_nan()).unwrap_or(f64::NAN);
        }
        let a = parts[0].at(inputs);
        if *op == Op::If {
            return match a {
                a if a.is_nan() => f64::NAN,
                0.0 => parts[2].at(inputs),
                _ => parts[1].at(inputs),
            };
        }
        let b = parts.get(1).map_or(0.0, |p| p.at(inputs));
        let truth = |yes: bool| f64::from(u8::from(yes));
        match op {
            Op::Add => a + b,
            Op::Subtract => a - b,
            Op::Multiply => a * b,
            Op::Divide => a / b,
            Op::Remainder => a.rem_euclid(b),
            Op::Power => a.powf(b),
            Op::Negate => -a,
            Op::Less => truth(a < b),
            Op::LessOrEqual => truth(a <= b),
            Op::More => truth(a > b),
            Op::MoreOrEqual => truth(a >= b),
            Op::Equal => truth(a == b),
            Op::Unequal => truth(a != b && !a.is_nan() && !b.is_nan()),
            Op::Min | Op::Max if a.is_nan() || b.is_nan() => f64::NAN,
            Op::Min => a.min(b),
            Op::Max => a.max(b),
            Op::And | Op::Or | Op::Not if a.is_nan() || b.is_nan() => f64::NAN,
            Op::And => truth(a != 0.0 && b != 0.0),
            Op::Or => truth(a != 0.0 || b != 0.0),
            Op::Not => truth(a == 0.0),
            Op::Abs => a.abs(),
            Op::Exp => a.exp(),
            Op::Log => a.ln(),
            Op::Log1p => a.ln_1p(),
            Op::Sqrt => a.sqrt(),
            Op::Floor => a.floor(),
            Op::Missing => truth(a.is_nan()),
            Op::If | Op::First => unreachable!("handled above"),
        }
    }
}

fn split(text: &str) -> Result<Vec<String>, String> {
    let bytes = text.as_bytes();
    if !text.is_ascii() {
        return Err("use plain characters only".into());
    }
    let mut tokens = vec![];
    let mut at = 0;
    while at < bytes.len() {
        let start = at;
        match bytes[at] {
            b if b.is_ascii_whitespace() => {
                at += 1;
                continue;
            }
            b if b.is_ascii_digit() => {
                while at < bytes.len() {
                    let exponent = matches!(bytes[at], b'+' | b'-')
                        && matches!(bytes[at - 1], b'e' | b'E')
                        && at > start;
                    if !(bytes[at].is_ascii_alphanumeric() || bytes[at] == b'.' || exponent) {
                        break;
                    }
                    at += 1;
                }
            }
            b if b.is_ascii_alphabetic() || b == b'_' => {
                while at < bytes.len()
                    && (bytes[at].is_ascii_alphanumeric() || matches!(bytes[at], b'_' | b'.'))
                {
                    at += 1;
                }
            }
            _ => {
                let two = text.get(at..at + 2);
                at += if matches!(two, Some("<=" | ">=" | "==" | "!=")) { 2 } else { 1 };
                const SIGNS: &[&str] = &[
                    "+", "-", "*", "/", "%", "^", "(", ")", ",", "<", ">", "<=", ">=", "==", "!=",
                ];
                if !SIGNS.contains(&&text[start..at]) {
                    return Err(format!("{:?} is not expected there", &text[start..at]));
                }
            }
        }
        tokens.push(text[start..at].to_string());
    }
    Ok(tokens)
}

struct Reader<'a> {
    tokens: Vec<String>,
    at: usize,
    depth: usize,
    inputs: &'a [String],
}

type Read = Result<Formula, String>;

impl Reader<'_> {
    fn take(&mut self, wanted: &str) -> bool {
        let there = self.tokens.get(self.at).is_some_and(|t| t == wanted);
        self.at += usize::from(there);
        there
    }

    fn need(&mut self, wanted: &str) -> Result<(), String> {
        match self.take(wanted) {
            true => Ok(()),
            false => Err(format!("a {wanted:?} is missing")),
        }
    }

    /// Operators of one strength, from left to right.
    fn chain(&mut self, operators: &[(&str, Op)], next: fn(&mut Self) -> Read) -> Read {
        let mut left = next(self)?;
        let mut length = 0;
        while let Some((_, op)) = operators.iter().find(|(word, _)| self.take(word)) {
            length += 1;
            if length > DEEPEST {
                return Err("it is too long; split it into several layers".into());
            }
            left = Formula::Call(*op, vec![left, next(self)?]);
        }
        Ok(left)
    }

    fn either(&mut self) -> Read {
        self.depth += 1;
        if self.depth > DEEPEST {
            return Err("it is nested too deeply".into());
        }
        let out = self.chain(&[("or", Op::Or)], |r| r.chain(&[("and", Op::And)], Self::negated));
        self.depth -= 1;
        out
    }

    fn negated(&mut self) -> Read {
        if self.take("not") {
            return Ok(Formula::Call(Op::Not, vec![self.compared()?]));
        }
        self.compared()
    }

    fn compared(&mut self) -> Read {
        let left = self.sum()?;
        let operators = [
            ("<", Op::Less),
            ("<=", Op::LessOrEqual),
            (">", Op::More),
            (">=", Op::MoreOrEqual),
            ("==", Op::Equal),
            ("!=", Op::Unequal),
        ];
        match operators.iter().find(|(word, _)| self.take(word)) {
            Some((_, op)) => Ok(Formula::Call(*op, vec![left, self.sum()?])),
            None => Ok(left),
        }
    }

    fn sum(&mut self) -> Read {
        self.chain(&[("+", Op::Add), ("-", Op::Subtract)], Self::product)
    }

    fn product(&mut self) -> Read {
        self.chain(&[("*", Op::Multiply), ("/", Op::Divide), ("%", Op::Remainder)], Self::signed)
    }

    fn signed(&mut self) -> Read {
        if self.take("-") {
            return Ok(Formula::Call(Op::Negate, vec![self.power()?]));
        }
        self.power()
    }

    fn power(&mut self) -> Read {
        let base = self.single()?;
        if !self.take("^") {
            return Ok(base);
        }
        let minus = self.take("-");
        let mut exponent = self.single()?;
        if minus {
            exponent = Formula::Call(Op::Negate, vec![exponent]);
        }
        Ok(Formula::Call(Op::Power, vec![base, exponent]))
    }

    fn single(&mut self) -> Read {
        let token = self.tokens.get(self.at).cloned().ok_or("it ends too early")?;
        self.at += 1;
        if token == "(" {
            let inner = self.either()?;
            self.need(")")?;
            return Ok(inner);
        }
        if token.as_bytes()[0].is_ascii_digit() {
            return match token.parse::<f64>() {
                Ok(n) if n.is_finite() => Ok(Formula::Number(n)),
                _ => Err(format!("{token:?} is not a number")),
            };
        }
        if let Some(i) = self.inputs.iter().position(|name| *name == token) {
            return Ok(Formula::Input(i));
        }
        if token == "nan" {
            return Ok(Formula::Number(f64::NAN));
        }
        let Some((name, count, op)) = FUNCTIONS.iter().find(|(name, ..)| *name == token) else {
            let functions: Vec<_> = FUNCTIONS.iter().map(|(name, ..)| *name).collect();
            return Err(format!(
                "{token:?} is neither in `of` nor one of {}",
                functions.join(", ")
            ));
        };
        self.need("(")?;
        let mut parts = vec![self.either()?];
        while self.take(",") {
            parts.push(self.either()?);
        }
        self.need(")")?;
        if *count != ANY && parts.len() != *count {
            return Err(format!("{name} takes {count} values, not {}", parts.len()));
        }
        Ok(Formula::Call(*op, parts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(text: &str) -> f64 {
        let names = ["a".to_string(), "p.x".to_string()];
        let used = format!("({text}) + 0 * (a + p.x)");
        Formula::read(&used, &names).unwrap().at(&|i| [3.0, 4.0][i])
    }

    #[test]
    fn arithmetic() {
        for (text, wanted) in [
            ("1 + 2 * a", 7.0),
            ("10 - a - 2", 5.0),
            ("-a ^ 2", -9.0),
            ("2 ^ -1", 0.5),
            ("(a + p.x) / 7", 1.0),
            ("sqrt(a ^ 2 + p.x ^ 2)", 5.0),
            ("if(a < p.x and not a == 4, 1e-3, 2)", 0.001),
            ("a >= 3 or 1 / 0 > 1", 1.0),
            ("max(a, p.x) - min(a, p.x)", 1.0),
            ("missing(nan)", 1.0),
            ("nan > 1", 0.0),
            ("nan != 1", 0.0),
            ("17 % 5 + -1 % 5", 6.0),
            ("first(nan, a, p.x)", 3.0),
        ] {
            assert_eq!(value(text), wanted, "{text}");
        }
        assert!(value("if(nan, 1, 2)").is_nan());
        assert!(value("max(nan, 1)").is_nan());
    }

    #[test]
    fn mistakes_are_explained() {
        let names = ["a".to_string()];
        let deep = format!("{}a{}", "(".repeat(100), ")".repeat(100));
        let long = format!("a{}", " + 1".repeat(500));
        for (text, why) in [
            ("", "ends too early"),
            ("a +", "ends too early"),
            ("a b", "\"b\" is not expected"),
            ("a = 1", "\"=\" is not expected"),
            ("a + b", "neither in `of`"),
            ("log(a, 2)", "log takes 1 values"),
            ("(a", "\")\" is missing"),
            ("1", "does not use \"a\""),
            ("1.2.3 * a", "not a number"),
            ("a; 1", "\";\" is not expected"),
            ("é", "plain characters"),
            (&deep, "nested too deeply"),
            (&long, "too long"),
        ] {
            let found = Formula::read(text, &names).unwrap_err();
            assert!(found.contains(why), "{text}: {found}");
        }
    }
}
