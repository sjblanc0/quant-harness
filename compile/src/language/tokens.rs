//! The words of a script, with Python's rules for lines, indentation and text.

use super::{Fault, Place};

#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    Name(String),
    Whole(i64),
    Number(f64),
    Text(String),
    /// An operator, a bracket or another sign.
    Sign(&'static str),
    /// The end of a line that is not inside brackets.
    Line,
    Indent,
    Dedent,
    End,
}

/// Longer ones first, so that `**` is not read as two `*`.
const SIGNS: &[&str] = &[
    "**=", "//=", ">>=", "<<=", "...", "**", "//", "<=", ">=", "==", "!=", "->", ":=", "+=", "-=",
    "*=", "/=", "%=", "@=", "&=", "|=", "^=", "<<", ">>", "+", "-", "*", "/", "%", "(", ")", "[",
    "]", "{", "}", ",", ":", ".", "=", "<", ">", "@", "&", "|", "^", "~", ";",
];

pub fn split(text: &str) -> Result<Vec<(Token, Place)>, Fault> {
    let mut reader =
        Reader { text: text.strip_prefix('\u{feff}').unwrap_or(text), at: 0, line: 1, start: 0 };
    let mut tokens: Vec<(Token, Place)> = vec![];
    let mut indents = vec![0];
    let mut open: Vec<(&'static str, Place)> = vec![];
    let mut fresh = true; // at the start of a line that can hold a statement
    loop {
        if fresh {
            let depth = reader.indentation()?;
            if reader.blank() {
                if !reader.skip_line() {
                    break;
                }
                continue;
            }
            let place = reader.place();
            if depth > *indents.last().expect("never empty") {
                indents.push(depth);
                tokens.push((Token::Indent, place));
            }
            while depth < *indents.last().expect("never empty") {
                indents.pop();
                tokens.push((Token::Dedent, place));
            }
            if depth != *indents.last().expect("never empty") {
                return Err(Fault::new(
                    place,
                    "this line is indented differently from those above",
                ));
            }
            fresh = false;
        }
        let place = reader.place();
        let Some(next) = reader.peek() else {
            break;
        };
        match next {
            ' ' | '\t' | '\r' | '\u{c}' => reader.step(),
            '#' => reader.comment(),
            '\n' => {
                reader.step();
                if open.is_empty() {
                    tokens.push((Token::Line, place));
                    fresh = true;
                }
            }
            '\\' => {
                reader.step();
                if reader.peek() == Some('\r') {
                    reader.step();
                }
                if reader.peek() != Some('\n') {
                    return Err(Fault::new(place, "nothing can follow a \\ that continues a line"));
                }
                reader.step();
            }
            '"' | '\'' => {
                let text = reader.text()?;
                tokens.push((Token::Text(text), place));
            }
            c if c.is_ascii_digit() || (c == '.' && reader.digit_follows()) => {
                let number = reader.number()?;
                tokens.push((number, place));
            }
            c if c.is_alphabetic() || c == '_' => {
                let name = reader.name();
                if matches!(reader.peek(), Some('"' | '\'')) {
                    return Err(Fault::new(
                        place,
                        format!("text cannot have the prefix {name}: write it in plain quotes"),
                    ));
                }
                if !name.is_ascii() {
                    return Err(Fault::new(
                        place,
                        "names can only have letters from a to z, digits and _",
                    ));
                }
                tokens.push((Token::Name(name), place));
            }
            _ => {
                let rest = &reader.text[reader.at..];
                let Some(sign) = SIGNS.iter().find(|s| rest.starts_with(**s)) else {
                    return Err(Fault::new(place, format!("{next:?} is not expected here")));
                };
                match *sign {
                    "(" | "[" | "{" => open.push((sign, place)),
                    ")" | "]" | "}" => {
                        let pair = match *sign {
                            ")" => "(",
                            "]" => "[",
                            _ => "{",
                        };
                        match open.pop() {
                            Some((opened, _)) if opened == pair => {}
                            _ => {
                                let why = format!("this {sign} does not close anything");
                                return Err(Fault::new(place, why));
                            }
                        }
                    }
                    _ => {}
                }
                (0..sign.len()).for_each(|_| reader.step());
                tokens.push((Token::Sign(sign), place));
            }
        }
    }
    if let Some((sign, place)) = open.pop() {
        return Err(Fault::new(place, format!("this {sign} is never closed")));
    }
    let place = reader.place();
    if !fresh {
        tokens.push((Token::Line, place));
    }
    tokens.extend(indents[1..].iter().map(|_| (Token::Dedent, place)));
    tokens.push((Token::End, place));
    Ok(tokens)
}

struct Reader<'a> {
    text: &'a str,
    at: usize,
    line: usize,
    /// Where the current line starts.
    start: usize,
}

impl Reader<'_> {
    fn peek(&self) -> Option<char> {
        self.text[self.at..].chars().next()
    }

    fn step(&mut self) {
        let Some(c) = self.peek() else { return };
        self.at += c.len_utf8();
        if c == '\n' {
            self.line += 1;
            self.start = self.at;
        }
    }

    fn place(&self) -> Place {
        Place { line: self.line, column: self.text[self.start..self.at].chars().count() + 1 }
    }

    fn indentation(&mut self) -> Result<usize, Fault> {
        let mut depth = 0;
        while let Some(c @ (' ' | '\t' | '\u{c}')) = self.peek() {
            if c == '\t'
                && !self.text[self.at..]
                    .trim_start_matches(['\t', ' '])
                    .starts_with(['\n', '\r', '#'])
            {
                return Err(Fault::new(self.place(), "indent with spaces, not tabs"));
            }
            depth += 1;
            self.step();
        }
        Ok(depth)
    }

    /// Whether nothing but a comment is left on the line.
    fn blank(&self) -> bool {
        matches!(self.peek(), None | Some('\n' | '\r' | '#'))
    }

    /// Goes to the next line. False if there is none.
    fn skip_line(&mut self) -> bool {
        while !matches!(self.peek(), None | Some('\n')) {
            self.step();
        }
        let more = self.peek().is_some();
        self.step();
        more
    }

    fn comment(&mut self) {
        while !matches!(self.peek(), None | Some('\n')) {
            self.step();
        }
    }

    fn digit_follows(&self) -> bool {
        self.text[self.at + 1..].starts_with(|c: char| c.is_ascii_digit())
    }

    fn name(&mut self) -> String {
        let from = self.at;
        while self.peek().is_some_and(|c| c.is_alphanumeric() || c == '_') {
            self.step();
        }
        self.text[from..self.at].to_string()
    }

    fn number(&mut self) -> Result<Token, Fault> {
        let (place, from) = (self.place(), self.at);
        while let Some(c) = self.peek() {
            let before = self.text[from..self.at].chars().next_back();
            let exponent = matches!(c, '+' | '-') && matches!(before, Some('e' | 'E'));
            if !(c.is_alphanumeric() || matches!(c, '.' | '_') || exponent) {
                break;
            }
            self.step();
        }
        let text = &self.text[from..self.at];
        let wrong = || Fault::new(place, format!("{text} is not a number"));
        // Python takes an underscore between two digits only.
        let bytes = text.as_bytes();
        let digit = |i: Option<usize>| i.and_then(|i| bytes.get(i)).is_some_and(u8::is_ascii_digit);
        let lone = |i: usize| !(digit(i.checked_sub(1)) && digit(Some(i + 1)));
        if (0..bytes.len()).any(|i| bytes[i] == b'_' && lone(i)) {
            return Err(wrong());
        }
        let plain = text.replace('_', "");
        if plain.bytes().all(|b| b.is_ascii_digit()) {
            if plain.len() > 1 && plain.starts_with('0') && plain.bytes().any(|b| b != b'0') {
                return Err(wrong());
            }
            return plain.parse().map(Token::Whole).map_err(|_| wrong());
        }
        if !plain
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-'))
        {
            return Err(wrong());
        }
        match plain.parse::<f64>() {
            Ok(number) if number.is_finite() => Ok(Token::Number(number)),
            _ => Err(wrong()),
        }
    }

    fn text(&mut self) -> Result<String, Fault> {
        let place = self.place();
        let quote = self.peek().expect("a quote is there");
        let triple = [quote; 3].iter().collect::<String>();
        let long = self.text[self.at..].starts_with(&triple);
        let marks = if long { 3 } else { 1 };
        (0..marks).for_each(|_| self.step());
        let mut out = String::new();
        loop {
            let Some(c) = self.peek() else {
                return Err(Fault::new(place, "this text is never closed"));
            };
            if c == '\n' && !long {
                return Err(Fault::new(place, "this text is not closed on its line"));
            }
            if c == quote && (!long || self.text[self.at..].starts_with(&triple)) {
                (0..marks).for_each(|_| self.step());
                return Ok(out);
            }
            if c != '\\' {
                if c != '\r' {
                    out.push(c);
                }
                self.step();
                continue;
            }
            let here = self.place();
            self.step();
            match self.peek() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(c @ ('\\' | '"' | '\'')) => out.push(c),
                Some('\n') => {}
                _ => return Err(Fault::new(here, "use \\\\ for a backslash in text")),
            }
            self.step();
        }
    }
}
