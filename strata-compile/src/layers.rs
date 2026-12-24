//! The layer types. Each is defined once, here, for the compiler and the runner alike.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::recipe::Layer;

#[derive(Debug, PartialEq)]
pub struct Kind {
    pub name: &'static str,
    pub about: &'static str,
    pub takes: Takes,
    pub settings: &'static [Setting],
    pub gives: Gives,
    pub blanks: Blanks,
    /// Compares symbols with each other, so it needs one value per symbol.
    pub across_symbols: bool,
    /// Works out its newest value only, so nothing can look back over it.
    pub newest_only: bool,
    /// Needs `data` of its own kind: something that was trained.
    pub trained: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Takes {
    One,
    Two,
    Any,
    /// A pipe's field, not another layer: it reads whole sessions.
    Field,
    /// A whole pipe with these fields.
    Pipe(&'static [&'static str]),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Gives {
    /// One value per symbol if any input has that, else one for the market.
    Values,
    Market,
    Weights,
}

/// What happens to missing values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Blanks {
    Pass,
    Absorb,
    Refuse,
}

#[derive(Debug, PartialEq)]
pub struct Setting {
    pub key: &'static str,
    pub allows: Allows,
    pub required: bool,
}

#[derive(Debug, PartialEq)]
pub enum Allows {
    /// A whole number, at least this.
    Whole(u64),
    /// Above 0, up to a half.
    Share,
    /// This word.
    Word(&'static str),
    /// Any number.
    Number,
}

/// A layer's settings, checked.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings(BTreeMap<&'static str, f64>);

const MOST: u64 = 100_000;

const BARS: Setting = Setting { key: "bars", allows: Allows::Whole(1), required: true };
const WINDOW: Setting = Setting { key: "window", allows: Allows::Whole(2), required: true };
const MIN_BARS: Setting = Setting { key: "min_bars", allows: Allows::Whole(1), required: false };
const WITHIN: Setting = Setting { key: "within", allows: Allows::Word("session"), required: false };
const SESSIONS: Setting = Setting { key: "sessions", allows: Allows::Whole(1), required: true };
const HISTORY: Setting = Setting { key: "history", allows: Allows::Whole(1), required: false };
const SYMBOLS: Setting =
    Setting { key: "symbols", allows: Allows::Word("together"), required: false };
const VALUE_TO_USE: Setting = Setting { key: "value", allows: Allows::Number, required: true };
const FRACTION: Setting = Setting { key: "fraction", allows: Allows::Share, required: true };
const MIN_SYMBOLS: Setting =
    Setting { key: "min_symbols", allows: Allows::Whole(2), required: false };

const VALUE: Kind = Kind {
    name: "",
    about: "",
    takes: Takes::One,
    settings: &[],
    gives: Gives::Values,
    blanks: Blanks::Pass,
    across_symbols: false,
    newest_only: false,
    trained: false,
};

const ROLLING: Kind = Kind { settings: &[WINDOW, MIN_BARS, WITHIN], ..VALUE };
const SESSION: Kind = Kind { takes: Takes::Field, newest_only: true, ..VALUE };
const ACROSS: Kind = Kind { across_symbols: true, newest_only: true, ..VALUE };

pub const KINDS: &[Kind] = &[
    Kind {
        name: "return",
        about: "change over `bars` bars, as a fraction",
        settings: &[BARS, WITHIN],
        ..VALUE
    },
    Kind { name: "log", about: "natural logarithm", ..VALUE },
    Kind { name: "log1p", about: "natural logarithm of 1 + the value", ..VALUE },
    Kind { name: "ratio", about: "the first divided by the second", takes: Takes::Two, ..VALUE },
    Kind { name: "difference", about: "the first minus the second", takes: Takes::Two, ..VALUE },
    Kind {
        name: "fill",
        about: "the same, with `value` where a value is missing",
        settings: &[VALUE_TO_USE],
        blanks: Blanks::Absorb,
        ..VALUE
    },
    Kind {
        name: "spread_bps",
        about: "ask minus bid, in hundredths of a percent of their middle",
        takes: Takes::Pipe(&["bid", "ask"]),
        ..VALUE
    },
    Kind { name: "rolling_sum", about: "sum of the last `window` bars", ..ROLLING },
    Kind { name: "rolling_mean", about: "mean of the last `window` bars", ..ROLLING },
    Kind {
        name: "rolling_std",
        about: "sample standard deviation of the last `window` bars",
        ..ROLLING
    },
    Kind { name: "session_sum", about: "sum since the session opened", ..SESSION },
    Kind {
        name: "session_bar",
        about: "how many bars of the session came before this one",
        ..SESSION
    },
    Kind {
        name: "past_sessions_mean",
        about: "mean of the last `sessions` finished sessions' own means",
        settings: &[SESSIONS],
        ..SESSION
    },
    Kind { name: "rank", about: "place among the symbols, from -1 (lowest) to 1", ..ACROSS },
    Kind {
        name: "market_mean",
        about: "mean over the symbols",
        gives: Gives::Market,
        blanks: Blanks::Absorb,
        ..ACROSS
    },
    Kind {
        name: "trees",
        about: "prediction of trained trees, averaged if there are several models",
        takes: Takes::Any,
        blanks: Blanks::Absorb,
        newest_only: true,
        trained: true,
        ..VALUE
    },
    Kind {
        name: "linear",
        about: "weighted sum of trained weights, averaged if there are several models",
        takes: Takes::Any,
        trained: true,
        ..VALUE
    },
    Kind {
        name: "network",
        about: "output of a trained neural network, averaged if there are several",
        takes: Takes::Any,
        settings: &[HISTORY, SYMBOLS],
        newest_only: true,
        trained: true,
        ..VALUE
    },
    Kind {
        name: "long_short",
        about: "equal weights: long the top `fraction` of symbols, short the bottom",
        settings: &[FRACTION, MIN_SYMBOLS],
        gives: Gives::Weights,
        blanks: Blanks::Refuse,
        ..ACROSS
    },
];

impl Kind {
    pub fn find(name: &str) -> Result<&'static Kind, String> {
        KINDS.iter().find(|k| k.name == name).ok_or_else(|| {
            let known: Vec<_> = KINDS.iter().map(|k| k.name).collect();
            format!("there is no layer type {name:?}; there are {}", known.join(", "))
        })
    }

    pub fn read(&self, layer: &Layer) -> Result<Settings, String> {
        let known: Vec<_> = self.settings.iter().map(|s| s.key).collect();
        if let Some(extra) = layer.settings.keys().find(|k| !known.contains(&k.as_str())) {
            let has = if known.is_empty() {
                String::new()
            } else {
                format!("; it has {}", known.join(", "))
            };
            return Err(format!("{} has no setting {extra:?}{has}", self.name));
        }
        let mut read = BTreeMap::new();
        for setting in self.settings {
            match layer.settings.get(setting.key) {
                Some(value) => drop(read.insert(setting.key, setting.read(value)?)),
                None if setting.required => {
                    return Err(format!("{} needs {:?}", self.name, setting.key))
                }
                None => {}
            }
        }
        if read.get("min_bars") > read.get("window") {
            return Err("min_bars is more than window".into());
        }
        Ok(Settings(read))
    }
}

impl Setting {
    fn read(&self, value: &Value) -> Result<f64, String> {
        let wanted = match self.allows {
            Allows::Whole(least) => match value.as_u64() {
                Some(n) if (least..=MOST).contains(&n) => return Ok(n as f64),
                _ => format!("a whole number from {least} to {MOST}"),
            },
            Allows::Share => match value.as_f64() {
                Some(f) if f > 0.0 && f <= 0.5 => return Ok(f),
                _ => "a number above 0, up to 0.5".into(),
            },
            Allows::Word(word) if value == word => return Ok(1.0),
            Allows::Word(word) => format!("\"{word}\", or leave it out"),
            Allows::Number => match value.as_f64() {
                Some(f) if f.is_finite() => return Ok(f),
                _ => "a number".into(),
            },
        };
        Err(format!("{} = {value}: use {wanted}", self.key))
    }
}

impl Settings {
    pub fn share(&self) -> f64 {
        self.0["fraction"]
    }

    pub fn whole(&self, key: &str) -> Option<usize> {
        self.0.get(key).map(|n| *n as usize)
    }

    pub fn number(&self, key: &str) -> f64 {
        self.0[key]
    }

    pub fn together(&self) -> bool {
        self.0.contains_key("symbols")
    }

    pub fn within_session(&self) -> bool {
        self.0.contains_key("within")
    }

    /// How many bars before a value's own bar go into it.
    pub fn lookback(&self) -> usize {
        let with_own = self.whole("window").or(self.whole("history"));
        self.whole("bars").or(with_own.map(|n| n - 1)).unwrap_or(0)
    }
}
