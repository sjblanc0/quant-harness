//! The layer types. Each is defined once, here, for the compiler and the runner alike.

use serde_json::Value;

use crate::recipe::Layer;

pub struct Kind {
    pub name: &'static str,
    pub about: &'static str,
    pub takes: Takes,
    pub setting: Option<Setting>,
    pub gives: Gives,
    pub blanks: Blanks,
    /// Compares symbols with each other, so it needs one value per symbol.
    pub across_symbols: bool,
    /// Needs `data`: something that was trained.
    pub trained: bool,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Takes {
    One,
    Two,
    Any,
    /// A whole pipe with these fields.
    Pipe(&'static [&'static str]),
}

#[derive(Clone, Copy, PartialEq)]
pub enum Setting {
    /// Looks this many bars back.
    Bars,
    /// Uses this many bars, the newest included.
    Window,
    /// A share of the symbols, up to a half.
    Fraction,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Gives {
    /// One value per symbol if any input has that, else one for the market.
    Values,
    Market,
    Weights,
}

/// What happens to missing values.
#[derive(Clone, Copy, PartialEq)]
pub enum Blanks {
    Pass,
    Absorb,
    Refuse,
}

const VALUE: Kind = Kind {
    name: "",
    about: "",
    takes: Takes::One,
    setting: None,
    gives: Gives::Values,
    blanks: Blanks::Pass,
    across_symbols: false,
    trained: false,
};

pub const KINDS: &[Kind] = &[
    Kind {
        name: "return",
        about: "change over `bars` bars, as a fraction",
        setting: Some(Setting::Bars),
        ..VALUE
    },
    Kind { name: "log", about: "natural logarithm", ..VALUE },
    Kind { name: "log1p", about: "natural logarithm of 1 + the value", ..VALUE },
    Kind { name: "ratio", about: "the first divided by the second", takes: Takes::Two, ..VALUE },
    Kind {
        name: "spread_bps",
        about: "ask minus bid, in hundredths of a percent of their middle",
        takes: Takes::Pipe(&["bid", "ask"]),
        ..VALUE
    },
    Kind {
        name: "rolling_mean",
        about: "mean of the last `window` bars",
        setting: Some(Setting::Window),
        ..VALUE
    },
    Kind {
        name: "rolling_std",
        about: "standard deviation of the last `window` bars",
        setting: Some(Setting::Window),
        ..VALUE
    },
    Kind {
        name: "rank",
        about: "place among the symbols, from -1 (lowest) to 1",
        across_symbols: true,
        ..VALUE
    },
    Kind {
        name: "market_mean",
        about: "mean over the symbols",
        gives: Gives::Market,
        blanks: Blanks::Absorb,
        across_symbols: true,
        ..VALUE
    },
    Kind {
        name: "trees",
        about: "prediction of trained trees, averaged if there are several models",
        takes: Takes::Any,
        blanks: Blanks::Absorb,
        trained: true,
        ..VALUE
    },
    Kind {
        name: "long_short",
        about: "equal weights: long the top `fraction` of symbols, short the bottom",
        setting: Some(Setting::Fraction),
        gives: Gives::Weights,
        blanks: Blanks::Refuse,
        across_symbols: true,
        ..VALUE
    },
];

impl Kind {
    pub fn find(name: &str) -> Result<&'static Kind, String> {
        KINDS.iter().find(|k| k.name == name).ok_or_else(|| {
            let known: Vec<_> = KINDS.iter().map(|k| k.name).collect();
            format!("there is no layer type {name:?}; there are {}", known.join(", "))
        })
    }

    /// Check a layer's settings. Returns how many earlier bars of its input it needs.
    pub fn lookback(&self, layer: &Layer) -> Result<u64, String> {
        let wanted = self.setting.map(Setting::key);
        if let Some(extra) = layer.settings.keys().find(|k| Some(k.as_str()) != wanted) {
            return Err(match wanted {
                Some(key) => format!("{} has no setting {extra:?}, only {key:?}", self.name),
                None => format!("{} has no setting {extra:?}", self.name),
            });
        }
        let Some(setting) = self.setting else { return Ok(0) };
        let key = setting.key();
        let value = layer.settings.get(key).ok_or(format!("{} needs {key:?}", self.name))?;
        let whole = |least: u64| {
            value
                .as_u64()
                .filter(|n| (least..=100_000).contains(n))
                .ok_or(format!("{key} = {value}: use a whole number from {least} to 100000"))
        };
        match setting {
            Setting::Bars => whole(1),
            Setting::Window => whole(2).map(|n| n - 1),
            Setting::Fraction => match Value::as_f64(value) {
                Some(f) if f > 0.0 && f <= 0.5 => Ok(0),
                _ => Err(format!("{key} = {value}: use a number above 0, up to 0.5")),
            },
        }
    }
}

impl Setting {
    fn key(self) -> &'static str {
        match self {
            Setting::Bars => "bars",
            Setting::Window => "window",
            Setting::Fraction => "fraction",
        }
    }
}
