//! The layer types. Each is defined once, here, for the compiler and the runner alike.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::formula::Formula;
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
    /// Like `newest_only`, unless every symbol has the same bars.
    pub needs_same_bars: bool,
    /// Can work on weights as on any other value.
    pub takes_weights: bool,
    /// Needs `data` of its own kind: something that was trained.
    pub trained: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Takes {
    One,
    Two,
    TwoOrThree,
    Four,
    OneOrTwo,
    Any,
    /// A pipe's field, not another layer: it reads whole sessions.
    Field,
    /// A whole pipe with these fields.
    Pipe(&'static [&'static str]),
    /// Inputs that go by name.
    Named(&'static [Slot]),
}

#[derive(Debug, PartialEq)]
pub struct Slot {
    pub name: &'static str,
    pub wants: Wants,
    pub required: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Wants {
    /// One value per symbol, or one for all of them.
    Symbols,
    /// One value for the market.
    Market,
    /// What `covariance` gives.
    Risk,
    /// What `factors` or `loadings` gives.
    Factors,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Gives {
    /// One value per symbol if any input has that, else one for the market.
    Values,
    Market,
    Weights,
    /// For every pair of symbols.
    Risk,
    /// For every symbol, one value per factor.
    Factors,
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
    /// 0 or more.
    Size,
    /// Above 0, up to 1.
    Fraction,
    /// Arithmetic on the inputs, by their names.
    Formula,
    /// Bits of a number.
    Width,
    /// From -1 to 1.
    Correlation,
    /// From 0 to 1, or "ledoit_wolf", which reads as -1.
    Shrink,
}

/// A layer's settings, checked.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings(BTreeMap<&'static str, f64>, Option<Formula>);

const MOST: u64 = 100_000;
/// Not for recipes: how many bars back a window ends.
const EARLIER: &str = "(earlier)";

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

/// Every layer has this one.
const WIDTH: Setting = Setting { key: "width", allows: Allows::Width, required: false };
const FORMULA: Setting = Setting { key: "value", allows: Allows::Formula, required: true };
const WARM_UP: Setting = Setting { key: "history", allows: Allows::Whole(2), required: true };
const DECAY: Setting = Setting { key: "decay", allows: Allows::Fraction, required: true };
const SOME_DECAY: Setting = Setting { key: "decay", allows: Allows::Fraction, required: false };
const SHRINK: Setting = Setting { key: "shrink", allows: Allows::Shrink, required: false };
const UNIT: Setting = Setting { key: "unit", allows: Allows::Word("correlation"), required: false };
const COUNT: Setting = Setting { key: "count", allows: Allows::Whole(1), required: true };
const SKIP: Setting = Setting { key: "skip", allows: Allows::Whole(0), required: false };
const CORR: Setting = Setting { key: "corr", allows: Allows::Correlation, required: true };
const LINKAGE: Setting =
    Setting { key: "linkage", allows: Allows::Word("single"), required: false };
const GROUP_CAP: Setting = Setting { key: "group_cap", allows: Allows::Fraction, required: false };
const RIDGE: Setting = Setting { key: "ridge", allows: Allows::Size, required: false };
const LIMIT: Setting = Setting { key: "limit", allows: Allows::Size, required: false };
const STATE: Setting = Setting { key: "state", allows: Allows::Whole(0), required: true };
const PAST: Setting = Setting { key: "history", allows: Allows::Whole(1), required: true };
const SHARE: Setting = Setting { key: "share", allows: Allows::Fraction, required: true };
const CAP: Setting = Setting { key: "cap", allows: Allows::Fraction, required: true };
const LEAST: Setting = Setting { key: "least", allows: Allows::Fraction, required: true };
const MIN_ENTER: Setting = Setting { key: "min_enter", allows: Allows::Whole(0), required: false };
const MIN_STAY: Setting = Setting { key: "min_stay", allows: Allows::Whole(0), required: false };

const fn needs(name: &'static str, wants: Wants) -> Slot {
    Slot { name, wants, required: true }
}

const fn takes(name: &'static str, wants: Wants) -> Slot {
    Slot { name, wants, required: false }
}

const VALUE: Kind = Kind {
    name: "",
    about: "",
    takes: Takes::One,
    settings: &[],
    gives: Gives::Values,
    blanks: Blanks::Pass,
    across_symbols: false,
    newest_only: false,
    needs_same_bars: false,
    takes_weights: false,
    trained: false,
};

const ROLLING: Kind = Kind { settings: &[WINDOW, MIN_BARS, WITHIN], ..VALUE };
const SESSION: Kind = Kind { takes: Takes::Field, newest_only: true, ..VALUE };
const ACROSS: Kind = Kind { across_symbols: true, needs_same_bars: true, ..VALUE };
/// Works on a whole portfolio at once.
const WHOLE: Kind = Kind { newest_only: true, takes_weights: true, ..ACROSS };
const MARKET: Kind = Kind { gives: Gives::Market, blanks: Blanks::Absorb, ..ACROSS };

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
    Kind { name: "rolling_median", about: "median of the last `window` bars", ..ROLLING },
    Kind { name: "rolling_max", about: "highest of the last `window` bars", ..ROLLING },
    Kind { name: "rolling_min", about: "lowest of the last `window` bars", ..ROLLING },
    Kind {
        name: "rolling_quantile",
        about: "the value that `share` of the last `window` bars are below",
        settings: &[WINDOW, MIN_BARS, WITHIN, SHARE],
        ..VALUE
    },
    Kind {
        name: "rolling_rank",
        about: "place of the newest value among the last `window` bars, as a share: 1 is the highest",
        ..ROLLING
    },
    Kind { name: "rolling_count", about: "how many of the last `window` bars have a value", ..ROLLING },
    Kind {
        name: "rolling_corr",
        about: "correlation of the two over the last `window` bars",
        takes: Takes::Two,
        ..ROLLING
    },
    Kind {
        name: "distance",
        about: "how unusual the newest values are, together, next to the `window` bars before them",
        takes: Takes::Any,
        settings: &[WINDOW, MIN_BARS, RIDGE],
        ..VALUE
    },
    Kind {
        name: "exposures",
        about: "how much of each symbol best explains the first, a market series, over the last `window` bars",
        takes: Takes::TwoOrThree,
        settings: &[WINDOW, MIN_BARS, RIDGE],
        newest_only: true,
        ..ACROSS
    },
    Kind {
        name: "rolling_beta",
        about: "slope of the first on the second over the last `window` bars",
        takes: Takes::Two,
        ..ROLLING
    },
    Kind {
        name: "rolling_residual",
        about: "what the line through the last `window` bars leaves of the first's newest value",
        takes: Takes::Two,
        ..ROLLING
    },
    Kind {
        name: "ewm_std",
        about: "standard deviation of the last `window` bars, each older one weighing `decay` times as much",
        settings: &[WINDOW, DECAY],
        ..VALUE
    },
    Kind {
        name: "ewm_mean",
        about: "mean of the last `window` bars, each older one weighing `decay` times as much",
        settings: &[WINDOW, DECAY],
        ..VALUE
    },
    Kind {
        name: "wilder_mean",
        about: "Wilder's average, 1/`window` of each new value, started `history` bars ago",
        settings: &[WINDOW, WARM_UP],
        ..VALUE
    },
    Kind {
        name: "drawdown",
        about: "fall from the highest level of the last `window` bars, from returns",
        ..ROLLING
    },
    Kind { name: "lag", about: "the value `bars` bars ago", settings: &[BARS, WITHIN], ..VALUE },
    Kind {
        name: "formula",
        about: "arithmetic on the inputs, written in `value`",
        takes: Takes::Any,
        settings: &[FORMULA],
        takes_weights: true,
        ..VALUE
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
        name: "rank_share",
        about: "place among the symbols with a value, as a share: 1 is the highest",
        ..ACROSS
    },
    Kind { name: "place", about: "1 for the highest value, 2 for the next, and so on", ..ACROSS },
    Kind {
        name: "zscore",
        about: "standard deviations from the mean of the symbols, at most `limit`",
        settings: &[LIMIT],
        ..ACROSS
    },
    Kind {
        name: "normal_rank",
        about: "place among the symbols, spread like a normal distribution",
        ..ACROSS
    },
    Kind {
        name: "residual",
        about: "what the others leave unexplained of the first, across the symbols",
        takes: Takes::Any,
        settings: &[MIN_SYMBOLS],
        ..ACROSS
    },
    Kind {
        name: "market_corr",
        about: "correlation of the two over the symbols",
        takes: Takes::Two,
        ..MARKET
    },
    Kind { name: "market_mean", about: "mean over the symbols", ..MARKET },
    Kind { name: "market_sum", about: "sum over the symbols", ..MARKET },
    Kind { name: "market_std", about: "standard deviation over the symbols", ..MARKET },
    Kind { name: "market_max", about: "highest over the symbols", ..MARKET },
    Kind { name: "market_min", about: "lowest over the symbols", ..MARKET },
    Kind { name: "market_count", about: "how many symbols have a value", ..MARKET },
    Kind {
        name: "market_quantile",
        about: "the value that `share` of the symbols are below",
        settings: &[SHARE],
        ..MARKET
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
        name: "custom",
        about: "result of your own code, averaged if there are several",
        takes: Takes::Any,
        settings: &[HISTORY],
        blanks: Blanks::Absorb,
        newest_only: true,
        takes_weights: true,
        trained: true,
        ..VALUE
    },
    Kind {
        name: "states",
        about: "chance that the market is in one `state` of a trained hidden Markov model",
        takes: Takes::Any,
        settings: &[STATE, PAST],
        newest_only: true,
        trained: true,
        ..VALUE
    },
    Kind {
        name: "covariance",
        about: "how the symbols move together over the last `window` bars",
        settings: &[WINDOW, MIN_BARS, SOME_DECAY, SHRINK, UNIT],
        gives: Gives::Risk,
        takes_weights: false,
        ..WHOLE
    },
    Kind {
        name: "factors",
        about: "how much each symbol moves with the `count` strongest common movements",
        settings: &[WINDOW, MIN_BARS, COUNT, SKIP],
        gives: Gives::Factors,
        takes_weights: false,
        ..WHOLE
    },
    Kind {
        name: "loadings",
        about: "the inputs side by side, as factors of your own",
        takes: Takes::Any,
        gives: Gives::Factors,
        takes_weights: false,
        ..WHOLE
    },
    Kind {
        name: "without_factors",
        about: "what the factors leave unexplained of the values",
        takes: Takes::Named(&[needs("values", Wants::Symbols), needs("factors", Wants::Factors)]),
        takes_weights: false,
        ..WHOLE
    },
    Kind {
        name: "portfolio_risk",
        about: "standard deviation of a portfolio in one bar",
        takes: Takes::Named(&[needs("weights", Wants::Symbols), needs("risk", Wants::Risk)]),
        gives: Gives::Market,
        blanks: Blanks::Absorb,
        ..WHOLE
    },
    Kind {
        name: "clusters",
        about: "a number for the cluster of each symbol: those whose correlation is at least `corr`",
        takes: Takes::Named(&[needs("risk", Wants::Risk)]),
        settings: &[CORR, LINKAGE],
        ..WHOLE
    },
    Kind {
        name: "risk_parity",
        about: "shares that add equal risk, or risk in proportion to a budget",
        takes: Takes::Named(&[needs("risk", Wants::Risk), takes("budget", Wants::Symbols)]),
        ..WHOLE
    },
    Kind {
        name: "hierarchical",
        about: "shares from dividing the risk between clusters, and then inside them",
        takes: Takes::Named(&[needs("risk", Wants::Risk)]),
        ..WHOLE
    },
    Kind {
        name: "optimize",
        about: "the weights with the best score after risk and costs, within limits",
        takes: Takes::Named(&[
            needs("score", Wants::Symbols),
            needs("cap", Wants::Symbols),
            takes("short_score", Wants::Symbols),
            takes("short_cap", Wants::Symbols),
            takes("long", Wants::Market),
            takes("short", Wants::Market),
            takes("variance", Wants::Symbols),
            takes("risk", Wants::Risk),
            takes("risk_aversion", Wants::Market),
            takes("factors", Wants::Factors),
            takes("factor_aversion", Wants::Market),
            takes("held", Wants::Symbols),
            takes("cost", Wants::Symbols),
            takes("can_long", Wants::Symbols),
            takes("can_short", Wants::Symbols),
        ]),
        gives: Gives::Weights,
        blanks: Blanks::Absorb,
        ..WHOLE
    },
    Kind {
        name: "long_short",
        about: "equal weights: long the top `fraction` of symbols, short the bottom",
        settings: &[FRACTION, MIN_SYMBOLS],
        gives: Gives::Weights,
        blanks: Blanks::Refuse,
        newest_only: true,
        ..ACROSS
    },
    Kind {
        name: "keep_top",
        about: "1 for symbols to hold: those that enter at the top, and those held that stay high enough",
        takes: Takes::Four,
        settings: &[MIN_ENTER, MIN_STAY],
        blanks: Blanks::Absorb,
        newest_only: true,
        ..ACROSS
    },
    Kind {
        name: "capped",
        about: "weights in proportion to the values, none above `cap`",
        takes: Takes::OneOrTwo,
        settings: &[CAP, MIN_SYMBOLS, GROUP_CAP],
        gives: Gives::Weights,
        blanks: Blanks::Absorb,
        newest_only: true,
        takes_weights: true,
        ..ACROSS
    },
    Kind {
        name: "weights",
        about: "the values as weights, 0 where one is missing",
        gives: Gives::Weights,
        blanks: Blanks::Absorb,
        newest_only: true,
        takes_weights: true,
        ..ACROSS
    },
    Kind {
        name: "rebalance",
        about: "the first weights, or the second (those held) while no change is as large as `least`",
        takes: Takes::Two,
        settings: &[LEAST],
        gives: Gives::Weights,
        blanks: Blanks::Absorb,
        newest_only: true,
        takes_weights: true,
        ..ACROSS
    },
];

impl Kind {
    /// Whether it can be told which symbols to compare.
    pub fn takes_among(&self) -> bool {
        self.across_symbols && self.name != "rebalance"
    }

    /// Whether it needs every symbol to have the same bars, to line them up.
    pub fn lines_up(&self) -> bool {
        matches!(self.name, "exposures" | "covariance" | "factors")
    }

    /// Whether it can work on groups of symbols side by side.
    pub fn takes_by(&self) -> bool {
        let compares = matches!(self.gives, Gives::Values | Gives::Market) && !self.newest_only;
        self.across_symbols && (compares || self.name == "capped")
    }

    pub fn find(name: &str) -> Result<&'static Kind, String> {
        KINDS.iter().find(|k| k.name == name).ok_or_else(|| {
            let known: Vec<_> = KINDS.iter().map(|k| k.name).collect();
            format!("there is no layer type {name:?}; there are {}", known.join(", "))
        })
    }

    pub fn read(&self, layer: &Layer) -> Result<Settings, String> {
        let settings = || self.settings.iter().chain([&WIDTH]);
        let known: Vec<_> = settings().map(|s| s.key).collect();
        if let Some(extra) = layer.settings.keys().find(|k| !known.contains(&k.as_str())) {
            let known = known.join(", ");
            return Err(format!("{} has no setting {extra:?}; it has {known}", self.name));
        }
        let mut read = BTreeMap::new();
        let mut formula = None;
        for setting in settings() {
            match layer.settings.get(setting.key) {
                Some(value) if setting.allows == Allows::Formula => {
                    let text = value.as_str().ok_or("value: write a formula, in quotes")?;
                    formula = Some(Formula::read(text, layer.of.list())?);
                }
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
        if self.name == "wilder_mean" && read["history"] < read["window"] {
            return Err("history is less than window".into());
        }
        if self.name == "capped" && layer.by.is_some() != read.contains_key("group_cap") {
            return Err("by and group_cap go together".into());
        }
        if read.get("shrink") == Some(&-1.0) && read.contains_key("decay") {
            return Err("ledoit_wolf goes without decay".into());
        }
        if self.name == "distance" {
            read.insert(EARLIER, 1.0);
        }
        Ok(Settings(read, formula))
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
            Allows::Fraction => match value.as_f64() {
                Some(f) if f > 0.0 && f <= 1.0 => return Ok(f),
                _ => "a number above 0, up to 1".into(),
            },
            Allows::Width => match value.as_u64() {
                Some(bits @ (32 | 64)) => return Ok(bits as f64),
                _ => "32 or 64".into(),
            },
            Allows::Size => match value.as_f64() {
                Some(f) if f.is_finite() && f >= 0.0 => return Ok(f),
                _ => "a number, 0 or more".into(),
            },
            Allows::Correlation => match value.as_f64() {
                Some(f) if (-1.0..=1.0).contains(&f) => return Ok(f),
                _ => "a number from -1 to 1".into(),
            },
            Allows::Shrink if value == "ledoit_wolf" => return Ok(-1.0),
            Allows::Shrink => match value.as_f64() {
                Some(f) if (0.0..=1.0).contains(&f) => return Ok(f),
                _ => "a number from 0 to 1, or \"ledoit_wolf\"".into(),
            },
            Allows::Formula => unreachable!("read by the kind"),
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

    pub fn maybe(&self, key: &str) -> Option<f64> {
        self.0.get(key).copied()
    }

    pub fn number(&self, key: &str) -> f64 {
        self.0[key]
    }

    /// Whether results are rounded to 32 bits.
    pub fn narrow(&self) -> bool {
        self.0.get("width") == Some(&32.0)
    }

    pub fn formula(&self) -> &Formula {
        self.1.as_ref().expect("checked")
    }

    pub fn together(&self) -> bool {
        self.0.contains_key("symbols")
    }

    pub fn within_session(&self) -> bool {
        self.0.contains_key("within")
    }

    /// How many bars before a value's own bar go into it.
    pub fn lookback(&self) -> usize {
        let with_own = self.whole("window").max(self.whole("history"));
        let earlier = self.whole(EARLIER).unwrap_or(0);
        self.whole("bars").or(with_own.map(|n| n - 1 + earlier)).unwrap_or(0)
    }
}
