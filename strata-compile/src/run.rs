//! Runs a model: the newest data in, target weights out.
//!
//! A symbol's bars are those in which every field of the pipe is there; a minute without a trade
//! is simply not one of its bars. "Five bars back" counts those, as research code that drops empty
//! rows does. A symbol sits out if the newest row of a regular pipe is not one of its bars, unless
//! the pipe says `if_missing = "blank"`.

use std::collections::BTreeMap;

use crate::data::Data;
use crate::graph::{Input, Step};
use crate::network::Runner;
use crate::recipe::{IfMissing, Per};
use crate::{Model, Result};

/// One pipe's data. Rows are bars, oldest first; the last one is the newest that is finished.
pub struct Feed<'a> {
    pub rows: usize,
    /// By field: rows x symbols (or x 1), row after row. NaN where there is nothing.
    pub fields: BTreeMap<String, &'a [f64]>,
    /// Which session each row belongs to. May be empty if no layer asks.
    pub session: &'a [i64],
}

/// The newest value of every layer, and which symbols took part.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    pub active: Vec<bool>,
    /// One per symbol, or a single one for the market. NaN where there is none.
    pub layers: BTreeMap<String, Vec<f64>>,
    /// Zero means to hold nothing. NaN means the symbol sat out.
    pub weights: Vec<f64>,
}

/// A feed's columns, and for each the rows that are its bars, newest first.
struct Series<'a> {
    feed: &'a Feed<'a>,
    columns: usize,
    bars: Vec<Vec<usize>>,
}

/// A layer's newest values by column, newest first.
type Values = Vec<Vec<f64>>;

impl Model {
    pub fn run(&self, feeds: &BTreeMap<String, Feed>) -> Result<Outcome> {
        let symbols = self.universe().len();
        let mut series = BTreeMap::new();
        for (name, pipe) in &self.recipe().pipes {
            let feed = feeds.get(name).ok_or(format!("pipe {name:?} was given no data"))?;
            let columns = if pipe.per == Per::Symbol { symbols } else { 1 };
            let plan = &self.plan().pipes[name];
            check(feed, &pipe.fields, columns).map_err(|e| format!("pipe {name:?}: {e}"))?;
            let limit = plan.sessions.map_or(plan.bars, |_| usize::MAX);
            series.insert(name.as_str(), Series::new(feed, columns, limit));
        }
        if let Some(name) = feeds.keys().find(|name| !self.recipe().pipes.contains_key(*name)) {
            return Err(format!("there is no pipe {name:?}").into());
        }
        if let Some(name) = self.steps().iter().find_map(|step| step.without_sessions(&series)) {
            return Err(format!("pipe {name:?} needs a session for every row").into());
        }

        let mut active = vec![true; symbols];
        for (name, pipe) in &self.recipe().pipes {
            if pipe.if_missing == IfMissing::Blank {
                continue;
            }
            let data = &series[name.as_str()];
            let newest = |bars: &Vec<usize>| match bars.first() {
                Some(row) => pipe.every == "irregular" || row + 1 == data.feed.rows,
                None => false,
            };
            for (symbol, active) in active.iter_mut().enumerate() {
                *active &= newest(&data.bars[symbol.min(data.columns - 1)]);
            }
        }

        let mut done: Vec<Values> = vec![];
        for step in self.steps() {
            let values = step.run(&series, &done, &active, self)?;
            done.push(values);
        }
        let newest = |values: &Values| values.iter().map(|v| v[0]).collect::<Vec<_>>();
        let layers: BTreeMap<_, _> =
            self.steps().iter().zip(&done).map(|(s, v)| (s.name.clone(), newest(v))).collect();
        let weights = layers[&self.recipe().output.weights].clone();
        Ok(Outcome { active, layers, weights })
    }
}

fn check(feed: &Feed, fields: &[String], columns: usize) -> std::result::Result<(), String> {
    if feed.rows == 0 {
        return Err("it has no rows".into());
    }
    let size = feed.rows.checked_mul(columns);
    for field in fields {
        let data = feed.fields.get(field).ok_or(format!("field {field:?} was given no data"))?;
        if Some(data.len()) != size {
            return Err(format!("field {field:?} should be {} by {columns}", feed.rows));
        }
    }
    if let Some(extra) = feed.fields.keys().find(|f| !fields.contains(f)) {
        return Err(format!("it has no field {extra:?}"));
    }
    if !feed.session.is_empty() && feed.session.len() != feed.rows {
        return Err(format!("there should be {} sessions, one for each row", feed.rows));
    }
    Ok(())
}

impl<'a> Series<'a> {
    fn new(feed: &'a Feed<'a>, columns: usize, limit: usize) -> Self {
        let full = |row: usize, column: usize| {
            feed.fields.values().all(|data| !data[row * columns + column].is_nan())
        };
        let bars = (0..columns)
            .map(|c| (0..feed.rows).rev().filter(|r| full(*r, c)).take(limit).collect())
            .collect();
        Series { feed, columns, bars }
    }

    fn session(&self, column: usize, bar: usize) -> i64 {
        self.feed.session[self.bars[column][bar]]
    }
}

impl Step {
    fn without_sessions<'a>(&'a self, series: &BTreeMap<&str, Series>) -> Option<&'a str> {
        let asks = self.settings.within_session()
            || matches!(self.kind.takes, crate::layers::Takes::Field);
        let pipe = match (&self.pipe, &self.inputs[0]) {
            (Some(pipe), _) | (None, Input::Field(pipe, _)) => pipe.as_str(),
            _ => return None,
        };
        (asks && series[pipe].feed.session.is_empty()).then_some(pipe)
    }

    fn run(
        &self,
        series: &BTreeMap<&str, Series>,
        done: &[Values],
        active: &[bool],
        model: &Model,
    ) -> Result<Values> {
        let columns = if self.per == Per::Symbol { active.len() } else { 1 };
        // Only as many values as there are bars, however many the recipe would like.
        let have = |pipe: &String| series[pipe.as_str()].bars.iter().map(Vec::len).max();
        let rows = self.pipe.as_ref().and_then(have).unwrap_or(1).clamp(1, self.rows);

        let value = |input: &Input, column: usize, bar: usize| -> f64 {
            match input {
                Input::Step(step) => {
                    let values = &done[*step];
                    values[column.min(values.len() - 1)].get(bar).copied().unwrap_or(f64::NAN)
                }
                Input::Field(pipe, field) => {
                    let s = &series[pipe.as_str()];
                    let column = column.min(s.columns - 1);
                    let row = s.bars[column].get(bar);
                    row.map_or(f64::NAN, |row| s.feed.fields[field][row * s.columns + column])
                }
            }
        };
        let first = |column, bar| value(&self.inputs[0], column, bar);
        let second = |column, bar| value(&self.inputs[1], column, bar);
        let each = |f: &dyn Fn(usize, usize) -> f64| -> Values {
            let finite = |v: f64| if v.is_finite() { v } else { f64::NAN };
            (0..columns).map(|c| (0..rows).map(|bar| finite(f(c, bar))).collect()).collect()
        };
        // Whether a bar exists and, if asked, belongs to the same session as a later one.
        let reaches = |column: usize, from: usize, to: usize| -> bool {
            let s = &series[self.pipe.as_deref().expect("looking back needs a pipe")];
            let column = column.min(s.columns - 1);
            to < s.bars[column].len()
                && (!self.settings.within_session()
                    || s.session(column, from) == s.session(column, to))
        };
        let window = |column: usize, bar: usize| -> Vec<f64> {
            let size = self.settings.whole("window").expect("rolling layers have a window");
            let values: Vec<f64> = (bar..bar + size)
                .take_while(|b| reaches(column, bar, *b))
                .map(|b| first(column, b))
                .filter(|v| !v.is_nan())
                .collect();
            let least = self.settings.whole("min_bars").unwrap_or(size);
            if values.len() < least {
                return vec![];
            }
            values
        };
        // Values of the current session, and of each earlier one, newest first.
        let sessions = |column: usize| -> Vec<Vec<f64>> {
            let Input::Field(pipe, _) = &self.inputs[0] else { unreachable!("checked") };
            let s = &series[pipe.as_str()];
            let mut groups: Vec<Vec<f64>> = vec![];
            for bar in 0..s.bars[column].len() {
                if bar == 0 || s.session(column, bar) != s.session(column, bar - 1) {
                    if groups.len() > self.settings.whole("sessions").unwrap_or(0) {
                        break;
                    }
                    groups.push(vec![]);
                }
                groups.last_mut().expect("just added").push(first(column, bar));
            }
            groups
        };
        let taking_part = || {
            (0..active.len()).filter(|s| active[*s]).map(|s| (s, first(s, 0))).collect::<Vec<_>>()
        };

        Ok(match self.kind.name {
            "return" => {
                let back = self.settings.lookback();
                each(&|c, bar| match reaches(c, bar, bar + back) {
                    true => first(c, bar) / first(c, bar + back) - 1.0,
                    false => f64::NAN,
                })
            }
            "log" => each(&|c, bar| first(c, bar).ln()),
            "log1p" => each(&|c, bar| first(c, bar).ln_1p()),
            "ratio" => each(&|c, bar| first(c, bar) / second(c, bar)),
            "fill" => each(&|c, bar| match first(c, bar) {
                v if v.is_nan() => self.settings.number("value"),
                v => v,
            }),
            "difference" => each(&|c, bar| first(c, bar) - second(c, bar)),
            "spread_bps" => each(&|c, bar| {
                let (bid, ask) = (first(c, bar), second(c, bar));
                (ask - bid) / (0.5 * (ask + bid)) * 1e4
            }),
            "rolling_sum" => each(&|c, bar| match window(c, bar) {
                values if values.is_empty() => f64::NAN,
                values => values.iter().sum(),
            }),
            "rolling_mean" => each(&|c, bar| mean(&window(c, bar))),
            "rolling_std" => each(&|c, bar| {
                let values = window(c, bar);
                if values.len() < 2 {
                    return f64::NAN;
                }
                let middle = mean(&values);
                let squares: f64 = values.iter().map(|v| (v - middle).powi(2)).sum();
                (squares / (values.len() as f64 - 1.0)).sqrt()
            }),
            "session_sum" => each(&|c, _| match sessions(c).first() {
                Some(today) => today.iter().sum(),
                None => f64::NAN,
            }),
            "session_bar" => each(&|c, _| match sessions(c).first() {
                Some(today) => today.len() as f64 - 1.0,
                None => f64::NAN,
            }),
            "past_sessions_mean" => each(&|c, _| {
                let means: Vec<f64> = sessions(c).iter().skip(1).map(|s| mean(s)).collect();
                match Some(means.len()) == self.settings.whole("sessions") {
                    true => mean(&means),
                    false => f64::NAN,
                }
            }),
            "rank" => rank(&taking_part(), active.len()),
            "market_mean" => {
                let known = taking_part()
                    .iter()
                    .map(|(_, v)| *v)
                    .filter(|v| !v.is_nan())
                    .collect::<Vec<_>>();
                vec![vec![mean(&known)]]
            }
            "trees" => {
                let trained = self.data.iter().map(|name| &model.data()[name]);
                let forests: Vec<_> = trained
                    .filter_map(|data| match data {
                        Data::Trees(forest) => Some(forest),
                        _ => None,
                    })
                    .collect();
                let mut x = vec![0.0; self.inputs.len()];
                (0..columns)
                    .map(|c| {
                        if self.per == Per::Symbol && !active[c] {
                            return vec![f64::NAN];
                        }
                        x.iter_mut().zip(&self.inputs).for_each(|(x, i)| *x = value(i, c, 0));
                        let sum: f64 = forests.iter().map(|f| f.predict(&x)).sum();
                        vec![sum / forests.len() as f64]
                    })
                    .collect()
            }
            "linear" => {
                let models: Vec<_> = self.data.iter().map(|name| &model.data()[name]).collect();
                each(&|c, bar| {
                    let x: Vec<f64> = self.inputs.iter().map(|i| value(i, c, bar)).collect();
                    let of = |data: &&Data| match data {
                        Data::Linear(linear) => linear.predict(&x),
                        _ => f64::NAN,
                    };
                    models.iter().map(of).sum::<f64>() / models.len() as f64
                })
            }
            "network" => {
                let of = |c, i, back| value(&self.inputs[i], c, back);
                let here = |c| self.per == Per::Market || active[c];
                self.network(&model.runners()[&self.name], &of, &here)?
            }
            "long_short" => self.long_short(&taking_part(), active.len()),
            other => unreachable!("{other} has no code"),
        })
    }

    /// `value` is by symbol, input and bars back. A symbol takes part with all of its values, or
    /// not at all.
    fn network(
        &self,
        runners: &[Runner],
        value: &dyn Fn(usize, usize, usize) -> f64,
        here: &dyn Fn(usize) -> bool,
    ) -> Result<Values> {
        let shape = runners[0].shape();
        let (symbols, history) = (shape.symbols, shape.history.unwrap_or(1));
        let mut values: Vec<f32> = Vec::with_capacity(symbols * shape.each());
        let mut takes_part = Vec::with_capacity(symbols);
        for symbol in 0..symbols {
            let start = values.len();
            for back in (0..history).rev() {
                values.extend((0..shape.features).map(|i| value(symbol, i, back) as f32));
            }
            let whole = values[start..].iter().all(|v| v.is_finite());
            if !(whole && here(symbol)) {
                values[start..].fill(0.0);
            }
            takes_part.push(whole && here(symbol));
        }
        let mut sums = vec![0.0; symbols];
        if takes_part.contains(&true) {
            for runner in runners {
                let out = runner.run(&values, &takes_part);
                let out = out.map_err(|e| format!("layer {:?}: {e}", self.name))?;
                sums.iter_mut().zip(out).for_each(|(sum, v)| *sum += v);
            }
        }
        let mean = |(sum, here): (f64, bool)| match sum / runners.len() as f64 {
            v if here && v.is_finite() => vec![v],
            _ => vec![f64::NAN],
        };
        Ok(sums.into_iter().zip(takes_part).map(mean).collect())
    }

    fn long_short(&self, scores: &[(usize, f64)], symbols: usize) -> Values {
        let mut out = vec![vec![f64::NAN]; symbols];
        scores.iter().for_each(|(symbol, _)| out[*symbol][0] = 0.0);
        let mut best: Vec<_> = scores.iter().filter(|(_, score)| !score.is_nan()).collect();
        // Equal scores keep the order of the universe.
        best.sort_by(|a, b| b.1.total_cmp(&a.1));
        let n = best.len();
        // A hair more, so that 0.29 of 100 symbols is 29 in spite of rounding.
        let side = (n as f64 * self.settings.share() + 1e-9) as usize;
        if side == 0 || n < self.settings.whole("min_symbols").unwrap_or(2) {
            return out;
        }
        for i in 0..side {
            out[best[i].0][0] = 0.5 / side as f64;
            out[best[n - 1 - i].0][0] = -0.5 / side as f64;
        }
        out
    }
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Equal values share the mean of their places. Places are counted among all symbols that take
/// part, with or without a value. A symbol on its own is in the middle.
fn rank(values: &[(usize, f64)], symbols: usize) -> Values {
    let mut out = vec![vec![f64::NAN]; symbols];
    if let [(symbol, _)] = values {
        out[*symbol][0] = 0.0;
        return out;
    }
    let mut known: Vec<_> = values.iter().filter(|(_, v)| !v.is_nan()).collect();
    known.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut start = 0;
    for equal in known.chunk_by(|a, b| a.1 == b.1) {
        let place = start as f64 + (equal.len() as f64 - 1.0) / 2.0;
        for (symbol, _) in equal {
            out[*symbol][0] = 2.0 * place / (values.len() as f64 - 1.0) - 1.0;
        }
        start += equal.len();
    }
    out
}
