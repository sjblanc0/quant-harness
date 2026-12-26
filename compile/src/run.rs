//! Runs a model: the newest data in, target weights out.
//!
//! A symbol's bars are those in which every field of the pipe is there; a minute without a trade
//! is simply not one of its bars. "Five bars back" counts those, as research code that drops empty
//! rows does. A symbol sits out if the newest row of a regular pipe is not one of its bars. If the
//! pipe says `if_missing = "blank"`, that row always counts, and what it lacks is missing: an older
//! bar never takes its place.

use std::collections::BTreeMap;

use crate::data::Data;
use crate::graph::{Input, Step};
use crate::layers::{Gives, Takes};
use crate::memory::{Memory, Recalled, MEMORY};
use crate::network::Runner;
use crate::recipe::{Gaps, IfMissing, Per, Source};
use crate::{construct, matrix, normal};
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
    /// One per symbol, or a single one for the market. NaN where there is none. Of a covariance
    /// it is each symbol's variance, and of factors its loading on the first one.
    pub layers: BTreeMap<String, Vec<f64>>,
    /// Zero means to hold nothing. NaN means the symbol sat out.
    pub weights: Vec<f64>,
    /// For the next decision.
    pub memory: Memory,
}

/// A feed's columns, and for each the rows that are its bars, newest first.
struct Series<'a> {
    feed: &'a Feed<'a>,
    columns: usize,
    bars: Vec<Vec<usize>>,
}

/// Symbols that are compared, each with its value.
type BySymbol = [(usize, f64)];

/// A layer's newest values by column, newest first.
type Values = Vec<Vec<f64>>;

impl Model {
    /// One decision. `memory` is what the last one gave back, or empty for the first.
    pub fn run(&self, feeds: &BTreeMap<String, Feed>, memory: &Memory) -> Result<Outcome> {
        let symbols = self.universe().len();
        let mut series = BTreeMap::new();
        for (name, pipe) in &self.recipe().pipes {
            let feed = feeds.get(name).ok_or(format!("pipe {name:?} was given no data"))?;
            let columns = if pipe.per == Per::Symbol { symbols } else { 1 };
            let plan = &self.plan().pipes[name];
            check(feed, &pipe.fields, columns).map_err(|e| format!("pipe {name:?}: {e}"))?;
            let limit = plan.sessions.map_or(plan.bars, |_| usize::MAX);
            let data = Series::new(feed, columns, limit, |row| {
                let newest = row + 1 == feed.rows && pipe.every != "irregular";
                pipe.gaps == Gaps::Keep || (newest && pipe.if_missing == IfMissing::Blank)
            });
            series.insert(name.as_str(), data);
        }
        if let Some(name) = feeds.keys().find(|name| !self.recipe().pipes.contains_key(*name)) {
            return Err(format!("there is no pipe {name:?}").into());
        }
        let recalled = memory.recall(self);
        let decisions = recalled.values().flatten().map(Vec::len).max().unwrap_or(1);
        let past = Feed { rows: decisions, fields: BTreeMap::new(), session: &[] };
        series.insert(MEMORY, Series::new(&past, 1, usize::MAX, |_| true));
        if let Some(name) = self.steps().iter().find_map(|step| step.without_sessions(&series)) {
            return Err(format!("pipe {name:?} needs a session for every row").into());
        }

        let mut active = vec![true; symbols];
        for (name, pipe) in &self.recipe().pipes {
            if pipe.if_missing == IfMissing::Blank || pipe.from != Source::Feed {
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
            let mut values = step.run(&series, &recalled, &done, &active, self)?;
            if step.settings.narrow() {
                values.iter_mut().flatten().for_each(|v| *v = f64::from(*v as f32));
            }
            done.push(values);
        }
        let newest = |step: &Step, values: &Values| -> Vec<f64> {
            let own = |i| if step.kind.gives == Gives::Risk { i } else { 0 };
            values.iter().enumerate().map(|(i, v)| v[own(i)]).collect()
        };
        let layers: BTreeMap<_, _> =
            self.steps().iter().zip(&done).map(|(s, v)| (s.name.clone(), newest(s, v))).collect();
        let weights = layers[&self.recipe().output.weights].clone();
        let memory = Memory::save(self, recalled, &layers);
        Ok(Outcome { active, layers, weights, memory })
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
    /// `counts` says which rows are bars whatever they lack.
    fn new(
        feed: &'a Feed<'a>,
        columns: usize,
        limit: usize,
        counts: impl Fn(usize) -> bool,
    ) -> Self {
        let full = |row: usize, column: usize| {
            counts(row) || feed.fields.values().all(|data| !data[row * columns + column].is_nan())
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
        let asks = self.settings.within_session() || matches!(self.kind.takes, Takes::Field);
        let pipe = match (&self.pipe, &self.inputs[0]) {
            (Some(pipe), _) | (None, Input::Field(pipe, _)) => pipe.as_str(),
            _ => return None,
        };
        (asks && series[pipe].feed.session.is_empty()).then_some(pipe)
    }

    fn run(
        &self,
        series: &BTreeMap<&str, Series>,
        memory: &Recalled,
        done: &[Values],
        active: &[bool],
        model: &Model,
    ) -> Result<Values> {
        let columns = if self.per == Per::Symbol { active.len() } else { 1 };
        // Only as many values as there are bars, however many the recipe would like.
        let have = |pipe: &String| series[pipe.as_str()].bars.iter().map(Vec::len).max();
        let rows = match self.constant {
            true => self.rows,
            false => self.pipe.as_ref().and_then(have).unwrap_or(1).clamp(1, self.rows),
        };

        // Every input as far back as it is needed, so that looking values up is quick.
        let back = match self.kind.takes {
            Takes::Field => usize::MAX, // whole sessions
            _ => rows + self.settings.lookback(),
        };
        // What it compares by comes after its own inputs.
        let all: Vec<&Input> = self.inputs.iter().chain(&self.among).chain(&self.by).collect();
        let fields: Vec<Option<Values>> = all
            .iter()
            .map(|input| match input {
                Input::Step(_) | Input::Memory(_) | Input::Group(_) | Input::Number(_) => None,
                Input::Field(pipe, field) => {
                    let s = &series[pipe.as_str()];
                    let values = &s.feed.fields[field];
                    let column = |c: usize| {
                        let bars = s.bars[c].iter().take(back);
                        bars.map(|row| values[row * s.columns + c]).collect()
                    };
                    Some((0..s.columns).map(column).collect())
                }
            })
            .collect();
        enum Known<'a> {
            ByBar(&'a Values),
            Always(&'a [f64]),
            Number(f64),
        }
        let inputs: Vec<Known> = all
            .iter()
            .zip(&fields)
            .map(|(input, field)| match (input, field) {
                (Input::Step(step), _) => Known::ByBar(&done[*step]),
                (Input::Memory(name), _) => Known::ByBar(&memory[name]),
                (Input::Group(members), _) => Known::Always(members),
                (Input::Number(n), _) => Known::Number(*n),
                (_, Some(values)) => Known::ByBar(values),
                _ => unreachable!("just made"),
            })
            .collect();
        let value = |input: usize, column: usize, bar: usize| -> f64 {
            let values = match inputs[input] {
                Known::ByBar(values) => values,
                Known::Always(values) => return values[column],
                Known::Number(n) => return n,
            };
            values[column.min(values.len() - 1)].get(bar).copied().unwrap_or(f64::NAN)
        };
        let first = |column, bar| value(0, column, bar);
        let second = |column, bar| value(1, column, bar);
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
        let size = || self.settings.whole("window").expect("rolling layers have a window");
        let least = || self.settings.whole("min_bars").unwrap_or_else(size);
        let window = |column: usize, bar: usize| -> Vec<f64> {
            let values: Vec<f64> = (bar..bar + size())
                .take_while(|b| reaches(column, bar, *b))
                .map(|b| first(column, b))
                .filter(|v| !v.is_nan())
                .collect();
            if values.len() < least() {
                return vec![];
            }
            values
        };
        // The bars where both inputs have a value, and the offset and slope of the line through the bars where both inputs have a value.
        let pairs = |column: usize, bar: usize| -> Vec<(f64, f64)> {
            (bar..bar + size())
                .take_while(|b| reaches(column, bar, *b))
                .map(|b| (first(column, b), second(column, b)))
                .filter(|(y, x)| !y.is_nan() && !x.is_nan())
                .collect()
        };
        let line = |column: usize, bar: usize| -> Option<(f64, f64)> {
            let pairs = pairs(column, bar);
            if pairs.len() < least() {
                return None;
            }
            let n = pairs.len() as f64;
            let y = pairs.iter().map(|p| p.0).sum::<f64>() / n;
            let x = pairs.iter().map(|p| p.1).sum::<f64>() / n;
            let spread: f64 = pairs.iter().map(|p| (p.1 - x).powi(2)).sum();
            let slope = pairs.iter().map(|p| (p.0 - y) * (p.1 - x)).sum::<f64>() / spread;
            slope.is_finite().then_some((y - slope * x, slope))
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
        let compared = |symbol: usize, bar: usize| -> bool {
            let chosen = |v: f64| v != 0.0 && !v.is_nan();
            active[symbol]
                && (self.among.is_none() || chosen(value(self.inputs.len(), symbol, bar)))
        };
        let members = |bar: usize| -> Vec<(usize, f64)> {
            (0..active.len()).filter(|s| compared(*s, bar)).map(|s| (s, first(s, bar))).collect()
        };
        let taking_part = || members(0);
        // The symbols of a bar that are compared with each other.
        let groups = |bar: usize| -> Vec<Vec<(usize, f64)>> {
            if self.by.is_none() {
                return vec![members(bar)];
            }
            let mut groups: Vec<(f64, Vec<(usize, f64)>)> = vec![];
            for (symbol, v) in members(bar) {
                let label = value(all.len() - 1, symbol, bar);
                match groups.iter_mut().find(|(l, _)| *l == label) {
                    Some((_, group)) => group.push((symbol, v)),
                    None if label.is_nan() => {}
                    None => groups.push((label, vec![(symbol, v)])),
                }
            }
            groups.into_iter().map(|(_, group)| group).collect()
        };
        // Layers that compare symbols do so bar by bar.
        let across = |f: &dyn Fn(usize, &BySymbol) -> Vec<f64>| -> Values {
            let mut out = vec![Vec::with_capacity(rows); columns];
            for bar in 0..rows {
                if columns == 1 {
                    out[0].push(f(bar, &members(bar))[0]);
                    continue;
                }
                out.iter_mut().for_each(|column| column.push(f64::NAN));
                for group in groups(bar) {
                    let found = f(bar, &group);
                    // One number for the whole group, or one for each symbol.
                    let of = |s: usize| if found.len() == 1 { found[0] } else { found[s] };
                    group.iter().for_each(|(s, _)| out[*s][bar] = of(*s));
                }
            }
            out
        };
        // Inputs that go by name. Of a matrix, `value` gives the row of a symbol.
        let slot = |name: &str| self.slots.iter().position(|s| *s == name);
        let named = |name: &str, s: usize, or: f64| slot(name).map_or(or, |i| value(i, s, 0));
        let row = |i: usize, s: usize| -> &[f64] {
            match inputs[i] {
                Known::ByBar(values) => &values[s],
                _ => unreachable!("only layers give a matrix"),
            }
        };
        // Whether a symbol has its part of a matrix, if there is one.
        let known_row = |name: &str, s: usize| match slot(name) {
            Some(i) if name == "risk" => !row(i, s)[s].is_nan(),
            Some(i) => row(i, s).iter().all(|v| !v.is_nan()),
            None => true,
        };
        let risk_of = |own: &[usize]| -> Vec<f64> {
            let i = slot("risk").expect("asked for only where it is given");
            own.iter().flat_map(|a| own.iter().map(|b| row(i, *a)[*b])).collect()
        };
        let factors_of = |own: &[usize]| -> Vec<Vec<f64>> {
            let i = slot("factors").expect("asked for only where they are given");
            own.iter().map(|s| row(i, *s).to_vec()).collect()
        };
        let here = |f: &dyn Fn(usize) -> bool| -> Vec<usize> {
            (0..active.len()).filter(|s| compared(*s, 0) && f(*s)).collect()
        };
        // Symbols that take part get their values, the others `rest`.
        let give = |own: &[usize], found: Vec<f64>, rest: f64| -> Values {
            let mut out = vec![vec![rest]; columns];
            own.iter().zip(found).for_each(|(s, v)| out[*s][0] = v);
            out
        };
        // The last bars of the symbols that have enough of them, oldest first.
        let table = || -> (Vec<usize>, Vec<Vec<f64>>) {
            let enough = |s| (0..size()).filter(|b| first(s, *b).is_finite()).count() >= least();
            let own = here(&enough);
            let line = |bar| own.iter().map(|s| first(*s, bar)).collect();
            let rows = (0..size()).rev().map(line).collect();
            (own, rows)
        };
        // One number for the market from the values there are.
        let market = |f: &dyn Fn(&mut Vec<f64>) -> f64| -> Values {
            across(&|_, values| {
                let mut known: Vec<f64> =
                    values.iter().map(|(_, v)| *v).filter(|v| !v.is_nan()).collect();
                vec![if known.is_empty() { f64::NAN } else { f(&mut known) }]
            })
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
            "rolling_median" => each(&|c, bar| match window(c, bar) {
                values if values.is_empty() => f64::NAN,
                mut values => quantile(&mut values, 0.5),
            }),
            "rolling_max" => each(&|c, bar| window(c, bar).into_iter().fold(f64::NAN, f64::max)),
            "rolling_min" => each(&|c, bar| window(c, bar).into_iter().fold(f64::NAN, f64::min)),
            "rolling_quantile" => {
                let share = self.settings.number("share");
                each(&|c, bar| match window(c, bar) {
                    values if values.is_empty() => f64::NAN,
                    mut values => quantile(&mut values, share),
                })
            }
            "rolling_rank" => each(&|c, bar| {
                let (values, newest) = (window(c, bar), first(c, bar));
                let below = values.iter().filter(|v| **v < newest).count() as f64;
                let equal = values.iter().filter(|v| **v == newest).count() as f64;
                match equal > 0.0 {
                    true => (below + (equal + 1.0) / 2.0) / values.len() as f64,
                    false => f64::NAN, // it has no newest value, or too few others
                }
            }),
            "rolling_count" => each(&|c, bar| {
                let bars = (bar..bar + size()).take_while(|b| reaches(c, bar, *b)).count();
                let known = (bar..bar + bars).filter(|b| !first(c, *b).is_nan()).count();
                if bars < least() {
                    f64::NAN
                } else {
                    known as f64
                }
            }),
            "rolling_corr" => each(&|c, bar| match pairs(c, bar) {
                pairs if pairs.len() < least() => f64::NAN,
                pairs => correlation(&pairs),
            }),
            "distance" => each(&|c, bar| {
                let row = |b: usize| -> Option<Vec<f64>> {
                    let row: Vec<f64> = (0..self.inputs.len()).map(|i| value(i, c, b)).collect();
                    row.iter().all(|v| v.is_finite()).then_some(row)
                };
                let before = bar + 1..bar + 1 + size();
                let rows: Vec<_> =
                    before.take_while(|b| reaches(c, bar, *b)).filter_map(row).collect();
                let Some(newest) = row(bar).filter(|_| rows.len() >= least().max(2)) else {
                    return f64::NAN;
                };
                let (mut spread, means) = matrix::covariance(&rows);
                let n = newest.len();
                let ridge = self.settings.maybe("ridge").unwrap_or(0.0);
                (0..n).for_each(|i| spread[i * n + i] += ridge);
                let away: Vec<f64> = newest.iter().zip(&means).map(|(v, m)| v - m).collect();
                matrix::cholesky(&spread, n)
                    .map_or(f64::NAN, |l| matrix::forward(&l, &away).iter().map(|v| v * v).sum())
            }),
            "exposures" => {
                let own: Vec<usize> = taking_part().into_iter().map(|(s, _)| s).collect();
                let n = own.len();
                let mut out = vec![vec![f64::NAN]; columns];
                let start = |s: usize| match self.inputs.len() {
                    3 => value(2, s, 0),
                    _ => 0.0,
                };
                let starts: Vec<f64> = own.iter().map(|s| start(*s)).collect();
                let ridge = self.settings.maybe("ridge").unwrap_or(0.0);
                let (mut square, mut known) = (vec![0.0; n * n], vec![0.0; n]);
                let mut bars = 0;
                for bar in 0..size() {
                    let x: Vec<f64> = own.iter().map(|s| second(*s, bar)).collect();
                    let y = first(0, bar);
                    if !y.is_finite() || x.iter().any(|v| !v.is_finite()) {
                        continue;
                    }
                    bars += 1;
                    for i in 0..n {
                        known[i] += x[i] * y;
                        (0..n).for_each(|j| square[i * n + j] += x[i] * x[j]);
                    }
                }
                for i in 0..n {
                    square[i * n + i] += ridge;
                    known[i] += ridge * starts[i];
                }
                let found = match bars < least() {
                    // Too little is known yet: what it was told to begin with, if anything.
                    true => (self.inputs.len() == 3).then_some(starts),
                    false => matrix::cholesky(&square, n).map(|l| matrix::solve(&l, &known)),
                };
                let found = found.unwrap_or_else(|| vec![f64::NAN; n]);
                own.iter().zip(found).for_each(|(s, v)| out[*s][0] = v);
                out
            }
            "rolling_beta" => each(&|c, bar| line(c, bar).map_or(f64::NAN, |(_, slope)| slope)),
            "rolling_residual" => each(&|c, bar| match line(c, bar) {
                Some((offset, slope)) => first(c, bar) - offset - slope * second(c, bar),
                None => f64::NAN,
            }),
            "ewm_mean" => {
                let decay = self.settings.number("decay");
                each(&|c, bar| {
                    let (mut weight, mut total, mut sum) = (1.0, 0.0, 0.0);
                    for v in (bar..bar + size()).map(|b| first(c, b)) {
                        if !v.is_nan() {
                            total += weight;
                            sum += weight * v;
                        }
                        weight *= decay;
                    }
                    sum / total
                })
            }
            "ewm_std" => {
                let decay = self.settings.number("decay");
                each(&|c, bar| {
                    let (mut weight, mut total, mut sum, mut squares) = (1.0, 0.0, 0.0, 0.0);
                    for b in bar..bar + size() {
                        let v = first(c, b);
                        if !v.is_nan() {
                            total += weight;
                            sum += weight * v;
                            squares += weight * v * v;
                        }
                        weight *= decay;
                    }
                    (squares / total - (sum / total).powi(2)).max(0.0).sqrt()
                })
            }
            "wilder_mean" => {
                let history = self.settings.whole("history").expect("required");
                each(&|c, bar| {
                    let values = (bar..bar + history).rev().map(|b| first(c, b));
                    let values: Vec<f64> = values.filter(|v| !v.is_nan()).collect();
                    if values.len() < size() || first(c, bar).is_nan() {
                        return f64::NAN;
                    }
                    let (start, rest) = values.split_at(size());
                    let n = size() as f64;
                    rest.iter().fold(mean(start), |old, v| (old * (n - 1.0) + v) / n)
                })
            }
            "drawdown" => each(&|c, bar| {
                // The oldest bar gives the first level; its own return came before that.
                let returns = window(c, bar);
                let Some((_, later)) = returns.split_last() else { return f64::NAN };
                let (mut level, mut highest) = (1.0f64, 1.0f64);
                for r in later.iter().rev() {
                    level *= 1.0 + r;
                    highest = highest.max(level);
                }
                level / highest - 1.0
            }),
            "lag" => {
                let back = self.settings.lookback();
                each(&|c, bar| match reaches(c, bar, bar + back) {
                    true => first(c, bar + back),
                    false => f64::NAN,
                })
            }
            "formula" => {
                let formula = self.settings.formula();
                each(&|c, bar| formula.at(&|i| value(i, c, bar)))
            }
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
            "rank" => across(&|_, values| rank(values, columns)),
            "rank_share" => across(&|_, values| rank_share(values, columns)),
            "place" => across(&|_, values| {
                let mut out = vec![f64::NAN; columns];
                for (place, symbol) in best_first(values).into_iter().enumerate() {
                    out[symbol] = place as f64 + 1.0;
                }
                out
            }),
            "zscore" => {
                let limit = self.settings.maybe("limit").unwrap_or(f64::INFINITY);
                across(&|_, values| {
                    let known: Vec<f64> =
                        values.iter().map(|(_, v)| *v).filter(|v| !v.is_nan()).collect();
                    let (middle, spread) = (mean(&known), deviation(&known));
                    let score = |v: f64| match spread {
                        0.0 => 0.0 * v, // all are the same
                        _ => ((v - middle) / spread).clamp(-limit, limit),
                    };
                    let mut out = vec![f64::NAN; columns];
                    values.iter().for_each(|(s, v)| out[*s] = score(*v));
                    out
                })
            }
            "normal_rank" => across(&|_, values| {
                let mut out = vec![f64::NAN; columns];
                places(values, |symbol, place, known| {
                    // Blom's: no value is at the very end of the distribution.
                    out[symbol] = normal::inverse((place + 0.625) / (known as f64 + 0.25));
                });
                out
            }),
            "residual" => across(&|bar, values| {
                let rows: Vec<(usize, f64, Vec<f64>)> = values
                    .iter()
                    .map(|(s, y)| {
                        (*s, *y, (1..self.inputs.len()).map(|i| value(i, *s, bar)).collect())
                    })
                    .filter(|(_, y, x): &(_, f64, Vec<f64>)| {
                        y.is_finite() && x.iter().all(|v| v.is_finite())
                    })
                    .collect();
                let least = self.settings.whole("min_symbols").unwrap_or(2);
                let mut out = vec![f64::NAN; columns];
                if rows.len() >= least {
                    let left = unexplained(&rows);
                    rows.iter().zip(left).for_each(|((s, ..), v)| out[*s] = v);
                }
                out
            }),
            "market_corr" => across(&|bar, values| {
                let pairs: Vec<(f64, f64)> = values
                    .iter()
                    .map(|(s, v)| (*v, second(*s, bar)))
                    .filter(|(a, b)| !a.is_nan() && !b.is_nan())
                    .collect();
                vec![correlation(&pairs)]
            }),
            "states" => {
                let trained: Vec<_> = self.data.iter().map(|name| &model.data()[name]).collect();
                let state = self.settings.whole("state").expect("required");
                let history = self.settings.whole("history").expect("required");
                each(&|c, bar| {
                    let row = |b| (0..self.inputs.len()).map(|i| value(i, c, b)).collect();
                    let known = |row: &Vec<f64>| row.iter().all(|v| v.is_finite());
                    let rows = (bar..bar + history).rev().map(row);
                    // It begins with the first bar that has all values.
                    let rows: Vec<Vec<f64>> = rows.skip_while(|row| !known(row)).collect();
                    let of = |data: &&Data| match data {
                        Data::States(states) => states.chances(&rows)[state],
                        _ => f64::NAN,
                    };
                    trained.iter().map(of).sum::<f64>() / trained.len() as f64
                })
            }
            "market_mean" => market(&|known| mean(known)),
            "market_sum" => market(&|known| known.iter().sum()),
            "market_max" => market(&|known| known.iter().copied().fold(f64::NAN, f64::max)),
            "market_min" => market(&|known| known.iter().copied().fold(f64::NAN, f64::min)),
            "market_count" => {
                across(&|_, values| vec![values.iter().filter(|(_, v)| !v.is_nan()).count() as f64])
            }
            "market_std" => market(&|known| deviation(known)),
            "market_quantile" => {
                let share = self.settings.number("share");
                market(&|known| quantile(known, share))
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
                        x.iter_mut().enumerate().for_each(|(i, x)| *x = value(i, c, 0));
                        let sum: f64 = forests.iter().map(|f| f.predict(&x)).sum();
                        vec![sum / forests.len() as f64]
                    })
                    .collect()
            }
            "linear" => {
                let models: Vec<_> = self.data.iter().map(|name| &model.data()[name]).collect();
                each(&|c, bar| {
                    let x: Vec<f64> = (0..self.inputs.len()).map(|i| value(i, c, bar)).collect();
                    let of = |data: &&Data| match data {
                        Data::Linear(linear) => linear.predict(&x),
                        _ => f64::NAN,
                    };
                    models.iter().map(of).sum::<f64>() / models.len() as f64
                })
            }
            "network" => {
                let of = |c, i, back| value(i, c, back);
                let here = |c| self.per == Per::Market || active[c];
                self.network(&model.runners()[&self.name], &of, &here)?
            }
            "custom" => {
                let (bars, count) =
                    (self.settings.whole("history").unwrap_or(1), self.inputs.len());
                let here = |c: usize| self.per == Per::Market || active[c];
                let mut values = Vec::with_capacity(columns * bars * count);
                for c in 0..columns {
                    for bar in (0..bars).rev() {
                        let of = |i| if here(c) { value(i, c, bar) } else { f64::NAN };
                        values.extend((0..count).map(of));
                    }
                }
                let mut sums = vec![0.0; columns];
                for name in &self.data {
                    let Data::Custom(code) = &model.data()[name] else { continue };
                    let out = code.run(&values, columns, count);
                    let out = out.map_err(|e| format!("layer {:?}: {name:?}: {e}", self.name))?;
                    sums.iter_mut().zip(out).for_each(|(sum, v)| *sum += v);
                }
                let of = |(c, sum): (usize, f64)| match sum / self.data.len() as f64 {
                    v if v.is_finite() && here(c) => vec![v],
                    _ => vec![f64::NAN],
                };
                sums.into_iter().enumerate().map(of).collect()
            }
            "long_short" => self.long_short(&taking_part(), active),
            "keep_top" => {
                let held = |s: usize| second(s, 0) != 0.0 && !second(s, 0).is_nan();
                let ranked = best_first(&taking_part());
                let limit = |input: usize, least: &str, s: usize| {
                    // A hair more, so that 0.29 of 100 symbols is 29 in spite of rounding.
                    let share = (ranked.len() as f64 * value(input, s, 0) + 1e-9).floor();
                    share.max(self.settings.whole(least).unwrap_or(0) as f64)
                };
                let mut out = vec![vec![0.0]; columns];
                for (place, s) in ranked.iter().enumerate() {
                    let place = place as f64 + 1.0;
                    let stays = held(*s) && place <= limit(3, "min_stay", *s);
                    out[*s][0] = f64::from(u8::from(stays || place <= limit(2, "min_enter", *s)));
                }
                out
            }
            "capped" => {
                let budget = if self.inputs.len() == 2 { second(0, 0) } else { 1.0 };
                let values = taking_part();
                let mut out = self.capped(&values, columns, budget);
                if let Some(most) = self.settings.maybe("group_cap") {
                    // A symbol without a label is a group of its own.
                    let mut labels: Vec<f64> = vec![];
                    let mut number = |s: usize| {
                        let label = value(all.len() - 1, s, 0);
                        labels.iter().position(|l| *l == label).unwrap_or_else(|| {
                            labels.push(label);
                            labels.len() - 1
                        })
                    };
                    let group: Vec<usize> = values.iter().map(|(s, _)| number(*s)).collect();
                    let mut w: Vec<f64> = values.iter().map(|(s, _)| out[*s][0]).collect();
                    construct::cap_groups(&mut w, &group, self.cap(&values), most);
                    values.iter().zip(w).for_each(|((s, _), w)| out[*s][0] = w);
                }
                out
            }
            "covariance" => {
                let (own, rows) = table();
                let decay = self.settings.maybe("decay").unwrap_or(1.0);
                let weights: Vec<f64> =
                    (0..rows.len()).rev().map(|age| decay.powi(age as i32)).collect();
                let shrink = match self.settings.maybe("shrink") {
                    Some(-1.0) => construct::Shrink::LedoitWolf,
                    share => construct::Shrink::Diagonal(share.unwrap_or(0.0)),
                };
                let mut found = construct::covariance(&rows, &weights, shrink);
                let n = own.len();
                if self.settings.maybe("unit").is_some() {
                    let spread: Vec<f64> = (0..n).map(|i| found[i * n + i].sqrt()).collect();
                    found
                        .iter_mut()
                        .enumerate()
                        .for_each(|(at, v)| *v /= spread[at / n] * spread[at % n]);
                }
                // One that never moves has no risk that means anything.
                let moves = |i: usize| found[i * n + i] > 0.0;
                let mut out = vec![vec![f64::NAN; columns]; columns];
                for i in (0..n).filter(|i| moves(*i)) {
                    for j in (0..n).filter(|j| moves(*j)) {
                        out[own[i]][own[j]] = found[i * n + j];
                    }
                }
                out
            }
            "factors" => {
                let (own, rows) = table();
                let count = self.settings.whole("count").expect("required");
                let skip = self.settings.whole("skip").unwrap_or(0);
                let mut out = vec![vec![f64::NAN; count]; columns];
                let found = construct::factors(&rows, skip, count);
                own.iter().zip(found).for_each(|(s, loadings)| out[*s] = loadings);
                out
            }
            "loadings" => {
                let all = |s| (0..self.inputs.len()).map(move |i| value(i, s, 0));
                let whole = |s| compared(s, 0) && all(s).all(|v| v.is_finite());
                let none = || vec![f64::NAN; self.inputs.len()];
                (0..columns).map(|s| if whole(s) { all(s).collect() } else { none() }).collect()
            }
            "without_factors" => {
                let own = here(&|s| named("values", s, 0.0).is_finite() && known_row("factors", s));
                let values: Vec<f64> = own.iter().map(|s| named("values", *s, 0.0)).collect();
                let left = construct::without_factors(&values, &factors_of(&own));
                give(&own, left, f64::NAN)
            }
            "portfolio_risk" => {
                let own = here(&|s| zero_if_missing(named("weights", s, 0.0)) != 0.0);
                let weights: Vec<f64> = own.iter().map(|s| named("weights", *s, 0.0)).collect();
                // NaN if anything held has no known risk: less would be a wrong answer.
                let variance = construct::variance(&risk_of(&own), &weights);
                // Rounding can bring it below 0. `max` alone would turn NaN into 0, no risk at all.
                vec![vec![if variance < 0.0 { 0.0 } else { variance.sqrt() }]]
            }
            "clusters" => {
                let own = here(&|s| known_row("risk", s));
                let nearest = self.settings.maybe("linkage").is_some();
                let corr = self.settings.number("corr");
                let found = construct::clusters(&risk_of(&own), own.len(), corr, nearest);
                give(&own, found.into_iter().map(|c| c as f64).collect(), f64::NAN)
            }
            "risk_parity" => {
                let budget = |s| named("budget", s, 1.0);
                let own =
                    here(&|s| known_row("risk", s) && budget(s).is_finite() && budget(s) > 0.0);
                let budget: Vec<f64> = own.iter().map(|s| budget(*s)).collect();
                give(&own, construct::risk_parity(&risk_of(&own), &budget), f64::NAN)
            }
            "hierarchical" => {
                let own = here(&|s| known_row("risk", s));
                give(&own, construct::hierarchical(&risk_of(&own), own.len()), f64::NAN)
            }
            "optimize" => {
                let whole = |s| {
                    let numbers = ["cap", "variance"];
                    numbers.iter().all(|name| named(name, s, 0.0).is_finite())
                        && named("variance", s, 0.0) >= 0.0
                        && known_row("risk", s)
                        && known_row("factors", s)
                };
                // Without a limit or an aversion that it was told to use, it holds nothing.
                let market = ["long", "short", "risk_aversion", "factor_aversion"];
                if market.iter().any(|name| !named(name, 0, 0.0).is_finite()) {
                    return Ok(vec![vec![0.0]; columns]);
                }
                let own = here(&whole);
                let each = |name: &str, or: f64| -> Vec<f64> {
                    own.iter().map(|s| zero_if_missing(named(name, *s, or))).collect()
                };
                // A symbol can be on a side for which it has a score.
                let shorts = if slot("short_score").is_some() { "short_score" } else { "score" };
                let limit = |name: &str, allowed: &str, score: &str| -> Vec<f64> {
                    let name = if slot(name).is_some() { name } else { "cap" };
                    let caps = each(name, 0.0).into_iter().zip(each(allowed, 1.0));
                    let caps = caps.map(|(cap, yes)| if yes != 0.0 { cap.max(0.0) } else { 0.0 });
                    let scored = own.iter().map(|s| named(score, *s, 0.0).is_finite());
                    caps.zip(scored).map(|(cap, yes)| if yes { cap } else { 0.0 }).collect()
                };
                let scaled = |name: &str| named(name, 0, 1.0).max(0.0);
                let risk = slot("risk").map(|_| {
                    let by = scaled("risk_aversion");
                    risk_of(&own).into_iter().map(|v| v * by).collect()
                });
                let factors = slot("factors").map(|_| {
                    let by = scaled("factor_aversion").sqrt();
                    let rows = factors_of(&own).into_iter();
                    rows.map(|row| row.into_iter().map(|v| v * by).collect()).collect()
                });
                let problem = construct::Problem {
                    score: each("score", 0.0),
                    short_score: each(shorts, 0.0),
                    variance: each("variance", 0.0),
                    cost: each("cost", 0.0).into_iter().map(|c| c.max(0.0)).collect(),
                    held: each("held", 0.0),
                    risk,
                    factors,
                    cap: limit("cap", "can_long", "score"),
                    short_cap: limit("short_cap", "can_short", shorts),
                    long: named("long", 0, 1.0),
                    short: named("short", 0, 0.0),
                };
                give(&own, problem.solve(), 0.0)
            }
            "weights" => (0..columns)
                .map(|s| vec![if compared(s, 0) { zero_if_missing(first(s, 0)) } else { 0.0 }])
                .collect(),
            "rebalance" => {
                let new = |s| zero_if_missing(first(s, 0));
                let old = |s| zero_if_missing(second(s, 0));
                let least = self.settings.number("least");
                let moved = |s| match new(s) == 0.0 {
                    true => old(s) != 0.0,
                    false => (new(s) - old(s)).abs() >= least,
                };
                let trade = (0..columns).any(moved);
                (0..columns).map(|s| vec![if trade { new(s) } else { old(s) }]).collect()
            }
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

    fn cap(&self, values: &[(usize, f64)]) -> f64 {
        let known = values.iter().filter(|(_, v)| !v.is_nan()).count();
        match known < self.settings.whole("min_symbols").unwrap_or(0) {
            true => 1.0 / known as f64,
            false => self.settings.number("cap"),
        }
    }

    /// Scales the values to add up to `budget`, holding back those that would pass the cap. Fewer
    /// symbols than `min_symbols` share the budget equally as their cap.
    fn capped(&self, values: &[(usize, f64)], symbols: usize, budget: f64) -> Values {
        let raw: Vec<_> =
            values.iter().filter(|(_, v)| !v.is_nan()).map(|(s, v)| (*s, v.max(0.0))).collect();
        let mut out = vec![vec![0.0]; symbols];
        let n = raw.len() as f64;
        let cap = self.cap(values);
        if raw.iter().all(|(_, v)| *v == 0.0) || budget.is_nan() || budget <= 0.0 {
            return out;
        }
        if n * cap <= budget {
            raw.iter().for_each(|(s, _)| out[*s][0] = cap);
            return out;
        }
        // From the largest down: cap it if its fair share of what is left is too much.
        let mut order = raw;
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut left = budget;
        let mut total: f64 = order.iter().map(|(_, v)| v).sum();
        let mut scale = 0.0;
        for (i, (_, v)) in order.iter().enumerate() {
            // Summed anew where it matters, so that rounding cannot build up.
            if i > 0 {
                total = order[i..].iter().map(|(_, v)| v).sum();
            }
            if total <= 0.0 {
                break;
            }
            scale = left / total;
            if v * scale <= cap {
                break;
            }
            left -= cap;
        }
        order.iter().for_each(|(s, v)| out[*s][0] = (v * scale).min(cap));
        out
    }

    fn long_short(&self, scores: &[(usize, f64)], active: &[bool]) -> Values {
        let nothing = |here: &bool| vec![if *here { 0.0 } else { f64::NAN }];
        let mut out: Values = active.iter().map(nothing).collect();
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

/// Of all there is, not of a sample.
fn deviation(values: &[f64]) -> f64 {
    let middle = mean(values);
    (values.iter().map(|v| (v - middle).powi(2)).sum::<f64>() / values.len() as f64).sqrt()
}

/// NaN if one of the two never changes.
fn correlation(pairs: &[(f64, f64)]) -> f64 {
    let n = pairs.len() as f64;
    let a = pairs.iter().map(|p| p.0).sum::<f64>() / n;
    let b = pairs.iter().map(|p| p.1).sum::<f64>() / n;
    let sum = |f: &dyn Fn(f64, f64) -> f64| pairs.iter().map(|p| f(p.0 - a, p.1 - b)).sum::<f64>();
    let spread = (sum(&|a, _| a * a) * sum(&|_, b| b * b)).sqrt();
    match sum(&|a, b| a * b) / spread {
        r if r.is_finite() => r.clamp(-1.0, 1.0),
        _ => f64::NAN,
    }
}

/// What is left of each value after the best line through all of them: an offset, and a slope for
/// each of the others. One that says nothing new gets no say.
fn unexplained(rows: &[(usize, f64, Vec<f64>)]) -> Vec<f64> {
    let centered = |values: Vec<f64>| -> Vec<f64> {
        let middle = mean(&values);
        values.iter().map(|v| v - middle).collect()
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let mut left = centered(rows.iter().map(|r| r.1).collect());
    let mut directions: Vec<Vec<f64>> = vec![];
    for i in 0..rows[0].2.len() {
        let mut x = centered(rows.iter().map(|r| r.2[i]).collect());
        let size = dot(&x, &x).sqrt();
        let largest = rows.iter().map(|r| r.2[i].abs()).fold(0.0, f64::max);
        // Twice, because once is not exact when the inputs are nearly the same.
        for _ in 0..2 {
            for d in &directions {
                let along = dot(&x, d);
                x.iter_mut().zip(d).for_each(|(x, d)| *x -= along * d);
            }
        }
        let new = dot(&x, &x).sqrt();
        let noise = 1e-12 * largest * (rows.len() as f64).sqrt();
        if new <= 1e-10 * size || new <= noise {
            continue;
        }
        x.iter_mut().for_each(|x| *x /= new);
        let along = dot(&left, &x);
        left.iter_mut().zip(&x).for_each(|(left, x)| *left -= along * x);
        directions.push(x);
    }
    left
}

fn zero_if_missing(value: f64) -> f64 {
    if value.is_nan() {
        0.0
    } else {
        value
    }
}

/// The value with this share of the others below it, between two values if need be.
fn quantile(values: &mut [f64], share: f64) -> f64 {
    let at = share * (values.len() - 1) as f64;
    let below = at as usize;
    let (_, low, higher) = values.select_nth_unstable_by(below, f64::total_cmp);
    let low = *low;
    let next = higher.iter().copied().fold(f64::INFINITY, f64::min);
    match at - below as f64 {
        0.0 => low,
        part => low + part * (next - low),
    }
}

/// The symbols that have a value, highest first. Equal ones keep the order of the universe.
fn best_first(values: &[(usize, f64)]) -> Vec<usize> {
    let mut known: Vec<_> = values.iter().filter(|(_, v)| !v.is_nan()).collect();
    known.sort_by(|a, b| b.1.partial_cmp(&a.1).expect("no NaN is left"));
    known.into_iter().map(|(symbol, _)| *symbol).collect()
}

/// Calls `f` with each symbol that has a value and its place from the bottom, counted from 0.
/// Equal values share the mean of their places.
fn places(values: &[(usize, f64)], mut f: impl FnMut(usize, f64, usize)) {
    let mut known: Vec<_> = values.iter().filter(|(_, v)| !v.is_nan()).collect();
    known.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut start = 0;
    for equal in known.chunk_by(|a, b| a.1 == b.1) {
        let place = start as f64 + (equal.len() as f64 - 1.0) / 2.0;
        equal.iter().for_each(|(symbol, _)| f(*symbol, place, known.len()));
        start += equal.len();
    }
}

/// Places are counted among all symbols that take part, with or without a value. A symbol on its
/// own is in the middle.
fn rank(values: &[(usize, f64)], symbols: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; symbols];
    if let [(symbol, _)] = values {
        out[*symbol] = 0.0;
        return out;
    }
    let steps = values.len() as f64 - 1.0;
    places(values, |symbol, place, _| out[symbol] = 2.0 * place / steps - 1.0);
    out
}

fn rank_share(values: &[(usize, f64)], symbols: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; symbols];
    places(values, |symbol, place, known| out[symbol] = (place + 1.0) / known as f64);
    out
}
