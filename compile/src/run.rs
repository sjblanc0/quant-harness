//! Runs a model: the newest data in, target weights out.
//!
//! A symbol's bars are those in which every field of the pipe is there; a minute without a trade
//! is simply not one of its bars. "Five bars back" counts those, as research code that drops empty
//! rows does. A symbol sits out if the newest row of a regular pipe is not one of its bars, unless
//! the pipe says `if_missing = "blank"`.

use std::collections::BTreeMap;

use crate::data::Data;
use crate::graph::{Input, Step};
use crate::layers::Takes;
use crate::memory::{Memory, Recalled, MEMORY};
use crate::network::Runner;
use crate::recipe::{Gaps, IfMissing, Per, Source};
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
            series.insert(name.as_str(), Series::new(feed, columns, limit, pipe.gaps));
        }
        if let Some(name) = feeds.keys().find(|name| !self.recipe().pipes.contains_key(*name)) {
            return Err(format!("there is no pipe {name:?}").into());
        }
        let recalled = memory.recall(self);
        let decisions = recalled.values().flatten().map(Vec::len).max().unwrap_or(1);
        let past = Feed { rows: decisions, fields: BTreeMap::new(), session: &[] };
        series.insert(MEMORY, Series::new(&past, 1, usize::MAX, Gaps::Keep));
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
        let newest = |values: &Values| values.iter().map(|v| v[0]).collect::<Vec<_>>();
        let layers: BTreeMap<_, _> =
            self.steps().iter().zip(&done).map(|(s, v)| (s.name.clone(), newest(v))).collect();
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
    fn new(feed: &'a Feed<'a>, columns: usize, limit: usize, gaps: Gaps) -> Self {
        let full = |row: usize, column: usize| {
            gaps == Gaps::Keep
                || feed.fields.values().all(|data| !data[row * columns + column].is_nan())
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
        let rows = self.pipe.as_ref().and_then(have).unwrap_or(1).clamp(1, self.rows);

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
                Input::Step(_) | Input::Memory(_) | Input::Group(_) => None,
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
        }
        let inputs: Vec<Known> = all
            .iter()
            .zip(&fields)
            .map(|(input, field)| match (input, field) {
                (Input::Step(step), _) => Known::ByBar(&done[*step]),
                (Input::Memory(name), _) => Known::ByBar(&memory[name]),
                (Input::Group(members), _) => Known::Always(members),
                (_, Some(values)) => Known::ByBar(values),
                _ => unreachable!("just made"),
            })
            .collect();
        let value = |input: usize, column: usize, bar: usize| -> f64 {
            let values = match inputs[input] {
                Known::ByBar(values) => values,
                Known::Always(values) => return values[column],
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
        // Offset and slope of the line through the bars where both inputs have a value.
        let line = |column: usize, bar: usize| -> Option<(f64, f64)> {
            let pairs: Vec<(f64, f64)> = (bar..bar + size())
                .take_while(|b| reaches(column, bar, *b))
                .map(|b| (first(column, b), second(column, b)))
                .filter(|(y, x)| !y.is_nan() && !x.is_nan())
                .collect();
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
        let across = |f: &dyn Fn(&BySymbol) -> Vec<f64>| -> Values {
            let mut out = vec![Vec::with_capacity(rows); columns];
            for bar in 0..rows {
                if columns == 1 {
                    out[0].push(f(&members(bar))[0]);
                    continue;
                }
                out.iter_mut().for_each(|column| column.push(f64::NAN));
                for group in groups(bar) {
                    let found = f(&group);
                    // One number for the whole group, or one for each symbol.
                    let of = |s: usize| if found.len() == 1 { found[0] } else { found[s] };
                    group.iter().for_each(|(s, _)| out[*s][bar] = of(*s));
                }
            }
            out
        };
        // One number for the market from the values there are.
        let market = |f: &dyn Fn(&mut Vec<f64>) -> f64| -> Values {
            across(&|values| {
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
            "rolling_beta" => each(&|c, bar| line(c, bar).map_or(f64::NAN, |(_, slope)| slope)),
            "rolling_residual" => each(&|c, bar| match line(c, bar) {
                Some((offset, slope)) => first(c, bar) - offset - slope * second(c, bar),
                None => f64::NAN,
            }),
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
            "rank" => across(&|values| rank(values, columns)),
            "rank_share" => across(&|values| rank_share(values, columns)),
            "place" => across(&|values| {
                let mut out = vec![f64::NAN; columns];
                for (place, symbol) in best_first(values).into_iter().enumerate() {
                    out[symbol] = place as f64 + 1.0;
                }
                out
            }),
            "market_mean" => market(&|known| mean(known)),
            "market_sum" => market(&|known| known.iter().sum()),
            "market_max" => market(&|known| known.iter().copied().fold(f64::NAN, f64::max)),
            "market_min" => market(&|known| known.iter().copied().fold(f64::NAN, f64::min)),
            "market_count" => {
                across(&|values| vec![values.iter().filter(|(_, v)| !v.is_nan()).count() as f64])
            }
            "market_std" => market(&|known| {
                let middle = mean(known);
                mean(&known.iter().map(|v| (v - middle).powi(2)).collect::<Vec<_>>()).sqrt()
            }),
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
                self.capped(&taking_part(), columns, budget)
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

    /// Scales the values to add up to `budget`, holding back those that would pass the cap. Fewer
    /// symbols than `min_symbols` share the budget equally as their cap.
    fn capped(&self, values: &[(usize, f64)], symbols: usize, budget: f64) -> Values {
        let raw: Vec<_> =
            values.iter().filter(|(_, v)| !v.is_nan()).map(|(s, v)| (*s, v.max(0.0))).collect();
        let mut out = vec![vec![0.0]; symbols];
        let n = raw.len() as f64;
        let few = raw.len() < self.settings.whole("min_symbols").unwrap_or(0);
        let cap = if few { 1.0 / n } else { self.settings.number("cap") };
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
