//! Building portfolios: risk, factors, clusters, and the best weights under limits.
//!
//! Everything here works on the symbols that take part, numbered from 0, without missing values.

use crate::matrix::{cholesky, solve};

// Risk ------------------------------------------------------------------------------------------

/// How far a covariance is drawn towards a simpler one, which is less certain of itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shrink {
    /// This share of the way to one without correlations.
    Diagonal(f64),
    /// As far as Ledoit and Wolf work out, to one with equal variances and no correlations.
    LedoitWolf,
}

/// Every column without its mean. A missing value counts as the mean.
fn centered(rows: &[Vec<f64>], weights: &[f64]) -> Vec<Vec<f64>> {
    let n = rows.first().map_or(0, Vec::len);
    let (mut sum, mut total) = (vec![0.0; n], vec![0.0; n]);
    for (row, w) in rows.iter().zip(weights) {
        for (i, v) in row.iter().enumerate().filter(|(_, v)| !v.is_nan()) {
            sum[i] += w * v;
            total[i] += w;
        }
    }
    let away = |(i, v): (usize, &f64)| if v.is_nan() { 0.0 } else { v - sum[i] / total[i] };
    rows.iter().map(|r| r.iter().enumerate().map(away).collect()).collect()
}

/// The covariance of the columns of `rows`. The weights of the rows count relative to their sum.
pub fn covariance(rows: &[Vec<f64>], weights: &[f64], shrink: Shrink) -> Vec<f64> {
    let n = rows.first().map_or(0, Vec::len);
    let total: f64 = weights.iter().sum();
    let centered = centered(rows, weights);
    let mut out = vec![0.0; n * n];
    for (row, w) in centered.iter().zip(weights) {
        for i in 0..n {
            let scaled = w / total * row[i];
            let line = &mut out[i * n..i * n + i + 1];
            line.iter_mut().zip(row).for_each(|(o, v)| *o += scaled * v);
        }
    }
    for i in 0..n {
        (0..i).for_each(|j| out[j * n + i] = out[i * n + j]);
    }
    match shrink {
        Shrink::Diagonal(share) => {
            for i in 0..n {
                (0..n).filter(|j| *j != i).for_each(|j| out[i * n + j] *= 1.0 - share);
            }
        }
        Shrink::LedoitWolf if n > 1 => {
            let (size, count) = (n as f64, rows.len() as f64);
            let mean = (0..n).map(|i| out[i * n + i]).sum::<f64>() / size;
            let squares: f64 = out.iter().map(|v| v * v).sum();
            let distance = (squares - size * mean * mean) / size;
            // How much the rows disagree with their own average.
            let fourth: f64 =
                centered.iter().map(|r| r.iter().map(|v| v * v).sum::<f64>().powi(2)).sum();
            let doubt = (fourth / count - squares) / (size * count);
            let share = if distance > 0.0 { (doubt / distance).clamp(0.0, 1.0) } else { 0.0 };
            out.iter_mut().for_each(|v| *v *= 1.0 - share);
            (0..n).for_each(|i| out[i * n + i] += share * mean);
        }
        Shrink::LedoitWolf => {}
    }
    out
}

/// Variance of a portfolio.
pub fn variance(risk: &[f64], weights: &[f64]) -> f64 {
    let n = weights.len();
    let row =
        |i: usize| -> f64 { risk[i * n..][..n].iter().zip(weights).map(|(r, w)| r * w).sum() };
    (0..n).map(|i| weights[i] * row(i)).sum()
}

// Factors ---------------------------------------------------------------------------------------

/// Eigenvalues of a symmetric matrix, largest first, each with its vector. Jacobi's method.
fn eigen(mut a: Vec<f64>, n: usize) -> Vec<(f64, Vec<f64>)> {
    let mut v = vec![0.0; n * n]; // one vector per row
    (0..n).for_each(|i| v[i * n + i] = 1.0);
    let size: f64 = a.iter().map(|x| x * x).sum();
    for _ in 0..60 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .map(|(i, j)| a[i * n + j].powi(2))
            .sum();
        if off <= 1e-28 * size {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() <= f64::MIN_POSITIVE {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let sign = if theta < 0.0 { -1.0 } else { 1.0 };
                let t = sign / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (x, y) = (a[k * n + p], a[k * n + q]);
                    (a[k * n + p], a[k * n + q]) = (c * x - s * y, s * x + c * y);
                }
                let turn = |m: &mut [f64]| {
                    let (upper, lower) = m.split_at_mut(q * n);
                    for (x, y) in upper[p * n..][..n].iter_mut().zip(&mut lower[..n]) {
                        (*x, *y) = (c * *x - s * *y, s * *x + c * *y);
                    }
                };
                turn(&mut a);
                turn(&mut v);
            }
        }
    }
    let mut found: Vec<_> = (0..n).map(|i| (a[i * n + i], v[i * n..][..n].to_vec())).collect();
    found.sort_by(|x, y| y.0.total_cmp(&x.0));
    found
}

/// The first principal components of the columns of `rows`, after `skip` of them: for each column,
/// its loading on every one. Loadings are scaled so that their squares average 1, as betas do.
/// The loadings of a component add up to more than 0.
pub fn factors(rows: &[Vec<f64>], skip: usize, count: usize) -> Vec<Vec<f64>> {
    let (t, n) = (rows.len(), rows.first().map_or(0, Vec::len));
    let mut scaled = centered(rows, &vec![1.0; t]);
    for i in 0..n {
        let known = rows.iter().filter(|r| !r[i].is_nan()).count() as f64;
        let spread = (scaled.iter().map(|r| r[i] * r[i]).sum::<f64>() / known).sqrt();
        let scale = if spread > 1e-12 { 1.0 / spread } else { 0.0 };
        scaled.iter_mut().for_each(|r| r[i] *= scale);
    }
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    // Rows by rows or columns by columns, whichever is smaller: both have the same components.
    let mut parts: Vec<Vec<f64>> = if t <= n {
        let square =
            scaled.iter().flat_map(|a| scaled.iter().map(|b| dot(a, b)).collect::<Vec<_>>());
        let found = eigen(square.collect(), t);
        let across =
            |u: &Vec<f64>| (0..n).map(|i| (0..t).map(|d| u[d] * scaled[d][i]).sum()).collect();
        found.iter().map(|(size, u)| if *size > 1e-9 { across(u) } else { vec![0.0; n] }).collect()
    } else {
        let mut square = vec![0.0; n * n];
        for row in &scaled {
            for i in 0..n {
                (0..n).for_each(|j| square[i * n + j] += row[i] * row[j]);
            }
        }
        let keep = |(size, v): (f64, Vec<f64>)| if size > 1e-9 { v } else { vec![0.0; n] };
        eigen(square, n).into_iter().map(keep).collect()
    };
    for part in &mut parts {
        let size = (dot(part, part) / n as f64).sqrt();
        let sign = if part.iter().sum::<f64>() < 0.0 { -1.0 } else { 1.0 };
        if size > 0.0 {
            part.iter_mut().for_each(|v| *v *= sign / size);
        }
    }
    let none = vec![0.0; n];
    let part = |k: usize| parts.get(k).unwrap_or(&none);
    (0..n).map(|i| (skip..skip + count).map(|k| part(k)[i]).collect()).collect()
}

/// What is left of the values once the factors explain all they can.
pub fn without_factors(values: &[f64], loadings: &[Vec<f64>]) -> Vec<f64> {
    let k = loadings.first().map_or(0, Vec::len);
    let mut square = vec![0.0; k * k];
    let mut known = vec![0.0; k];
    for (v, row) in values.iter().zip(loadings) {
        for i in 0..k {
            known[i] += row[i] * v;
            (0..k).for_each(|j| square[i * k + j] += row[i] * row[j]);
        }
    }
    // A factor that is not there, all zeros, must not stop the others.
    let largest = (0..k).map(|i| square[i * k + i]).fold(0.0, f64::max);
    (0..k).for_each(|i| square[i * k + i] += 1e-12 * largest + f64::MIN_POSITIVE);
    let Some(l) = cholesky(&square, k) else { return values.to_vec() };
    let slopes = solve(&l, &known);
    let explained = |row: &Vec<f64>| row.iter().zip(&slopes).map(|(a, b)| a * b).sum::<f64>();
    values.iter().zip(loadings).map(|(v, row)| v - explained(row)).collect()
}

// Clusters --------------------------------------------------------------------------------------

/// Two clusters that became one. Clusters below n are the symbols, later ones earlier joins.
struct Join {
    left: usize,
    right: usize,
    distance: f64,
}

/// Distance between symbols from their correlation: 0 if they move as one, 2 if opposite.
fn distances(risk: &[f64], n: usize) -> Vec<f64> {
    let deviation: Vec<f64> = (0..n).map(|i| risk[i * n + i].max(1e-300).sqrt()).collect();
    let between = |i: usize, j: usize| {
        let corr = (risk[i * n + j] / (deviation[i] * deviation[j])).clamp(-1.0, 1.0);
        (2.0 * (1.0 - corr)).max(0.0).sqrt()
    };
    (0..n * n).map(|at| if at / n == at % n { 0.0 } else { between(at / n, at % n) }).collect()
}

/// Joins the two nearest clusters again and again. The distance of two clusters is the average
/// over their symbols, or that of the nearest ones.
fn join(mut distance: Vec<f64>, n: usize, nearest: bool) -> Vec<Join> {
    let mut size = vec![1.0; n];
    let mut name: Vec<usize> = (0..n).collect(); // by place in the matrix
    let mut there: Vec<usize> = (0..n).collect();
    let mut joins = vec![];
    // The nearest later cluster of each, so that not every pair has to be looked at every time.
    let closest = |distance: &[f64], there: &[usize], i: usize| {
        let later = there.iter().filter(|j| **j > i).map(|j| (distance[i * n + j], *j));
        later.min_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or((f64::INFINITY, i))
    };
    let mut near: Vec<(f64, usize)> = (0..n).map(|i| closest(&distance, &there, i)).collect();
    while there.len() > 1 {
        let of = |i: &&usize| near[**i].0;
        let a = *there.iter().min_by(|x, y| of(x).total_cmp(&of(y))).expect("two are left");
        let (between, b) = near[a];
        joins.push(Join { left: name[a], right: name[b], distance: between });
        there.retain(|i| *i != b);
        for &i in there.iter().filter(|i| **i != a) {
            let (x, y) = (distance[a * n + i], distance[b * n + i]);
            let new = match nearest {
                true => x.min(y),
                false => (size[a] * x + size[b] * y) / (size[a] + size[b]),
            };
            (distance[a * n + i], distance[i * n + a]) = (new, new);
        }
        size[a] += size[b];
        name[a] = n + joins.len() - 1;
        for &i in &there {
            if i == a || near[i].1 == a || near[i].1 == b {
                near[i] = closest(&distance, &there, i);
            } else if i < a && distance[i * n + a] < near[i].0 {
                near[i] = (distance[i * n + a], a);
            }
        }
    }
    joins
}

/// For each symbol the number of its cluster, counted from 0 in the order of the symbols. Clusters
/// join while their correlation is at least `corr`.
pub fn clusters(risk: &[f64], n: usize, corr: f64, nearest: bool) -> Vec<usize> {
    let limit = (2.0 * (1.0 - corr)).sqrt();
    let mut cluster: Vec<usize> = (0..n).collect();
    for (i, join) in join(distances(risk, n), n, nearest).iter().enumerate() {
        if join.distance <= limit {
            let both = [join.left, join.right];
            cluster.iter_mut().filter(|c| both.contains(c)).for_each(|c| *c = n + i);
        }
    }
    let mut seen: Vec<usize> = vec![];
    let mut number = |c: usize| match seen.iter().position(|s| *s == c) {
        Some(at) => at,
        None => {
            seen.push(c);
            seen.len() - 1
        }
    };
    cluster.into_iter().map(&mut number).collect()
}

/// Hierarchical risk parity: divide the money between the two halves of each cluster, less to the
/// one with more variance, down to single symbols. The weights add up to 1.
pub fn hierarchical(risk: &[f64], n: usize) -> Vec<f64> {
    let joins = join(distances(risk, n), n, true);
    let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    for join in &joins {
        members.push([&members[join.left][..], &members[join.right][..]].concat());
    }
    // Variance of a cluster in which each symbol weighs one over its own.
    let within = |own: &[usize]| {
        let inverse: Vec<f64> = own.iter().map(|i| 1.0 / risk[i * n + i].max(1e-300)).collect();
        let total: f64 = inverse.iter().sum();
        let row =
            |i: &usize| own.iter().zip(&inverse).map(|(j, w)| risk[i * n + j] * w).sum::<f64>();
        own.iter().zip(&inverse).map(|(i, w)| w * row(i)).sum::<f64>() / (total * total)
    };
    let mut share = vec![1.0; members.len()];
    for (i, join) in joins.iter().enumerate().rev() {
        let (left, right) = (within(&members[join.left]), within(&members[join.right]));
        let part = 1.0 - left / (left + right).max(1e-300);
        share[join.left] = share[n + i] * part;
        share[join.right] = share[n + i] * (1.0 - part);
    }
    share.truncate(n);
    share
}

/// Weights with which each symbol adds its part of the budget to the variance. They add up to 1.
pub fn risk_parity(risk: &[f64], budget: &[f64]) -> Vec<f64> {
    let n = budget.len();
    let total: f64 = budget.iter().sum();
    // The minimum of w'Rw / 2 - sum of budget * log(w), which is convex, by Newton's method.
    let budget: Vec<f64> = budget.iter().map(|b| b / total).collect();
    let times = |w: &[f64]| -> Vec<f64> {
        let rows = risk.chunks_exact(n.max(1));
        rows.map(|row| row.iter().zip(w).map(|(r, w)| r * w).sum()).collect()
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let height = |w: &[f64], slope: &[f64]| {
        0.5 * dot(w, slope) - w.iter().zip(&budget).map(|(w, b)| b * w.ln()).sum::<f64>()
    };
    let mut w: Vec<f64> = (0..n).map(|i| (budget[i] / risk[i * n + i]).sqrt()).collect();
    let mut slope = times(&w);
    for _ in 0..100 {
        // Each symbol's part of the risk is right when it is its budget.
        let off = |i: usize| (w[i] * slope[i] / budget[i] - 1.0).abs();
        if (0..n).all(|i| off(i) < 1e-10) {
            break;
        }
        let mut curve = risk.to_vec();
        (0..n).for_each(|i| curve[i * n + i] += budget[i] / (w[i] * w[i]));
        let down: Vec<f64> = (0..n).map(|i| budget[i] / w[i] - slope[i]).collect();
        let Some(l) = cholesky(&curve, n) else { break };
        let step = solve(&l, &down);
        let gain = dot(&step, &down);
        // The whole step, unless that goes below 0 or does not help enough.
        let before = height(&w, &slope);
        let mut size = 1.0;
        loop {
            let new: Vec<f64> = w.iter().zip(&step).map(|(w, s)| w + size * s).collect();
            if new.iter().all(|v| *v > 0.0) {
                let there = times(&new);
                // Close to the end the gain is lost in rounding, and the whole step is right.
                let enough = before - 0.1 * size * gain + 1e-14 * before.abs();
                if height(&new, &there) <= enough {
                    (w, slope) = (new, there);
                    break;
                }
            }
            size *= 0.5;
            if size < 1e-12 {
                break;
            }
        }
        if size < 1e-12 {
            break;
        }
    }
    let sum: f64 = w.iter().sum();
    w.iter().map(|v| v / sum).collect()
}

/// Holds back groups above `most`, and gives what they lose to the others in proportion, none of
/// them above `cap`. What nobody has room for stays in cash, unless `most` is so low that equal
/// groups could not hold the total: then each may have its equal part.
pub fn cap_groups(w: &mut [f64], group: &[usize], cap: f64, most: f64) {
    let total: f64 = w.iter().sum();
    let count = group.iter().max().map_or(0, |g| g + 1);
    let sums = |w: &[f64]| {
        let mut sums = vec![0.0; count];
        group.iter().zip(w).for_each(|(g, w)| sums[*g] += w);
        sums
    };
    let held = sums(w).iter().filter(|s| **s > 0.0).count();
    let most = most.max(total / held.max(1) as f64);
    let mut full = vec![false; count];
    loop {
        let now = sums(w);
        let over: Vec<usize> = (0..count).filter(|g| now[*g] > most * (1.0 + 1e-12)).collect();
        if over.is_empty() {
            return;
        }
        for (g, w) in group.iter().zip(&mut *w).filter(|(g, _)| over.contains(g)) {
            *w *= most / now[*g];
        }
        over.iter().for_each(|g| full[*g] = true);
        // Filling up can bring a symbol to its cap, and then the rest goes to those still free.
        for _ in 0..=w.len() {
            let left = total - w.iter().sum::<f64>();
            let free = |i: &usize| !full[group[*i]] && w[*i] > 0.0 && w[*i] < cap;
            let free: Vec<usize> = (0..w.len()).filter(free).collect();
            let base: f64 = free.iter().map(|i| w[*i]).sum();
            if left <= 1e-12 || free.is_empty() {
                break;
            }
            free.iter().for_each(|i| w[*i] = (w[*i] * (1.0 + left / base)).min(cap));
        }
    }
}

// The best weights ------------------------------------------------------------------------------

/// Maximize
///
/// ```text
/// score . long - short_score . short - w' risk w / 2 - |factors' w|^2 / 2
///     - sum of variance * w^2 / 2 - sum of cost * |w - held|
/// ```
///
/// where the long weights add up to `long`, the short ones to `short`, and none passes its cap.
/// The totals are targets: if the caps do not allow them, the rest stays in cash.
pub struct Problem {
    pub score: Vec<f64>,
    /// The same for being short: the lower, the better.
    pub short_score: Vec<f64>,
    pub variance: Vec<f64>,
    pub cost: Vec<f64>,
    pub held: Vec<f64>,
    /// Symbols by symbols.
    pub risk: Option<Vec<f64>>,
    /// For each symbol, its loadings.
    pub factors: Option<Vec<Vec<f64>>>,
    pub cap: Vec<f64>,
    pub short_cap: Vec<f64>,
    pub long: f64,
    pub short: f64,
}

/// One side of a problem: its best weights for scores and penalties.
type Side<'a> = dyn Fn(&[f64], &[f64]) -> Vec<f64> + 'a;

/// The least of g w^2 / 2 - a w + cost |w - held| with 0 <= w <= cap and a sum of `total`.
fn side(a: &[f64], g: &[f64], cost: &[f64], held: &[f64], cap: &[f64], total: f64) -> Vec<f64> {
    let n = a.len();
    if total <= 0.0 || n == 0 {
        return vec![0.0; n];
    }
    // For a given price of money, every weight has a simple answer.
    let at = |price: f64| -> Vec<f64> {
        let one = |i: usize| {
            let push = a[i] - price - g[i] * held[i];
            // What is held sits exactly on the edge, where rounding must not make it move.
            let w = if push.abs() <= cost[i] + 1e-12 {
                held[i]
            } else {
                (a[i] - price - push.signum() * cost[i]) / g[i]
            };
            w.clamp(0.0, cap[i])
        };
        (0..n).map(one).collect()
    };
    let largest = |f: &dyn Fn(usize) -> f64| (0..n).map(f).fold(f64::NEG_INFINITY, f64::max);
    let mut high = largest(&|i| a[i] + cost[i]) + 1e-6;
    let mut low = -largest(&|i| cost[i] - a[i] + g[i] * cap[i]) - 1.0;
    let most = at(low);
    if most.iter().sum::<f64>() < total {
        return most;
    }
    for _ in 0..100 {
        let middle = 0.5 * (low + high);
        if at(middle).iter().sum::<f64>() < total {
            high = middle;
        } else {
            low = middle;
        }
    }
    at(0.5 * (low + high))
}

enum Solver {
    Dense(Vec<f64>),
    /// Few factors: the diagonal, and a small matrix instead of a large one.
    Thin(Vec<f64>, Vec<f64>),
}

impl Problem {
    /// The weights, short ones below 0. A symbol that would be best on both sides goes where it
    /// is the larger part of the total, and then the best weights are found again.
    pub fn solve(&self) -> Vec<f64> {
        let (mut cap, mut short_cap) = (self.cap.clone(), self.short_cap.clone());
        loop {
            let (long, short) = self.sides(&cap, &short_cap);
            let both = |i: &usize| long[*i] > 0.0 && short[*i] > 0.0;
            let both: Vec<usize> = (0..long.len()).filter(both).collect();
            if both.is_empty() {
                return long.iter().zip(&short).map(|(l, s)| l - s).collect();
            }
            // Each of them loses a side for good, so this ends.
            for i in both {
                let longer = long[i] * self.short >= short[i] * self.long;
                *(if longer { &mut short_cap[i] } else { &mut cap[i] }) = 0.0;
            }
        }
    }

    /// The best weights of both sides, where a symbol may be on both.
    fn sides(&self, cap: &[f64], short_cap: &[f64]) -> (Vec<f64>, Vec<f64>) {
        // On its own, a symbol needs some reason not to take everything.
        let g: Vec<f64> = self.variance.iter().map(|v| v.max(1e-9)).collect();
        let away: Vec<f64> = self.short_score.iter().map(|s| -s).collect();
        let part = |sign: f64, cap: &[f64]| -> Vec<f64> {
            self.held.iter().zip(cap).map(|(h, c)| (sign * h).clamp(0.0, *c)).collect()
        };
        let (held_l, held_s) = (part(1.0, cap), part(-1.0, short_cap));
        let long = |a: &[f64], g: &[f64]| side(a, g, &self.cost, &held_l, cap, self.long);
        let short = |a: &[f64], g: &[f64]| side(a, g, &self.cost, &held_s, short_cap, self.short);
        let start = (long(&self.score, &g), short(&away, &g));
        if (self.risk.is_some() || self.factors.is_some()) && !g.is_empty() {
            return self.together(start, &long, &short);
        }
        start
    }

    /// Risk ties the symbols together. The method of multipliers (ADMM) goes back and forth
    /// between the risk, a system of equations, and the limits, where `side` is exact.
    fn together(
        &self,
        start: (Vec<f64>, Vec<f64>),
        long: &Side,
        short: &Side,
    ) -> (Vec<f64>, Vec<f64>) {
        let g = &self.variance;
        let n = g.len();
        let own = |i: usize| {
            let risk = self.risk.as_ref().map_or(0.0, |r| r[i * n + i]);
            let factors = self.factors.as_ref().map_or(0.0, |f| f[i].iter().map(|v| v * v).sum());
            g[i] + risk + factors
        };
        let mut sizes: Vec<f64> = (0..n).map(own).collect();
        sizes.sort_by(f64::total_cmp);
        let mut rho = sizes[n / 2].max(1e-9);
        let mut solver = self.prepare(g, rho);
        let (mut zl, mut zs) = start;
        let (mut ul, mut us) = (vec![0.0; n], vec![0.0; n]);
        for round in 1..=3000 {
            // With t = l - s the two halves separate: one is trivial, and the other has size n.
            let b = |i: usize| self.score[i] + rho * (zl[i] - ul[i]);
            let c = |i: usize| -self.short_score[i] + rho * (zs[i] - us[i]);
            let difference: Vec<f64> = (0..n).map(|i| b(i) - c(i)).collect();
            let t = self.divide(&solver, &difference);
            let sum: Vec<f64> = (0..n).map(|i| (b(i) + c(i)) / (g[i] + rho)).collect();
            let xl: Vec<f64> = (0..n).map(|i| 0.5 * (sum[i] + t[i])).collect();
            let xs: Vec<f64> = (0..n).map(|i| 0.5 * (sum[i] - t[i])).collect();

            let same = vec![rho; n];
            // `side` takes g w^2 / 2 - a w, which is rho |w - (x + u)|^2 / 2 for a = rho (x + u).
            let towards = |x: &[f64], u: &[f64]| -> Vec<f64> {
                x.iter().zip(u).map(|(x, u)| rho * (x + u)).collect()
            };
            let (nl, ns) = (long(&towards(&xl, &ul), &same), short(&towards(&xs, &us), &same));
            let furthest = |a: &[f64], b: &[f64]| {
                a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
            };
            let apart = furthest(&xl, &nl).max(furthest(&xs, &ns));
            let moved = furthest(&nl, &zl).max(furthest(&ns, &zs));
            ul.iter_mut().zip(xl.iter().zip(&nl)).for_each(|(u, (x, z))| *u += x - z);
            us.iter_mut().zip(xs.iter().zip(&ns)).for_each(|(u, (x, z))| *u += x - z);
            (zl, zs) = (nl, ns);
            if apart < 1e-11 && moved < 1e-11 {
                break;
            }
            // If one of the two lags far behind, weigh it more.
            if round % 40 == 0
                && round <= 1000
                && !(0.1..=10.0).contains(&(apart / moved.max(1e-300)))
            {
                let change = if apart > moved { 3.0 } else { 1.0 / 3.0 };
                rho *= change;
                ul.iter_mut().chain(&mut us).for_each(|u| *u /= change);
                solver = self.prepare(g, rho);
            }
        }
        (zl, zs)
    }

    /// Prepares dividing by 2 (risk + factors factors') + g + rho.
    fn prepare(&self, g: &[f64], rho: f64) -> Solver {
        let n = g.len();
        if let (None, Some(f)) = (&self.risk, &self.factors) {
            let diagonal: Vec<f64> = g.iter().map(|g| g + rho).collect();
            let k = f[0].len();
            let mut small = vec![0.0; k * k];
            for (row, d) in f.iter().zip(&diagonal) {
                for i in 0..k {
                    (0..k).for_each(|j| small[i * k + j] += row[i] * row[j] / d);
                }
            }
            (0..k).for_each(|i| small[i * k + i] += 0.5);
            let l = cholesky(&small, k).expect("a half on the diagonal keeps it positive");
            return Solver::Thin(diagonal, l);
        }
        let mut whole = self.risk.clone().expect("one of the two is there");
        if let Some(f) = &self.factors {
            for i in 0..n {
                for j in 0..n {
                    whole[i * n + j] += f[i].iter().zip(&f[j]).map(|(a, b)| a * b).sum::<f64>();
                }
            }
        }
        whole.iter_mut().for_each(|v| *v *= 2.0);
        (0..n).for_each(|i| whole[i * n + i] += g[i] + rho);
        // A covariance plus something on its diagonal is positive, but for rounding.
        let mut more = 1e-12 * rho;
        loop {
            if let Some(l) = cholesky(&whole, n) {
                return Solver::Dense(l);
            }
            (0..n).for_each(|i| whole[i * n + i] += more);
            more *= 10.0;
        }
    }

    fn divide(&self, solver: &Solver, b: &[f64]) -> Vec<f64> {
        match solver {
            Solver::Dense(l) => solve(l, b),
            Solver::Thin(diagonal, l) => {
                let f = self.factors.as_ref().expect("prepared with them");
                let direct: Vec<f64> = b.iter().zip(diagonal).map(|(b, d)| b / d).collect();
                let mut along = vec![0.0; f[0].len()];
                for (row, v) in f.iter().zip(&direct) {
                    along.iter_mut().zip(row).for_each(|(a, f)| *a += f * v);
                }
                let along = solve(l, &along);
                let taken =
                    |row: &Vec<f64>| row.iter().zip(&along).map(|(f, a)| f * a).sum::<f64>();
                let rest = f.iter().zip(diagonal).map(|(row, d)| taken(row) / d);
                direct.iter().zip(rest).map(|(v, r)| v - r).collect()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(found: &[f64], wanted: &[f64], within: f64) {
        let close = found.iter().zip(wanted).all(|(a, b)| (a - b).abs() <= within);
        assert!(found.len() == wanted.len() && close, "{found:?}, not {wanted:?}");
    }

    const ROWS: [[f64; 2]; 3] = [[1.0, 2.0], [2.0, 6.0], [3.0, 4.0]];

    fn rows<const N: usize>(rows: &[[f64; N]]) -> Vec<Vec<f64>> {
        rows.iter().map(|r| r.to_vec()).collect()
    }

    #[test]
    fn covariance_shrinks_correlations_and_not_variances() {
        let of = |share| covariance(&rows(&ROWS), &[1.0; 3], Shrink::Diagonal(share));
        near(&of(0.0), &[2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 8.0 / 3.0], 1e-15);
        near(&of(0.5), &[2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 8.0 / 3.0], 1e-15);
        near(&of(1.0), &[2.0 / 3.0, 0.0, 0.0, 8.0 / 3.0], 1e-15);
    }

    #[test]
    fn weights_of_rows_are_relative() {
        let of = |w: [f64; 3]| covariance(&rows(&ROWS), &w, Shrink::Diagonal(0.0));
        near(&of([1.0, 2.0, 3.0]), &of([10.0, 20.0, 30.0]), 1e-14);
        // A row without weight might as well not be there.
        let two = covariance(&rows(&ROWS[1..]), &[1.0; 2], Shrink::Diagonal(0.0));
        near(&of([0.0, 1.0, 1.0]), &two, 1e-15);
    }

    #[test]
    fn a_missing_return_counts_as_the_mean() {
        let found = covariance(&rows(&[[1.0], [f64::NAN], [3.0]]), &[1.0; 3], Shrink::LedoitWolf);
        near(&found, &[2.0 / 3.0], 1e-15);
    }

    #[test]
    fn ledoit_wolf_goes_towards_equal_variances() {
        let given = rows(&[[1.0, 2.0], [2.0, 6.0], [3.0, 4.0], [0.0, 9.0], [4.0, -1.0]]);
        let plain = covariance(&given, &[1.0; 5], Shrink::Diagonal(0.0));
        let found = covariance(&given, &[1.0; 5], Shrink::LedoitWolf);
        let share = 1.0 - found[1] / plain[1];
        assert!((0.0..=1.0).contains(&share) && share > 0.0, "{share}");
        let mean = (plain[0] + plain[3]) / 2.0;
        near(&[found[0], found[3]], &[0, 3].map(|i| plain[i] + share * (mean - plain[i])), 1e-12);
        assert_eq!(found[1], found[2]);
    }

    #[test]
    fn variance_of_a_portfolio() {
        let risk = [4.0, 1.0, 1.0, 9.0];
        near(&[variance(&risk, &[0.5, 0.5]), variance(&risk, &[1.0, -1.0])], &[3.75, 11.0], 1e-15);
        assert_eq!(variance(&[], &[]), 0.0);
    }

    #[test]
    fn eigenvalues_come_largest_first_with_their_vectors() {
        let matrix = vec![4.0, 1.0, 0.5, 1.0, 3.0, -1.0, 0.5, -1.0, 2.0];
        let found = eigen(matrix.clone(), 3);
        assert!(found.is_sorted_by(|a, b| a.0 >= b.0));
        near(&[found.iter().map(|(size, _)| size).sum()], &[9.0], 1e-12); // the trace
        for (size, v) in &found {
            let times: Vec<f64> =
                (0..3).map(|i| (0..3).map(|j| matrix[i * 3 + j] * v[j]).sum()).collect();
            near(&times, &v.iter().map(|x| x * size).collect::<Vec<_>>(), 1e-12);
            near(&[v.iter().map(|x| x * x).sum()], &[1.0], 1e-12);
        }
    }

    #[test]
    fn one_common_factor_is_found_from_few_and_from_many_rows() {
        let day = |x: f64| [x, 5.0 * x, -x]; // the size of the moves does not matter
        let few = rows(&[1.0, -2.0].map(day));
        let many = rows(&[1.0, -2.0, 0.5, 3.0, -1.0].map(day));
        for given in [few, many] {
            near(&factors(&given, 0, 1).concat(), &[1.0, 1.0, -1.0], 1e-7);
            near(&factors(&given, 1, 2).concat(), &[0.0; 6], 1e-7); // there is no second one
        }
    }

    #[test]
    fn what_never_moves_has_no_loading() {
        let given = rows(&[[1.0, 7.0], [2.0, 7.0], [0.0, 7.0]]);
        near(&factors(&given, 0, 1).concat(), &[2f64.sqrt(), 0.0], 1e-12);
    }

    #[test]
    fn what_is_left_has_nothing_of_the_factors() {
        let loadings = rows(&[[1.0, 0.0], [1.0, 1.0], [-1.0, 2.0], [0.5, -1.0]]);
        let explained: Vec<f64> = loadings.iter().map(|r| 3.0 * r[0] - 2.0 * r[1]).collect();
        near(&without_factors(&explained, &loadings), &[0.0; 4], 1e-10);
        let left = without_factors(&[1.0, -2.0, 0.3, 4.0], &loadings);
        let along = |k: usize| left.iter().zip(&loadings).map(|(v, row)| v * row[k]).sum::<f64>();
        near(&[along(0), along(1)], &[0.0; 2], 1e-10);
        // A factor that is not there takes nothing away.
        near(&without_factors(&[1.0, 2.0], &rows(&[[0.0], [0.0]])), &[1.0, 2.0], 0.0);
    }

    /// Correlations of the first with the second, the second with the third, the first with the
    /// third.
    fn three(a: f64, b: f64, c: f64) -> Vec<f64> {
        vec![1.0, a, c, a, 1.0, b, c, b, 1.0]
    }

    #[test]
    fn clusters_join_what_moves_together() {
        let risk = three(0.9, 0.0, 0.0);
        assert_eq!(clusters(&risk, 3, 0.5, true), [0, 0, 1]);
        assert_eq!(clusters(&risk, 3, 0.95, true), [0, 1, 2]);
        assert_eq!(clusters(&risk, 3, -1.0, true), [0, 0, 0]);
        // Numbers follow the order of the symbols, not of the joins.
        assert_eq!(clusters(&three(0.0, 0.9, 0.0), 3, 0.5, true), [0, 1, 1]);
        assert_eq!(clusters(&[1.0], 1, 0.5, true), [0]);
        assert!(clusters(&[], 0, 0.5, true).is_empty());
    }

    #[test]
    fn a_chain_is_one_cluster_only_for_the_nearest() {
        let chain = three(0.8, 0.8, 0.3);
        assert_eq!(clusters(&chain, 3, 0.7, true), [0, 0, 0]);
        assert_eq!(clusters(&chain, 3, 0.7, false), [0, 0, 1]);
    }

    #[test]
    fn hierarchical_gives_less_to_what_moves_more() {
        near(&hierarchical(&[1.0, 0.0, 0.0, 4.0], 2), &[0.8, 0.2], 1e-15);
        assert_eq!(hierarchical(&[3.0], 1), [1.0]);
        // Two that are one, and another: the pair shares what one of them would get.
        near(&hierarchical(&three(1.0, 0.0, 0.0), 3), &[0.25, 0.25, 0.5], 1e-12);
    }

    #[test]
    fn risk_parity_divides_risk_by_the_budget() {
        near(&risk_parity(&[1.0, 0.0, 0.0, 4.0], &[1.0, 1.0]), &[2.0 / 3.0, 1.0 / 3.0], 1e-12);
        let risk = [4.0, 1.0, -0.5, 1.0, 2.0, 0.3, -0.5, 0.3, 1.0];
        let budget = [2.0, 1.0, 5.0]; // relative to their sum
        let w = risk_parity(&risk, &budget);
        near(&[w.iter().sum()], &[1.0], 1e-12);
        let whole = variance(&risk, &w);
        for i in 0..3 {
            let slope: f64 = (0..3).map(|j| risk[i * 3 + j] * w[j]).sum();
            near(&[w[i] * slope / whole], &[budget[i] / 8.0], 1e-9);
        }
    }

    fn capped(w: [f64; 3], cap: f64, most: f64) -> [f64; 3] {
        let mut w = w;
        cap_groups(&mut w, &[0, 0, 1], cap, most);
        w
    }

    #[test]
    fn groups_above_their_limit_give_to_the_others() {
        near(&capped([0.4, 0.4, 0.2], 1.0, 0.6), &[0.3, 0.3, 0.4], 1e-12);
        near(&capped([0.2, 0.2, 0.6], 1.0, 0.6), &[0.2, 0.2, 0.6], 0.0);
        // The other one has room for a part only: the rest stays in cash.
        near(&capped([0.4, 0.4, 0.2], 0.25, 0.6), &[0.3, 0.3, 0.25], 1e-12);
        // Two groups cannot hold everything at 0.3 each.
        near(&capped([0.4, 0.4, 0.2], 1.0, 0.3), &[0.25, 0.25, 0.5], 1e-12);
    }

    /// One unit long and none short, and nothing but the variance of each symbol against it.
    fn problem<const N: usize>(score: [f64; N]) -> Problem {
        Problem {
            score: score.to_vec(),
            short_score: score.to_vec(),
            variance: vec![1.0; N],
            cost: vec![0.0; N],
            held: vec![0.0; N],
            risk: None,
            factors: None,
            cap: vec![1.0; N],
            short_cap: vec![1.0; N],
            long: 1.0,
            short: 0.0,
        }
    }

    #[test]
    fn a_better_score_gets_more() {
        near(&problem([0.5, 0.0]).solve(), &[0.75, 0.25], 1e-12);
        near(&problem([5.0, 0.0]).solve(), &[1.0, 0.0], 1e-12);
        near(&problem([0.0; 0]).solve(), &[], 0.0);
    }

    #[test]
    fn caps_leave_the_rest_in_cash() {
        let small = Problem { cap: vec![0.3; 2], ..problem([0.5, 0.0]) };
        near(&small.solve(), &[0.3, 0.3], 1e-12);
        let one = Problem { cap: vec![0.6, 1.0], ..problem([0.5, 0.0]) };
        near(&one.solve(), &[0.6, 0.4], 1e-12);
    }

    #[test]
    fn a_small_gain_is_not_worth_its_cost() {
        let trade = |cost: f64| {
            Problem { cost: vec![cost; 2], held: vec![0.5; 2], ..problem([0.1, 0.0]) }.solve()
        };
        assert_eq!(trade(0.11), [0.5, 0.5]);
        near(&trade(0.0), &[0.55, 0.45], 1e-12);
        near(&trade(0.02), &[0.53, 0.47], 1e-12);
    }

    #[test]
    fn long_and_short_reach_their_totals() {
        let both = Problem { short: 0.5, ..problem([1.0, 0.0, -1.0]) }.solve();
        near(&both, &[1.0, 0.0, -0.5], 1e-9);
    }

    #[test]
    fn least_risk_is_the_same_from_a_matrix_and_from_factors() {
        let risk = Some(vec![1.0, 0.0, 0.0, 4.0]);
        let factors = Some(vec![vec![1.0, 0.0], vec![0.0, 2.0]]);
        let of = |risk: &Option<Vec<f64>>, factors: &Option<Vec<Vec<f64>>>| {
            let (risk, factors) = (risk.clone(), factors.clone());
            Problem { variance: vec![0.0; 2], risk, factors, ..problem([0.0; 2]) }.solve()
        };
        near(&of(&risk, &None), &[0.8, 0.2], 1e-8);
        near(&of(&None, &factors), &[0.8, 0.2], 1e-8);
        near(&of(&risk, &factors), &[0.8, 0.2], 1e-8);
    }

    #[test]
    fn a_hedge_reduces_risk() {
        // The first two move together, so shorting the one with the lower score hedges.
        let risk = Some(three(0.9, 0.0, 0.0).iter().map(|v| 4.0 * v).collect());
        let hedged =
            Problem { risk, short: 1.0, variance: vec![0.0; 3], ..problem([1.0, 0.0, 0.0]) };
        let w = hedged.solve();
        near(&[w.iter().sum()], &[0.0], 1e-8);
        assert!(w[0] > 0.0 && w[1] < 0.0 && w[1] < w[2], "{w:?}");
    }
}
