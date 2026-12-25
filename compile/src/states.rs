//! A hidden Markov model with normal distributions: which state is the market in?

use serde::Deserialize;

use crate::bytes::{self, Reader};
use crate::matrix::{cholesky, forward};

/// What it was trained to. Values are first scaled: (value - mean) / scale.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct States {
    pub features: Vec<String>,
    /// For each state, one number per feature.
    pub means: Vec<Vec<f64>>,
    /// For each state, features x features.
    pub covariances: Vec<Vec<Vec<f64>>>,
    /// The chance to go from one state (row) to another (column) in one bar.
    pub transitions: Vec<Vec<f64>>,
    /// The chance of each state before the first bar.
    #[serde(default)]
    pub start: Vec<f64>,
    #[serde(default)]
    pub mean: Vec<f64>,
    #[serde(default)]
    pub scale: Vec<f64>,
}

/// More would have to be a mistake.
const MOST_STATES: usize = 50;

impl States {
    pub fn read(text: &str) -> Result<States, String> {
        let mut states: States =
            serde_json::from_str(text).map_err(|e| format!("the states: {e}"))?;
        let (n, count) = (states.features.len(), states.means.len());
        if states.start.is_empty() {
            states.start = vec![1.0 / count as f64; count];
        }
        if states.mean.is_empty() {
            states.mean = vec![0.0; n];
        }
        if states.scale.is_empty() {
            states.scale = vec![1.0; n];
        }
        states.check()?;
        Ok(states)
    }

    fn check(&self) -> Result<(), String> {
        crate::trees::check_features(&self.features)?;
        let (n, count) = (self.features.len(), self.means.len());
        if !(1..=MOST_STATES).contains(&count) {
            return Err(format!("it should have 1 to {MOST_STATES} states"));
        }
        let square =
            |rows: &[Vec<f64>], n: usize| rows.len() == n && rows.iter().all(|r| r.len() == n);
        let shapes = self.means.iter().all(|m| m.len() == n)
            && self.covariances.len() == count
            && self.covariances.iter().all(|c| square(c, n))
            && square(&self.transitions, count)
            && self.start.len() == count
            && self.mean.len() == n
            && self.scale.len() == n;
        if !shapes {
            return Err(format!(
                "means should be {count} x {n}, covariances {count} x {n} x {n}, transitions \
                 {count} x {count}, start {count}, and mean and scale {n} long"
            ));
        }
        let finite = |v: &Vec<f64>| v.iter().all(|x| x.is_finite());
        if !(self.means.iter().all(finite) && finite(&self.mean) && finite(&self.scale)) {
            return Err("it has numbers that are not finite".into());
        }
        if self.scale.iter().any(|s| *s <= 0.0) {
            return Err("every scale must be above 0".into());
        }
        let chances = |v: &Vec<f64>| {
            v.iter().all(|p| (0.0..=1.0).contains(p)) && (v.iter().sum::<f64>() - 1.0).abs() < 1e-6
        };
        if !(chances(&self.start) && self.transitions.iter().all(chances)) {
            return Err("start and each row of transitions must be chances that add up to 1".into());
        }
        if (0..count).any(|k| self.triangle(k).is_none()) {
            return Err("every covariance must be symmetric and positive definite".into());
        }
        Ok(())
    }

    fn triangle(&self, state: usize) -> Option<Vec<f64>> {
        let (c, n) = (&self.covariances[state], self.features.len());
        let even = |i: usize, j: usize| {
            (c[i][j] - c[j][i]).abs() <= 1e-9 * (c[i][i] * c[j][j]).abs().sqrt()
        };
        let symmetric = (0..n).all(|i| (0..n).all(|j| even(i, j)));
        cholesky(&c.concat(), n).filter(|_| symmetric)
    }

    pub fn count(&self) -> usize {
        self.means.len()
    }

    /// The chance of each state after the last of `rows`, which are bars, oldest first. A bar with
    /// a missing value says nothing; if that is the last one, so does the result.
    pub fn chances(&self, rows: &[Vec<f64>]) -> Vec<f64> {
        let missing = |row: &Vec<f64>| row.iter().any(|v| !v.is_finite());
        if rows.last().is_none_or(missing) {
            return vec![f64::NAN; self.count()];
        }
        let triangles: Vec<Vec<f64>> =
            (0..self.count()).map(|k| self.triangle(k).expect("checked")).collect();
        let n = self.features.len();
        let mut now = self.start.clone();
        for (i, row) in rows.iter().enumerate() {
            if i > 0 {
                let into =
                    |k: usize| now.iter().zip(&self.transitions).map(|(p, t)| p * t[k]).sum();
                now = (0..self.count()).map(into).collect();
            }
            if missing(row) {
                continue;
            }
            let fit = |(l, means): (&Vec<f64>, &Vec<f64>)| {
                let away: Vec<f64> =
                    (0..n).map(|j| (row[j] - self.mean[j]) / self.scale[j] - means[j]).collect();
                let size: f64 = (0..n).map(|j| l[j * n + j].ln()).sum();
                -0.5 * forward(l, &away).iter().map(|v| v * v).sum::<f64>() - size
            };
            let fits: Vec<f64> = triangles.iter().zip(&self.means).map(fit).collect();
            // Compared with the best one that is possible at all, or all could round to zero.
            let possible = fits.iter().zip(&now).filter(|(_, p)| **p > 0.0).map(|(f, _)| *f);
            let best = possible.fold(f64::NEG_INFINITY, f64::max);
            now.iter_mut()
                .zip(&fits)
                .for_each(|(p, f)| *p *= if *p > 0.0 { (f - best).exp() } else { 0.0 });
            let total: f64 = now.iter().sum();
            now.iter_mut().for_each(|p| *p /= total);
        }
        now
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = bytes::names(&self.features);
        bytes::count(&mut out, self.count());
        let rows = self.means.iter().chain(self.covariances.iter().flatten());
        let rows = rows.chain(&self.transitions).chain([&self.start, &self.mean, &self.scale]);
        rows.flatten().for_each(|v| out.extend(v.to_le_bytes()));
        out
    }

    pub fn from_bytes(given: &[u8]) -> Result<States, String> {
        let mut from = Reader(given);
        let features = from.names()?;
        let (n, count) = (features.len(), from.count(1)?);
        let mut row = |length: usize| from.list(length, f64::from_le_bytes);
        let mut rows = |many: usize, length: usize| -> Result<Vec<Vec<f64>>, String> {
            (0..many).map(|_| row(length)).collect()
        };
        let means = rows(count, n)?;
        let covariances = (0..count).map(|_| rows(n, n)).collect::<Result<_, _>>()?;
        let transitions = rows(count, count)?;
        let (start, mean, scale) = (row(count)?, row(n)?, row(n)?);
        from.end()?;
        let states = States { features, means, covariances, transitions, start, mean, scale };
        states.check()?;
        Ok(states)
    }
}
