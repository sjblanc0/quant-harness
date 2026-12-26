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

#[cfg(test)]
mod tests {
    use super::*;

    /// Two states around 0 and 2, each with a variance of 1.
    fn json(transitions: &str, more: &str) -> String {
        format!(
            r#"{{"features": ["x"], "means": [[0.0], [2.0]], "covariances": [[[1.0]], [[1.0]]],
                "transitions": {transitions}{more}}}"#
        )
    }

    const STAY: &str = "[[1.0, 0.0], [0.0, 1.0]]";
    const MIX: &str = "[[0.5, 0.5], [0.5, 0.5]]";

    fn read(text: &str) -> States {
        States::read(text).unwrap()
    }

    fn near(found: &[f64], wanted: &[f64]) {
        let close = found.iter().zip(wanted).all(|(a, b)| (a - b).abs() < 1e-12);
        assert!(found.len() == wanted.len() && close, "{found:?}, not {wanted:?}");
    }

    #[test]
    fn a_bar_says_which_state_is_likely() {
        let states = read(&json(STAY, ""));
        // How much less likely 0 is in the second state: exp(-2^2 / 2).
        let odds = (-2f64).exp();
        near(&states.chances(&[vec![0.0]]), &[1.0 / (1.0 + odds), odds / (1.0 + odds)]);
        near(&states.chances(&[vec![1.0]]), &[0.5, 0.5]);
        // With states that stay, evidence adds up, and without, only the last bar counts.
        let twice = odds * odds;
        near(
            &states.chances(&[vec![0.0], vec![0.0]]),
            &[1.0 / (1.0 + twice), twice / (1.0 + twice)],
        );
        let mixing = read(&json(MIX, ""));
        near(&mixing.chances(&[vec![9.0], vec![0.0]]), &mixing.chances(&[vec![0.0]]));
    }

    #[test]
    fn missing_bars_say_nothing() {
        let states = read(&json(STAY, ""));
        let of = |rows: &[f64]| states.chances(&rows.iter().map(|v| vec![*v]).collect::<Vec<_>>());
        near(&of(&[0.0, f64::NAN, 0.5]), &of(&[0.0, 0.5]));
        assert!(of(&[0.0, f64::NAN]).iter().all(|p| p.is_nan()));
        assert!(of(&[]).iter().all(|p| p.is_nan()));
    }

    #[test]
    fn a_state_that_cannot_be_stays_impossible() {
        let states = read(&json(STAY, r#", "start": [1.0, 0.0]"#));
        near(&states.chances(&[vec![2.0], vec![500.0]]), &[1.0, 0.0]);
    }

    #[test]
    fn extreme_values_still_give_chances() {
        let found = read(&json(MIX, "")).chances(&[vec![1e6]]);
        near(&found, &[0.0, 1.0]);
    }

    #[test]
    fn values_are_scaled_first() {
        let scaled = read(&json(STAY, r#", "mean": [10.0], "scale": [5.0]"#));
        near(&scaled.chances(&[vec![15.0]]), &read(&json(STAY, "")).chances(&[vec![1.0]]));
    }

    #[test]
    fn bytes_give_back_the_same_and_no_part_of_them_is_enough() {
        let states = read(&json(MIX, r#", "mean": [10.0], "scale": [5.0], "start": [0.25, 0.75]"#));
        let bytes = states.to_bytes();
        assert_eq!(States::from_bytes(&bytes).unwrap(), states);
        for cut in 0..bytes.len() {
            assert!(States::from_bytes(&bytes[..cut]).is_err(), "{cut}");
        }
        let more = [&bytes[..], &[0]].concat();
        assert_eq!(States::from_bytes(&more).unwrap_err(), "extra bytes at the end");
    }

    #[test]
    fn what_makes_no_sense_is_refused() {
        let refuses = |text: &str, why: &str| {
            let problem = States::read(text).unwrap_err();
            assert!(problem.contains(why), "{problem}");
        };
        refuses("{}", "missing field");
        refuses(&json(STAY, r#", "speed": 1"#), "unknown field");
        refuses(&json("[[1.0, 0.0]]", ""), "transitions 2 x 2");
        refuses(&json("[[0.5, 0.6], [0.5, 0.5]]", ""), "add up to 1");
        refuses(&json("[[-0.5, 1.5], [0.5, 0.5]]", ""), "add up to 1");
        refuses(&json(STAY, r#", "scale": [0.0]"#), "above 0");
        refuses(&json(STAY, r#", "start": [1.0]"#), "start 2");
        let flat = json(STAY, "").replace("[[[1.0]], [[1.0]]]", "[[[1.0]], [[0.0]]]");
        refuses(&flat, "positive definite");
        let none = r#"{"features": ["x"], "means": [], "covariances": [], "transitions": []}"#;
        refuses(none, "1 to 50 states");
    }

    #[test]
    fn a_covariance_must_be_symmetric() {
        let of = |corner: f64| {
            States::read(&format!(
                r#"{{"features": ["x", "y"], "means": [[0.0, 0.0]], "transitions": [[1.0]],
                    "covariances": [[[2.0, 0.5], [{corner}, 2.0]]]}}"#
            ))
        };
        assert_eq!(of(0.5).unwrap().count(), 1);
        assert!(of(0.4).unwrap_err().contains("symmetric"));
    }
}
