//! Tree ensembles: read from LightGBM's text, stored as compact binary.

use std::collections::{BTreeMap, BTreeSet};

/// One trained model: a sum of trees, then a transform.
#[derive(Debug, Clone, PartialEq)]
pub struct Forest {
    pub features: Vec<String>,
    pub transform: Transform,
    pub trees: Vec<Tree>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Transform {
    None,
    /// 1 / (1 + exp(-scale * sum))
    Sigmoid(f64),
}

/// Nodes in LightGBM's own layout. A child that is not negative is a node; a negative one, `c`,
/// is leaf `!c`. `rules` keeps LightGBM's flags for missing values.
#[derive(Debug, Clone, PartialEq)]
pub struct Tree {
    pub feature: Vec<u32>,
    pub threshold: Vec<f64>,
    pub rules: Vec<u8>,
    pub left: Vec<i32>,
    pub right: Vec<i32>,
    pub leaf: Vec<f64>,
}

const CATEGORICAL: u8 = 1;
const DEFAULT_LEFT: u8 = 2;
const MISSING_ZERO: u8 = 1;
const MISSING_NAN: u8 = 2;

impl Forest {
    pub fn from_lightgbm(text: &str) -> Result<Forest, String> {
        let text = text.replace("\r\n", "\n");
        let (head, rest) = text.split_once("\nTree=").ok_or("not a LightGBM model with trees")?;
        if head.lines().next() != Some("tree") {
            return Err("not a LightGBM model".into());
        }
        let head = section(head);
        for key in ["num_class", "num_tree_per_iteration"] {
            if head.get(key).is_some_and(|v| *v != "1") {
                return Err("models with several classes are not supported".into());
            }
        }
        if head.contains_key("average_output") {
            return Err("random forests are not supported, only boosted trees".into());
        }
        let features: Vec<String> =
            get(&head, "feature_names")?.split(' ').map(String::from).collect();
        let transform = transform(head.get("objective").copied().unwrap_or("custom"))?;
        let (body, _) = rest.split_once("\nend of trees").ok_or("the model text is cut off")?;
        let trees = body
            .split("\nTree=")
            .enumerate()
            .map(|(i, text)| tree(&section(text)).map_err(|e| format!("tree {i}: {e}")))
            .collect::<Result<Vec<_>, _>>()?;
        let forest = Forest { features, transform, trees };
        forest.check()?;
        Ok(forest)
    }

    /// Whether a layer's inputs are what this was trained on, in that order.
    pub fn fits(&self, of: &[String]) -> Result<(), String> {
        if self.features.len() != of.len() {
            return Err(format!(
                "the trees were trained on {} features, but \"of\" lists {}: trained on {}",
                self.features.len(),
                of.len(),
                self.features.join(", ")
            ));
        }
        let (trained, given): (BTreeSet<_>, BTreeSet<_>) =
            (self.features.iter().collect(), of.iter().collect());
        if trained == given && self.features != of {
            let order = self.features.join(", ");
            return Err(format!(
                "\"of\" lists the features in another order than trained: {order}"
            ));
        }
        Ok(())
    }

    /// Everything the runner relies on, so that walking a tree always ends at a leaf.
    fn check(&self) -> Result<(), String> {
        let names: BTreeSet<_> = self.features.iter().collect();
        if names.is_empty() || names.len() != self.features.len() || self.features.len() > 65_535 {
            return Err("feature names must be a list without repeats".into());
        }
        if self.features.iter().any(|f| f.is_empty() || f.len() > 1000) {
            return Err("a feature name is empty or too long".into());
        }
        if let Transform::Sigmoid(scale) = self.transform {
            if !scale.is_finite() || scale <= 0.0 {
                return Err("the sigmoid scale must be positive".into());
            }
        }
        if self.trees.is_empty() {
            return Err("there are no trees".into());
        }
        for (i, tree) in self.trees.iter().enumerate() {
            tree.check(self.features.len()).map_err(|e| format!("tree {i}: {e}"))?;
        }
        Ok(())
    }

    /// One prediction from one value per feature. NaN is a missing value.
    pub fn predict(&self, x: &[f64]) -> f64 {
        let sum: f64 = self.trees.iter().map(|t| t.predict(x)).sum();
        match self.transform {
            Transform::None => sum,
            Transform::Sigmoid(scale) => 1.0 / (1.0 + (-scale * sum).exp()),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![];
        let count = |out: &mut Vec<u8>, n: usize| out.extend((n as u32).to_le_bytes());
        count(&mut out, self.features.len());
        for name in &self.features {
            count(&mut out, name.len());
            out.extend(name.as_bytes());
        }
        let scale = match self.transform {
            Transform::None => 0.0,
            Transform::Sigmoid(scale) => scale,
        };
        out.extend(scale.to_le_bytes());
        count(&mut out, self.trees.len());
        for t in &self.trees {
            count(&mut out, t.leaf.len());
            t.feature.iter().for_each(|v| out.extend(v.to_le_bytes()));
            t.threshold.iter().for_each(|v| out.extend(v.to_le_bytes()));
            out.extend(&t.rules);
            t.left.iter().chain(&t.right).for_each(|v| out.extend(v.to_le_bytes()));
            t.leaf.iter().for_each(|v| out.extend(v.to_le_bytes()));
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Forest, String> {
        let mut from = Reader(bytes);
        let features = (0..from.count(4)?)
            .map(|_| {
                let length = from.count(1)?;
                String::from_utf8(from.take(length)?.to_vec()).map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let scale = f64::from_le_bytes(from.array()?);
        let transform = if scale == 0.0 { Transform::None } else { Transform::Sigmoid(scale) };
        let trees = (0..from.count(12)?)
            .map(|_| {
                let leaves = from.count(8)?;
                let nodes = leaves.checked_sub(1).ok_or("a tree without leaves")?;
                Ok(Tree {
                    feature: from.list(nodes, u32::from_le_bytes)?,
                    threshold: from.list(nodes, f64::from_le_bytes)?,
                    rules: from.take(nodes)?.to_vec(),
                    left: from.list(nodes, i32::from_le_bytes)?,
                    right: from.list(nodes, i32::from_le_bytes)?,
                    leaf: from.list(leaves, f64::from_le_bytes)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        if !from.0.is_empty() {
            return Err("extra bytes after the last tree".into());
        }
        let forest = Forest { features, transform, trees };
        forest.check()?;
        Ok(forest)
    }
}

impl Tree {
    /// Follows LightGBM's own rules, those for zeros and missing values included.
    fn predict(&self, x: &[f64]) -> f64 {
        let mut at = if self.feature.is_empty() { !0 } else { 0 };
        while at >= 0 {
            let node = at as usize;
            let (rules, mut value) = (self.rules[node], x[self.feature[node] as usize]);
            let missing = rules >> 2;
            if value.is_nan() && missing != MISSING_NAN {
                value = 0.0;
            }
            let blank = match missing {
                MISSING_ZERO => value.abs() <= f64::from(1e-35_f32),
                MISSING_NAN => value.is_nan(),
                _ => false,
            };
            let left =
                if blank { rules & DEFAULT_LEFT != 0 } else { value <= self.threshold[node] };
            at = if left { self.left[node] } else { self.right[node] };
        }
        self.leaf[!at as usize]
    }

    fn check(&self, features: usize) -> Result<(), String> {
        let (nodes, leaves) = (self.feature.len(), self.leaf.len());
        let lengths = [self.threshold.len(), self.rules.len(), self.left.len(), self.right.len()];
        if leaves != nodes + 1 || lengths.iter().any(|n| *n != nodes) {
            return Err("its parts do not have matching lengths".into());
        }
        if self.feature.iter().any(|f| *f as usize >= features) {
            return Err("it uses a feature that does not exist".into());
        }
        if self.rules.iter().any(|r| r & CATEGORICAL != 0) {
            return Err("categorical features are not supported".into());
        }
        if self.rules.iter().any(|r| r >> 2 > 2) {
            return Err("it has an unknown rule for missing values".into());
        }
        if !self.threshold.iter().chain(&self.leaf).all(|v| v.is_finite()) {
            return Err("it has numbers that are not finite".into());
        }
        // Walk it once: every node and leaf must be reached, and none twice.
        let (mut node_seen, mut leaf_seen) = (vec![false; nodes], vec![false; leaves]);
        let mut next = vec![if nodes == 0 { !0 } else { 0 }];
        while let Some(child) = next.pop() {
            let inner = child >= 0;
            let (i, seen) = if inner { (child, &mut node_seen) } else { (!child, &mut leaf_seen) };
            match seen.get_mut(i as usize) {
                Some(seen) if !*seen => *seen = true,
                _ => return Err("its branches do not form a tree".into()),
            }
            if inner {
                next.extend([self.left[i as usize], self.right[i as usize]]);
            }
        }
        if node_seen.iter().chain(&leaf_seen).any(|seen| !seen) {
            return Err("it has branches that nothing leads to".into());
        }
        Ok(())
    }
}

fn section(text: &str) -> BTreeMap<&str, &str> {
    text.lines().map(|line| line.split_once('=').unwrap_or((line, ""))).collect()
}

fn get<'a>(from: &BTreeMap<&str, &'a str>, key: &str) -> Result<&'a str, String> {
    from.get(key).copied().ok_or(format!("{key} is missing"))
}

fn numbers<T: std::str::FromStr>(from: &BTreeMap<&str, &str>, key: &str) -> Result<Vec<T>, String> {
    get(from, key)?
        .split_whitespace()
        .map(|v| v.parse().map_err(|_| format!("{key} has {v:?}")))
        .collect()
}

fn tree(from: &BTreeMap<&str, &str>) -> Result<Tree, String> {
    if from.get("num_cat").is_some_and(|v| *v != "0") {
        return Err("categorical features are not supported".into());
    }
    if from.get("is_linear").is_some_and(|v| *v != "0") {
        return Err("linear trees are not supported".into());
    }
    let leaf = numbers(from, "leaf_value")?;
    if get(from, "num_leaves")?.parse() != Ok(leaf.len()) {
        return Err("num_leaves does not match leaf_value".into());
    }
    if leaf.len() == 1 {
        let (feature, threshold, rules, left, right) = Default::default();
        return Ok(Tree { feature, threshold, rules, left, right, leaf });
    }
    Ok(Tree {
        feature: numbers(from, "split_feature")?,
        threshold: numbers(from, "threshold")?,
        rules: numbers(from, "decision_type")?,
        left: numbers(from, "left_child")?,
        right: numbers(from, "right_child")?,
        leaf,
    })
}

fn transform(objective: &str) -> Result<Transform, String> {
    let mut words = objective.split(' ');
    let (name, options) = (words.next().unwrap_or(""), words.collect::<Vec<_>>());
    let unknown = || Err(format!("the objective {objective:?} is not supported"));
    match (name, options.as_slice()) {
        ("binary", [scale]) => match scale.strip_prefix("sigmoid:").map(str::parse) {
            Some(Ok(scale)) => Ok(Transform::Sigmoid(scale)),
            _ => unknown(),
        },
        // These predict the plain sum. Others change it, some only with an option.
        ("regression" | "regression_l1" | "huber" | "fair" | "mape" | "custom", [])
        | ("quantile" | "lambdarank" | "rank_xendcg", _) => Ok(Transform::None),
        _ => unknown(),
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (now, later) = self.0.split_at_checked(n).ok_or("the trees are cut off")?;
        self.0 = later;
        Ok(now)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        Ok(self.take(N)?.try_into().expect("take returns N bytes"))
    }

    /// How many items follow. Refuses more than the remaining bytes could hold.
    fn count(&mut self, smallest: usize) -> Result<usize, String> {
        let n = u32::from_le_bytes(self.array()?) as usize;
        if n > self.0.len() / smallest {
            return Err("the trees are cut off".into());
        }
        Ok(n)
    }

    fn list<T, const N: usize>(
        &mut self,
        n: usize,
        get: fn([u8; N]) -> T,
    ) -> Result<Vec<T>, String> {
        let bytes = self.take(n.checked_mul(N).ok_or("the trees are cut off")?)?;
        Ok(bytes.chunks_exact(N).map(|c| get(c.try_into().expect("chunks of N"))).collect())
    }
}
