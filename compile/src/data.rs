//! What was trained: the numbers a layer brings along.

use serde::Deserialize;

use crate::bytes::Reader;
use crate::custom::Custom;
use crate::network::Network;
use crate::states::States;
use crate::trees::{fits, Forest, Transform};

/// The things a layer's `data` can be.
#[derive(Debug, Clone, PartialEq)]
pub enum Data {
    Trees(Forest),
    Linear(Linear),
    Network(Network),
    States(States),
    Custom(Custom),
}

/// offset + sum of weight * (value - mean) / scale, then a transform.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Linear {
    pub features: Vec<String>,
    pub weights: Vec<f64>,
    #[serde(default)]
    pub offset: f64,
    #[serde(default)]
    pub mean: Vec<f64>,
    #[serde(default)]
    pub scale: Vec<f64>,
    /// Turn the sum into a probability, as logistic regression does.
    #[serde(default)]
    pub sigmoid: bool,
}

impl Data {
    /// Read what a trainer wrote: LightGBM text, a linear model or states as JSON, an ONNX
    /// network, or WebAssembly.
    pub fn read(bytes: &[u8]) -> Result<Data, String> {
        let text = std::str::from_utf8(bytes).ok();
        match text {
            Some(text)
                if text.trim_start().starts_with('{') && text.contains("\"transitions\"") =>
            {
                States::read(text).map(Data::States)
            }
            Some(text) if text.trim_start().starts_with('{') => {
                let mut linear: Linear =
                    serde_json::from_str(text).map_err(|e| format!("the linear model: {e}"))?;
                linear.complete();
                linear.check()?;
                Ok(Data::Linear(linear))
            }
            Some(text) if text.starts_with("tree") => Forest::from_lightgbm(text).map(Data::Trees),
            _ if Custom::is(bytes) => Custom::read(bytes).map(Data::Custom),
            _ => Network::from_onnx(bytes).map(Data::Network),
        }
    }

    /// Also the name of the layer type that takes it.
    pub fn kind(&self) -> &'static str {
        match self {
            Data::Trees(_) => "trees",
            Data::Linear(_) => "linear",
            Data::Network(_) => "network",
            Data::States(_) => "states",
            Data::Custom(_) => "custom",
        }
    }

    /// Whether a layer's inputs are what this was trained on, in that order.
    pub fn fits(&self, of: &[String]) -> Result<(), String> {
        match self {
            Data::Trees(forest) => fits(&forest.features, of),
            Data::Linear(linear) => fits(&linear.features, of),
            Data::Network(network) => network.fits(of.len()),
            Data::States(states) => fits(&states.features, of),
            Data::Custom(_) => Ok(()),
        }
    }

    pub fn about(&self) -> String {
        match self {
            Data::Trees(f) => format!("{} trees on {} features", f.trees.len(), f.features.len()),
            Data::Linear(l) => format!("linear, {} weights", l.weights.len()),
            Data::Network(n) => format!("network, {} trained numbers", n.size()),
            Data::States(s) => format!("{} states of {} features", s.count(), s.features.len()),
            Data::Custom(c) => format!("custom code, {} bytes", c.bytes().len()),
        }
    }

    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        match self {
            Data::Trees(forest) => forest.to_bytes(),
            Data::Linear(linear) => linear.to_bytes(),
            Data::Network(network) => network.to_bytes(),
            Data::States(states) => states.to_bytes(),
            Data::Custom(custom) => custom.bytes().to_vec(),
        }
    }

    pub(crate) fn from_bytes(kind: &str, bytes: &[u8]) -> Result<Data, String> {
        match kind {
            "trees" => Forest::from_bytes(bytes).map(Data::Trees),
            "linear" => Linear::from_bytes(bytes).map(Data::Linear),
            "network" => Network::from_onnx(bytes).map(Data::Network),
            "states" => States::from_bytes(bytes).map(Data::States),
            "custom" => Custom::read(bytes).map(Data::Custom),
            other => Err(format!("it has an unknown kind, {other:?}")),
        }
    }
}

impl Linear {
    fn complete(&mut self) {
        let n = self.weights.len();
        if self.mean.is_empty() {
            self.mean = vec![0.0; n];
        }
        if self.scale.is_empty() {
            self.scale = vec![1.0; n];
        }
    }

    fn check(&self) -> Result<(), String> {
        crate::trees::check_features(&self.features)?;
        let n = self.features.len();
        if [&self.weights, &self.mean, &self.scale].iter().any(|v| v.len() != n) {
            return Err(format!(
                "weights, mean and scale need one number for each of {n} features"
            ));
        }
        let mut numbers = self.weights.iter().chain(&self.mean).chain(&self.scale);
        if !self.offset.is_finite() || !numbers.all(|v| v.is_finite()) {
            return Err("it has numbers that are not finite".into());
        }
        if self.scale.iter().any(|s| *s <= 0.0) {
            return Err("every scale must be above 0".into());
        }
        Ok(())
    }

    /// NaN if any value is missing.
    pub fn predict(&self, x: &[f64]) -> f64 {
        let terms = x.iter().zip(&self.mean).zip(&self.scale).zip(&self.weights);
        let sum = self.offset + terms.map(|(((x, m), s), w)| (x - m) / s * w).sum::<f64>();
        if self.sigmoid { Transform::Sigmoid(1.0) } else { Transform::None }.of(sum)
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut out = crate::bytes::names(&self.features);
        out.push(u8::from(self.sigmoid));
        let numbers = self.weights.iter().chain(&self.mean).chain(&self.scale);
        numbers.chain([&self.offset]).for_each(|v| out.extend(v.to_le_bytes()));
        out
    }

    fn from_bytes(bytes: &[u8]) -> Result<Linear, String> {
        let mut from = Reader(bytes);
        let features = from.names()?;
        let sigmoid = match from.take(1)? {
            [0] => false,
            [1] => true,
            _ => return Err("it has an unknown transform".into()),
        };
        let n = features.len();
        let mut numbers = || from.list(n, f64::from_le_bytes);
        let (weights, mean, scale) = (numbers()?, numbers()?, numbers()?);
        let offset = f64::from_le_bytes(from.array()?);
        from.end()?;
        let linear = Linear { features, weights, offset, mean, scale, sigmoid };
        linear.check()?;
        Ok(linear)
    }
}
