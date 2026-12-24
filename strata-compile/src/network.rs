//! Neural networks: read from ONNX, run by `tract`, which is written in Rust.

use std::any::Any;
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use prost::Message;
use tract_onnx::pb::{AttributeProto, GraphProto, ModelProto};
use tract_onnx::prelude::*;
use tract_onnx::tract_core::internal::{bail, DimLike};
use tract_onnx::tract_hir::infer::Factoid;

/// A network as ONNX, without anything that says where it came from.
#[derive(Clone, PartialEq)]
pub struct Network(Vec<u8>);

/// What a layer feeds it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    pub symbols: usize,
    /// None: the network takes the newest values only, without a dimension for bars.
    pub history: Option<usize>,
    pub features: usize,
    /// It sees all symbols at once, and is told which of them take part.
    pub together: bool,
}

/// A network made ready for one shape.
#[derive(Clone)]
pub struct Runner {
    plan: Arc<TypedRunnableModel>,
    shape: Shape,
}

impl Network {
    pub fn from_onnx(bytes: &[u8]) -> Result<Network, String> {
        let mut model = ModelProto::decode(bytes).map_err(|_| {
            "not a LightGBM model, a linear model as JSON, or an ONNX network".to_string()
        })?;
        let graph = model.graph.as_mut().ok_or("the ONNX file has no network")?;
        if graph.node.is_empty() {
            return Err("the ONNX file has no network".into());
        }
        // Exporters leave notes in the file, such as source code and the paths of private files.
        clean(graph);
        for function in &mut model.functions {
            function.doc_string = None;
            function.node.iter_mut().for_each(clean_node);
        }
        model.doc_string.clear();
        model.metadata_props.clear();
        (model.producer_name, model.producer_version) = Default::default();
        Ok(Network(model.encode_to_vec()))
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        self.0.clone()
    }

    fn proto(&self) -> ModelProto {
        ModelProto::decode(&self.0[..]).expect("it was encoded here")
    }

    /// How many trained numbers it has.
    pub fn size(&self) -> usize {
        let graph = self.proto().graph.unwrap_or_default();
        let size = |dims: &[i64]| dims.iter().map(|d| *d as usize).product::<usize>();
        graph.initializer.iter().map(|t| size(&t.dims)).sum()
    }

    /// Whether the last dimension of its first input has this size.
    pub(crate) fn fits(&self, features: usize) -> Result<(), String> {
        let dims = self.declared().map_err(|e| format!("the network: {e}"))?;
        match dims.last() {
            Some(Some(n)) if *n != features => {
                Err(format!("the network takes {n} features, but \"of\" lists {features}"))
            }
            _ => Ok(()),
        }
    }

    /// Run it once by itself, to compare it with where it came from.
    pub fn try_out(&self, shape: Shape, values: &[f32], mask: &[bool]) -> Result<Vec<f64>, String> {
        self.prepare(shape)?.run(values, mask)
    }

    /// The dimensions of the first input as the exporter wrote them. None: any size.
    fn declared(&self) -> Result<Vec<Option<usize>>, String> {
        let model = guard(|| tract_onnx::onnx().model_for_read(&mut &self.0[..]))?;
        let fact = guard(|| model.input_fact(0).cloned())?;
        let dims = fact.shape.dims().map(|d| d.concretize());
        Ok(dims.map(|d| d.and_then(|d| d.to_usize().ok())).collect())
    }

    /// Make it ready to run, and check that it takes and gives the right shapes.
    pub(crate) fn prepare(&self, shape: Shape) -> Result<Runner, String> {
        let dims = shape.dims();
        let declared = self.declared()?;
        if declared.len() != dims.len() {
            let wanted = shape.describe();
            return Err(format!(
                "the network's input has {} dimensions; this layer gives it {wanted}",
                declared.len()
            ));
        }
        for (name, (has, wants)) in shape.names().iter().zip(dims.iter().zip(&declared)) {
            if let Some(wants) = wants.filter(|w| w != has) {
                return Err(format!(
                    "the network was exported for {wants} {name}, not {has}{}",
                    if *name == "symbols" { "; export it with that dimension dynamic" } else { "" }
                ));
            }
        }
        let plan = guard(|| {
            let mut model = tract_onnx::onnx().model_for_read(&mut &self.0[..])?;
            let inputs = model.inputs.len();
            let wanted = if shape.together { 2 } else { 1 };
            if inputs != wanted {
                let what = if shape.together {
                    "values, and a mask of the symbols that take part"
                } else {
                    "values"
                };
                bail!("it has {inputs} inputs instead of {wanted}: {what}");
            }
            model.set_input_fact(0, f32::fact(&dims).into())?;
            if shape.together {
                model.set_input_fact(1, bool::fact([1, shape.symbols]).into())?;
            }
            model.into_optimized()?.into_runnable()
        })?;
        let runner = Runner { plan, shape };
        let fact = guard(|| runner.plan.model().output_fact(0).cloned())?;
        let size = fact.shape.as_concrete().map(|dims| dims.iter().product::<usize>());
        if runner.plan.model().outputs.len() != 1 || size != Some(shape.symbols) {
            return Err(format!(
                "the network must give one number per symbol, not {} outputs of {:?}",
                runner.plan.model().outputs.len(),
                fact.shape
            ));
        }
        Ok(runner)
    }
}

impl Shape {
    fn dims(&self) -> Vec<usize> {
        let mut dims = if self.together { vec![1, self.symbols] } else { vec![self.symbols] };
        dims.extend(self.history);
        dims.push(self.features);
        dims
    }

    fn names(&self) -> Vec<&'static str> {
        let mut names = if self.together { vec!["decisions", "symbols"] } else { vec!["symbols"] };
        names.extend(self.history.map(|_| "bars"));
        names.push("features");
        names
    }

    fn describe(&self) -> String {
        format!("{} ({})", self.names().len(), self.names().join(" x "))
    }

    /// How many values one symbol has.
    pub fn each(&self) -> usize {
        self.history.unwrap_or(1) * self.features
    }
}

impl Runner {
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// One number per symbol, from every symbol's values one after another. Symbols that do not
    /// take part must have zeros, and their results mean nothing.
    pub fn run(&self, values: &[f32], takes_part: &[bool]) -> Result<Vec<f64>, String> {
        guard(|| {
            let mut inputs = tvec!(Tensor::from_shape(&self.shape.dims(), values)?.into_tvalue());
            if self.shape.together {
                let mask = Tensor::from_shape(&[1, self.shape.symbols], takes_part)?;
                inputs.push(mask.into_tvalue());
            }
            let out = self.plan.run(inputs)?.remove(0).into_tensor();
            let out = out.cast_to::<f64>()?;
            Ok(out.to_plain_array_view::<f64>()?.iter().copied().collect())
        })
    }

    /// A network that takes symbols one by one must not let one change another's result, which
    /// would make it depend on who else is there without the recipe saying so.
    pub(crate) fn check_separate(&self) -> Result<(), String> {
        let Shape { symbols, together, .. } = self.shape;
        if together || symbols < 2 {
            return Ok(());
        }
        let each = self.shape.each();
        let mut values: Vec<f32> =
            (0..symbols * each).map(|i| ((i * 37 + i / 7) % 101) as f32 / 50.0 - 1.0).collect();
        let all = vec![true; symbols];
        let before = self.run(&values, &all)?;
        values[..each].iter_mut().for_each(|v| *v = 0.5 - *v);
        let after = self.run(&values, &all)?;
        let same = |(a, b): (&f64, &f64)| (a - b).abs() <= 1e-4 * a.abs().max(1.0);
        if before[1..].iter().zip(&after[1..]).all(same) {
            return Ok(());
        }
        Err("one symbol's values change another's result: use symbols = \"together\", or put the \
             network in evaluation mode before exporting it"
            .into())
    }
}

impl PartialEq for Runner {
    fn eq(&self, other: &Runner) -> bool {
        self.shape == other.shape // the network itself is compared where it is kept
    }
}

impl fmt::Debug for Runner {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Runner({:?})", self.shape)
    }
}

impl fmt::Debug for Network {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Network({} bytes)", self.0.len())
    }
}

/// The engine stops on some malformed networks; that must not take a daemon down.
fn guard<T>(work: impl FnOnce() -> TractResult<T>) -> Result<T, String> {
    match catch_unwind(AssertUnwindSafe(work)) {
        Ok(result) => result.map_err(|e| format!("the network cannot run: {e:#}")),
        Err(stopped) => Err(format!("the network cannot run: {}", message(&*stopped))),
    }
}

fn message(stopped: &(dyn Any + Send)) -> &str {
    let text = stopped.downcast_ref::<String>().map(String::as_str);
    text.or(stopped.downcast_ref::<&str>().copied()).unwrap_or("the engine stopped")
}

fn clean(graph: &mut GraphProto) {
    graph.doc_string.clear();
    graph.initializer.iter_mut().for_each(|t| t.doc_string.clear());
    let values = graph.input.iter_mut().chain(&mut graph.output).chain(&mut graph.value_info);
    values.for_each(|v| v.doc_string.clear());
    graph.node.iter_mut().for_each(clean_node);
}

fn clean_node(node: &mut tract_onnx::pb::NodeProto) {
    node.doc_string.clear();
    node.attribute.iter_mut().for_each(clean_attribute);
}

fn clean_attribute(attribute: &mut AttributeProto) {
    attribute.doc_string.clear();
    attribute.g.iter_mut().chain(&mut attribute.graphs).for_each(clean);
    attribute.t.iter_mut().chain(&mut attribute.tensors).for_each(|t| t.doc_string.clear());
}
