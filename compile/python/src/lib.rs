//! The compiled half of the Python package `strata`. The other half is in `strata/__init__.py`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use strata_core::{Feed, Memory, Network, Outcome, Problems, Shape};

fn refuse(problem: Problems) -> PyErr {
    PyValueError::new_err(problem.to_string())
}

/// A compiled model.
#[pyclass(frozen, module = "strata")]
struct Model(strata_core::Model);

/// One pipe's data, copied into rows x symbols order.
struct Table {
    rows: usize,
    fields: BTreeMap<String, Vec<f64>>,
    session: Vec<i64>,
}

#[pymethods]
impl Model {
    #[getter]
    fn name(&self) -> &str {
        &self.0.recipe().name
    }

    /// When it decides, such as "every 30m from open+6m".
    #[getter]
    fn decide(&self) -> &str {
        &self.0.recipe().decide
    }

    /// From this moment of the session on it holds nothing, or None.
    #[getter]
    fn flat_from(&self) -> Option<&str> {
        self.0.recipe().flat_from.as_deref()
    }

    /// Last day of data it was trained on.
    #[getter]
    fn through(&self) -> &str {
        self.0.through()
    }

    /// The symbols it trades: the columns of the arrays that `run` takes.
    #[getter]
    fn universe(&self) -> Vec<String> {
        self.0.universe().to_vec()
    }

    /// Everything about it except the trained data, as JSON text.
    fn describe(&self) -> String {
        self.0.to_json().to_string()
    }

    /// What it needs and does, in a few lines.
    fn summary(&self) -> String {
        strata_core::summary(&self.0)
    }

    fn to_bytes(&self) -> std::borrow::Cow<'_, [u8]> {
        self.0.to_bytes().into()
    }

    /// Write a .sco file in one step, so nobody ever reads half a model.
    fn save(&self, path: PathBuf) -> PyResult<()> {
        strata_core::write(&path, &self.0.to_bytes()).map_err(PyOSError::new_err)
    }

    /// Target weights by symbol, from {pipe: {field: array}}.
    ///
    /// Arrays are bars x symbols, oldest bar first, with NaN where there is nothing; a pipe for
    /// the market has one column. "session" is a list of whole numbers, one per bar, that change
    /// with the session. Symbols that sit out are left out of the result.
    ///
    /// `memory` is what `step` gave back for the decision before; without it this is the first.
    #[pyo3(signature = (pipes, memory=None))]
    fn run(&self, py: Python, pipes: Pipes, memory: Option<&str>) -> PyResult<ByName<f64>> {
        Ok(self.step(py, pipes, memory)?.0)
    }

    /// Target weights, and the memory to pass to the next decision: text, or None if the model
    /// keeps nothing.
    #[pyo3(signature = (pipes, memory=None))]
    fn step(
        &self,
        py: Python,
        pipes: Pipes,
        memory: Option<&str>,
    ) -> PyResult<(ByName<f64>, Option<String>)> {
        let out = self.outcome(py, pipes, memory)?;
        let taken = self.0.universe().iter().zip(out.weights).zip(out.active);
        let taken = taken.filter(|(_, active)| *active).map(|((s, w), _)| (s.clone(), w));
        Ok((taken.collect(), (!out.memory.is_empty()).then(|| out.memory.to_text())))
    }

    /// The newest value of every layer, to see how a decision came about.
    #[pyo3(signature = (pipes, memory=None))]
    fn layers<'py>(
        &self,
        py: Python<'py>,
        pipes: Pipes,
        memory: Option<&str>,
    ) -> PyResult<ByName<Bound<'py, PyArray1<f64>>>> {
        let out = self.outcome(py, pipes, memory)?;
        Ok(out.layers.into_iter().map(|(k, v)| (k, PyArray1::from_vec(py, v))).collect())
    }

    fn __repr__(&self) -> String {
        format!("<strata.Model {} through {}>", self.name(), self.through())
    }
}

type ByName<T> = BTreeMap<String, T>;
type Pipes<'py> = BTreeMap<String, BTreeMap<String, Bound<'py, PyAny>>>;

impl Model {
    fn outcome(&self, py: Python, pipes: Pipes, memory: Option<&str>) -> PyResult<Outcome> {
        let memory = memory.map_or(Ok(Memory::default()), Memory::from_text).map_err(refuse)?;
        let tables = pipes
            .into_iter()
            .map(|(name, fields)| Ok((name, Table::read(fields)?)))
            .collect::<PyResult<BTreeMap<_, _>>>()?;
        // Python can do other work meanwhile.
        py.detach(|| {
            let feeds = tables.iter().map(|(name, t)| {
                let fields = t.fields.iter().map(|(k, v)| (k.clone(), &v[..])).collect();
                (name.clone(), Feed { rows: t.rows, fields, session: &t.session })
            });
            self.0.run(&feeds.collect(), &memory)
        })
        .map_err(refuse)
    }
}

impl Table {
    fn read(fields: BTreeMap<String, Bound<PyAny>>) -> PyResult<Table> {
        let mut table = Table { rows: 0, fields: BTreeMap::new(), session: vec![] };
        for (name, array) in fields {
            if name == "session" {
                table.session = array.extract::<PyReadonlyArray1<i64>>()?.as_array().to_vec();
                continue;
            }
            let array: PyReadonlyArray2<f64> = array.extract()?;
            let array = array.as_array();
            if !table.fields.is_empty() && table.rows != array.nrows() {
                return Err(PyValueError::new_err("a pipe's fields must have equal shapes"));
            }
            table.rows = array.nrows();
            table.fields.insert(name, array.iter().copied().collect());
        }
        Ok(table)
    }
}

/// Compile a recipe, in TOML or JSON. `data` holds LightGBM text, linear models as JSON or ONNX.
#[pyfunction]
fn build(
    recipe: &str,
    universe: Vec<String>,
    through: &str,
    data: BTreeMap<String, Vec<u8>>,
    all_width: Option<u64>,
    widths: BTreeMap<String, u64>,
) -> PyResult<Model> {
    let widths = strata_core::Widths { all: all_width, layers: widths };
    strata_core::build_with(recipe, &data, universe, through, &widths).map(Model).map_err(refuse)
}

/// A script that was checked.
#[pyclass(frozen, module = "strata")]
struct Script(strata_core::Checked);

#[pymethods]
impl Script {
    /// `modules` has what the Python modules it imports define, by module and name: the type of a
    /// layer for a trained model, a list of them, other values as JSON after an "=", or what is
    /// wrong with it after an "!".
    #[new]
    #[pyo3(signature = (file, text, folder, data, modules))]
    fn new(
        file: String,
        text: String,
        folder: PathBuf,
        data: BTreeMap<String, String>,
        modules: BTreeMap<String, BTreeMap<String, Vec<String>>>,
    ) -> PyResult<Script> {
        let kind = |name: &str| {
            strata_core::trained_kind(name)
                .ok_or_else(|| PyValueError::new_err(format!("no layer has the type {name:?}")))
        };
        let mut supply = strata_core::Supply::default();
        for (name, given) in &data {
            supply.data.insert(name.clone(), kind(given)?);
        }
        for (module, names) in modules {
            let mut found = BTreeMap::new();
            for (name, given) in names {
                let given = match &given[..] {
                    [one] if one.starts_with('=') => {
                        let value = serde_json::from_str(&one[1..]);
                        let value = value.map_err(|e| PyValueError::new_err(e.to_string()))?;
                        strata_core::Given::Fixed(value)
                    }
                    [one] if one.starts_with('!') => strata_core::Given::Refused(one[1..].into()),
                    [one] => strata_core::Given::Trained(kind(one)?),
                    several => strata_core::Given::Several(
                        several.iter().map(|k| kind(k)).collect::<PyResult<_>>()?,
                    ),
                };
                found.insert(name, given);
            }
            supply.modules.insert(module, found);
        }
        let script = strata_core::Script { file, text };
        strata_core::check(script, &folder, &supply).map(Script).map_err(refuse)
    }

    /// The same model as pipes, layers and an output, as JSON.
    #[getter]
    fn recipe(&self) -> String {
        self.0.recipe.to_string()
    }

    #[getter]
    fn universe(&self) -> Option<Vec<String>> {
        self.0.universe.clone()
    }

    #[getter]
    fn through(&self) -> Option<String> {
        self.0.through.clone()
    }

    /// The trained data it uses. From Python: its module, its name, and which of a list.
    #[getter]
    fn data(&self) -> BTreeMap<String, Option<(String, String, usize)>> {
        self.0.data.clone()
    }

    /// The names it takes from each Python module.
    #[getter]
    fn python(&self) -> BTreeMap<String, Vec<String>> {
        let names = |names: &std::collections::BTreeSet<String>| names.iter().cloned().collect();
        self.0.python.iter().map(|(module, n)| (module.clone(), names(n))).collect()
    }

    fn build(
        &self,
        data: BTreeMap<String, Vec<u8>>,
        universe: Option<Vec<String>>,
        through: Option<&str>,
        all_width: Option<u64>,
        widths: BTreeMap<String, u64>,
    ) -> PyResult<Model> {
        let widths = strata_core::Widths { all: all_width, layers: widths };
        self.0.build(&data, universe, through, &widths).map(Model).map_err(refuse)
    }
}

/// The names that have a meaning of their own in a script.
#[pyfunction]
fn words() -> Vec<&'static str> {
    strata_core::words()
}

/// The type of layer that trained data is for.
#[pyfunction]
fn kind_of(data: &[u8]) -> PyResult<&'static str> {
    strata_core::Data::read(data).map(|d| d.kind()).map_err(PyValueError::new_err)
}

/// Run a command of the compiler: what it said, and its exit code. `build` compiles a script, and
/// gives the bytes of the model, or text that says what is wrong.
#[pyfunction]
fn cli(args: Vec<String>, build: Bound<PyAny>) -> (String, u8) {
    let run = |order: strata_core::Order| -> PyResult<Result<strata_core::Model, String>> {
        let widths = order.widths;
        let data: BTreeMap<String, std::borrow::Cow<[u8]>> = order
            .data
            .iter()
            .map(|(name, bytes)| (name.clone(), bytes.as_slice().into()))
            .collect();
        let given = (order.file, data, order.universe, order.through, widths.all, widths.layers);
        let done = build.call1(given)?;
        if let Ok(problem) = done.extract::<String>() {
            return Ok(Err(problem));
        }
        let model = strata_core::Model::from_bytes(done.extract::<&[u8]>()?);
        Ok(model.map_err(|problems| problems.to_string()))
    };
    let said = strata_core::cli_with("strata", &args, &|order| Ok(run(order)??));
    (said.text, said.code)
}

/// Read and check a .sco file.
#[pyfunction]
fn load(path: PathBuf) -> PyResult<Model> {
    let bytes =
        std::fs::read(&path).map_err(|e| PyOSError::new_err(format!("{}: {e}", path.display())))?;
    strata_core::Model::from_bytes(&bytes).map(Model).map_err(refuse)
}

/// The same from bytes already in memory.
#[pyfunction]
fn from_bytes(bytes: &[u8]) -> PyResult<Model> {
    strata_core::Model::from_bytes(bytes).map(Model).map_err(refuse)
}

/// Run an ONNX network by itself. `values` is symbols x bars x features, one after another.
#[pyfunction]
fn run_network(
    onnx: &[u8],
    values: PyReadonlyArray1<f32>,
    mask: Vec<bool>,
    history: Option<usize>,
    features: usize,
    together: bool,
) -> PyResult<Vec<f64>> {
    let shape = Shape { symbols: mask.len(), history, features, together };
    let network = Network::from_onnx(onnx).map_err(PyValueError::new_err)?;
    let values = values.as_array().to_vec();
    network.try_out(shape, &values, &mask).map_err(PyValueError::new_err)
}

/// A recipe as JSON, with the layers of its blocks in their place.
#[pyfunction]
fn expand(recipe: &str) -> PyResult<String> {
    strata_core::expand(recipe).map_err(refuse)
}

/// The syntax tree of a script as JSON, for the tests that compare it with Python's.
#[pyfunction]
fn _syntax(script: &str) -> PyResult<String> {
    strata_core::syntax_of("script", script).map_err(refuse)
}

#[pymodule]
fn _strata(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<Model>()?;
    m.add_class::<Script>()?;
    m.add_function(wrap_pyfunction!(kind_of, m)?)?;
    m.add_function(wrap_pyfunction!(words, m)?)?;
    m.add_function(wrap_pyfunction!(build, m)?)?;
    m.add_function(wrap_pyfunction!(expand, m)?)?;
    m.add_function(wrap_pyfunction!(cli, m)?)?;
    m.add_function(wrap_pyfunction!(_syntax, m)?)?;
    m.add_function(wrap_pyfunction!(load, m)?)?;
    m.add_function(wrap_pyfunction!(run_network, m)?)?;
    m.add_function(wrap_pyfunction!(from_bytes, m)?)
}
