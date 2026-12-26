//! Reference models: what scripts compile to, to the byte, and what the files do when they run.
//!
//! Each script in tests/models has a .sco file, and a .json file with the contents of that file in
//! readable form, inputs, and the results of a few decisions in a row. After a change that is meant
//! to alter them, `UPDATE_MODELS=1 cargo test --test reference` writes new ones. The difference of
//! the .json files then shows what the change does.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Once;
use std::{env, fs};

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use strata::{Data, Feed, Memory, Model, Outcome, Per, Script, Supply, Widths};

const DECISIONS: usize = 3;

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/models")
}

fn names() -> Vec<String> {
    let files = fs::read_dir(folder()).unwrap().map(|f| f.unwrap().path());
    let scripts = files.filter(|f| f.extension().is_some_and(|e| e == "strata"));
    let mut names: Vec<_> =
        scripts.map(|f| f.file_stem().unwrap().to_str().unwrap().to_string()).collect();
    names.sort();
    assert!(!names.is_empty());
    names
}

fn text(name: &str) -> String {
    fs::read_to_string(folder().join(format!("{name}.strata"))).unwrap()
}

/// What the scripts import from `training`.
fn trained() -> BTreeMap<String, Vec<u8>> {
    let trees = include_str!("data/trees.txt");
    // The same trees without the last step, which turns their sum into a probability.
    let other = trees.replace("objective=binary sigmoid:1", "objective=regression");
    assert_ne!(trees, other);
    let regime = r#"{"features": ["x", "y"], "means": [[0.4, 0.0], [-0.6, 0.3]],
        "covariances": [[[0.5, 0.1], [0.1, 0.4]], [[1.5, -0.2], [-0.2, 0.9]]],
        "transitions": [[0.9, 0.1], [0.25, 0.75]], "mean": [0.1, -0.1], "scale": [1.2, 0.8]}"#;
    let mood = r#"{"features": ["z"], "means": [[-1], [1]], "covariances": [[[1]], [[1]]],
        "transitions": [[0.8, 0.2], [0.2, 0.8]], "start": [0.3, 0.7]}"#;
    let plain = r#"{"features": ["x", "y"], "weights": [0.75, -0.3], "offset": 0.125}"#;
    let chance = r#"{"features": ["x", "y"], "weights": [2, 1], "mean": [0.1, -0.2],
        "scale": [1.5, 0.5], "sigmoid": true}"#;
    // For each symbol: the sum of all its inputs, and twice its newest one.
    let summed = code(
        "(local.set $n (i32.mul (local.get $bars) (local.get $inputs)))
         (local.set $out (f64.const 0))
         (loop $next
            (local.set $out (f64.add (local.get $out) (f64.load (local.get $in))))
            (local.set $in (i32.add (local.get $in) (i32.const 8)))
            (br_if $next (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))",
    );
    let twice = code(
        "(local.set $out (f64.mul (f64.const 2) (f64.load (local.get $in))))
         (local.set $in (i32.add (local.get $in) (i32.const 8)))",
    );
    let given: [(&str, Vec<u8>); 10] = [
        ("ranker", trees.into()),
        ("other", other.into()),
        ("regime", regime.into()),
        ("mood", mood.into()),
        ("plain", plain.into()),
        ("chance", chance.into()),
        ("moves", include_bytes!("data/change.onnx").into()),
        ("above_mean", include_bytes!("data/above-mean.onnx").into()),
        ("summed", summed),
        ("twice", twice),
    ];
    given.map(|(name, bytes)| (name.to_string(), bytes)).into()
}

/// WebAssembly that does `each` for every symbol: read at $in and move it on, leave $out.
fn code(each: &str) -> Vec<u8> {
    let text = format!(
        r#"(module
            (memory (export "memory") 1)
            (func (export "alloc") (param i32) (result i32) (i32.const 1024))
            (func (export "run")
                (param $in i32) (param $symbols i32) (param $bars i32) (param $inputs i32)
                (result i32) (local $n i32) (local $at i32) (local $out f64)
                (loop $symbol
                    {each}
                    (f64.store (local.get $at) (local.get $out))
                    (local.set $at (i32.add (local.get $at) (i32.const 8)))
                    (br_if $symbol
                        (local.tee $symbols (i32.sub (local.get $symbols) (i32.const 1)))))
                (i32.const 0)))"#
    );
    wat::parse_str(text).unwrap()
}

fn compile(name: &str) -> Model {
    let mut data = trained();
    let kind = |bytes: &Vec<u8>| Data::read(bytes).unwrap().kind();
    let supply = Supply {
        data: data.iter().map(|(name, bytes)| (name.clone(), kind(bytes))).collect(),
        ..Supply::default()
    };
    let script = Script { file: format!("{name}.strata"), text: text(name) };
    let checked = strata::check(script, &folder(), &supply).unwrap_or_else(|e| panic!("{e}"));
    data.retain(|name, _| checked.data.contains_key(name));
    checked.build(&data, None, None, &Widths::default()).unwrap_or_else(|e| panic!("{e}"))
}

/// The contents of a file, taken apart here as the comment in file.rs says, not by the library.
fn take_apart(bytes: &[u8]) -> (Value, usize) {
    let number = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) as usize;
    assert_eq!(&bytes[..8], b"\x89STRATA\n");
    assert_eq!(bytes[8..16], [3, 0, 0, 0, 0, 0, 0, 0], "format 3");
    assert_eq!(bytes[24..56], Sha256::digest(&bytes[56..])[..]);
    let contents = miniz_oxide::inflate::decompress_to_vec(&bytes[56..]).unwrap();
    assert_eq!(contents.len(), number(16));
    let length = u64::from_le_bytes(contents[..8].try_into().unwrap()) as usize;
    let about = serde_json::from_slice(&contents[8..8 + length]).unwrap();
    (about, contents.len() - 8 - length)
}

// Inputs ----------------------------------------------------------------------------------------

type Table = Vec<Vec<f64>>;

/// Made up from the names of the fields, always the same. Written with few digits.
struct Maker(u64);

impl Maker {
    /// From 0 to 1.
    fn even(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f64 / (1u64 << 24) as f64
    }

    /// Around 0, mostly within 1.
    fn number(&mut self) -> f64 {
        (0..4).map(|_| self.even()).sum::<f64>() - 2.0
    }

    fn field(&mut self, name: &str, rows: usize, columns: usize) -> Table {
        let round = |v: f64| (v * 1e4).round() / 1e4;
        let common: Vec<f64> = (0..rows).map(|_| self.number()).collect();
        let mut out = vec![];
        for (row, market) in common.iter().enumerate() {
            let value = |i: usize, me: &mut Self| match name {
                "close" | "level" | "revenue" => 100.0 + 10.0 * i as f64 + 3.0 * me.number(),
                "bid" => 99.0 + me.even(),
                "ask" => 100.5 + me.even(),
                "volume" => 1000.0 * (1.0 + me.even()),
                "r" => 0.01 * (market * (1.0 - 0.2 * i as f64) + me.number()),
                "sector" => (i % 3) as f64,
                "weight" => 0.1 * me.number(),
                "equity" => 1e5 + 1e3 * me.number(),
                "cash" => 2e4,
                "sessions" => 8000.0 + row as f64,
                "days" => 19_900.0 + row as f64 + 0.837,
                "weekday" => (row % 5) as f64,
                "day" => (1 + row % 28) as f64,
                "month" => 6.0,
                "year" => 2024.0,
                "minutes" => 395.0,
                _ => me.number(),
            };
            out.push((0..columns).map(|i| round(value(i, self))).collect());
        }
        out
    }
}

/// Inputs of every pipe, with some gaps where the model allows them.
fn make_inputs(model: &Model) -> Value {
    let mut maker = Maker(7);
    let mut pipes = Map::new();
    for (name, pipe) in &model.recipe().pipes {
        let plan = &model.plan().pipes[name];
        let sessions = plan.sessions.map_or(1, |n| n + 1);
        let rows = plan.bars.max(sessions * 12) + DECISIONS - 1 + 6;
        let columns = if pipe.per == Per::Symbol { model.universe().len() } else { 1 };
        let blank = !matches!(pipe.if_missing, strata::IfMissing::Wait) && pipe.per == Per::Symbol;
        let mut fields = Map::new();
        for field in &pipe.fields {
            let mut table = maker.field(field, rows, columns);
            if blank && pipe.from == strata::Source::Feed && field != "sector" {
                for _ in 0..rows * columns / 40 {
                    let row = (maker.even() * rows as f64) as usize;
                    let column = (maker.even() * columns as f64) as usize;
                    table[row][column] = f64::NAN;
                }
                *table[rows - 2].last_mut().unwrap() = f64::NAN; // also when it matters most
            }
            fields.insert(field.clone(), json!(table));
        }
        let session: Vec<_> = (0..rows).map(|row| row / 12).collect();
        pipes.insert(name.clone(), json!({"fields": fields, "session": session}));
    }
    pipes.into()
}

fn read_table(table: &Value) -> Table {
    let number = |v: &Value| if v.is_null() { f64::NAN } else { v.as_f64().unwrap() };
    let rows = table.as_array().unwrap().iter();
    rows.map(|row| row.as_array().unwrap().iter().map(number).collect()).collect()
}

/// Several decisions in a row, each with one more bar, and with the memory of the one before.
fn run(model: &Model, inputs: &Value) -> Vec<Outcome> {
    let mut memory = Memory::default();
    let mut outcomes: Vec<Outcome> = vec![];
    for later in (0..DECISIONS).rev() {
        let (mut values, mut sessions) = (BTreeMap::new(), BTreeMap::new());
        for (name, pipe) in inputs.as_object().unwrap() {
            let session = pipe["session"].as_array().unwrap().iter();
            let session: Vec<i64> = session.map(|s| s.as_i64().unwrap()).collect();
            let rows = session.len() - later;
            for (field, table) in pipe["fields"].as_object().unwrap() {
                let table = read_table(table)[..rows].concat();
                values.insert((name.clone(), field.clone()), table);
            }
            sessions.insert(name.clone(), session[..rows].to_vec());
        }
        let feed = |(name, session): (&String, &'_ Vec<i64>)| {
            let fields = values.iter().filter(|((pipe, _), _)| pipe == name);
            let fields = fields.map(|((_, field), table)| (field.clone(), &table[..])).collect();
            (name.clone(), (session.len(), fields))
        };
        let made: BTreeMap<String, (usize, BTreeMap<String, &[f64]>)> =
            sessions.iter().map(feed).collect();
        let feeds = made
            .into_iter()
            .map(|(name, (rows, fields))| {
                let session = &sessions[&name][..];
                (name, Feed { rows, fields, session })
            })
            .collect();
        let outcome = model.run(&feeds, &memory).unwrap();
        memory = outcome.memory.clone();
        outcomes.push(outcome);
    }
    outcomes
}

fn show(outcome: &Outcome) -> Value {
    let memory: Value = serde_json::from_str(&outcome.memory.to_text()).unwrap();
    json!({
        "active": outcome.active,
        "weights": outcome.weights,
        "layers": outcome.layers,
        "memory": memory,
    })
}

// Tests -----------------------------------------------------------------------------------------

static UPDATE: Once = Once::new();

fn files(name: &str) -> (Vec<u8>, Value) {
    if env::var_os("UPDATE_MODELS").is_some() {
        UPDATE.call_once(|| names().iter().for_each(|name| update(name)));
    }
    let read = |ending: &str| {
        let path = folder().join(format!("{name}.{ending}"));
        fs::read(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"))
    };
    (read("sco"), serde_json::from_slice(&read("json")).unwrap())
}

fn update(name: &str) {
    let model = compile(name);
    let (bytes, inputs) = (model.to_bytes(), make_inputs(&model));
    let decisions: Vec<_> = run(&model, &inputs).iter().map(show).collect();
    let (contents, _) = take_apart(&bytes);
    let wanted = json!({"contents": contents, "inputs": inputs, "decisions": decisions});
    fs::write(folder().join(format!("{name}.sco")), &bytes).unwrap();
    fs::write(folder().join(format!("{name}.json")), pretty(&wanted, 0) + "\n").unwrap();
}

/// One line for each list of plain values, so that tables stay readable.
fn pretty(value: &Value, depth: usize) -> String {
    let plain = |v: &Value| !v.is_array() && !v.is_object();
    let (open, close, parts): (_, _, Vec<String>) = match value {
        Value::Object(map) if !map.is_empty() => {
            let part = |(k, v): (&String, &Value)| format!("{k:?}: {}", pretty(v, depth + 1));
            ("{", "}", map.iter().map(part).collect())
        }
        Value::Array(list) if !list.iter().all(plain) => {
            ("[", "]", list.iter().map(|v| pretty(v, depth + 1)).collect())
        }
        _ => return value.to_string(),
    };
    let indent = " ".repeat(depth + 1);
    let end = " ".repeat(depth);
    format!("{open}\n{indent}{}\n{end}{close}", parts.join(&format!(",\n{indent}")))
}

/// The first place where two values differ. Numbers may be apart by `within`, relative to 1 or to
/// their size.
fn difference(found: &Value, wanted: &Value, within: f64) -> Option<String> {
    let deeper = |at: String, a: &Value, b: &Value| {
        difference(a, b, within)
            .map(|d| format!("{at}{}{d}", if d.starts_with(':') { "" } else { "." }))
    };
    match (found, wanted) {
        (Value::Object(a), Value::Object(b)) if a.keys().eq(b.keys()) => {
            a.iter().find_map(|(k, v)| deeper(k.clone(), v, &b[k]))
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            a.iter().zip(b).enumerate().find_map(|(i, (a, b))| deeper(i.to_string(), a, b))
        }
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            let apart = (a - b).abs() / b.abs().max(1.0);
            (a != b && apart > within).then(|| format!(": {a:?}, not {b:?}"))
        }
        _ => (found != wanted).then(|| format!(": {found}, not {wanted}")),
    }
}

#[test]
fn scripts_compile_to_exactly_these_files() {
    for name in names() {
        let (file, wanted) = files(&name);
        let (contents, _) = take_apart(&file);
        assert_eq!(difference(&contents, &wanted["contents"], 0.0), None, "{name}");
        let model = compile(&name);
        let bytes = model.to_bytes();
        // What differs, rather than only that something does.
        assert_eq!(difference(&take_apart(&bytes).0, &contents, 0.0), None, "{name}");
        assert!(bytes == file, "{name}: the trained numbers or the packing differ");
        assert!(
            Model::from_bytes(&file).unwrap().to_bytes() == file,
            "{name}: read and written again"
        );
    }
}

#[test]
fn files_give_these_results() {
    for name in names() {
        let (file, wanted) = files(&name);
        let model = Model::from_bytes(&file).unwrap();
        // Systems differ in the last digits of functions such as exp. Networks have 32 bits, and use
        // the vector instructions of the processor, which round differently.
        let networks = model.data().values().any(|d| matches!(d, Data::Network(_)));
        let within = if networks { 1e-5 } else { 1e-9 };
        let found: Vec<_> = run(&model, &wanted["inputs"]).iter().map(show).collect();
        assert_eq!(difference(&json!(found), &wanted["decisions"], within), None, "{name}");
    }
}

#[test]
fn the_contents_are_all_there_is() {
    for name in names() {
        let (contents, data) = take_apart(&files(&name).0);
        let parts = contents["data"].as_array().unwrap().iter();
        let lengths: usize = parts.map(|p| p["length"].as_u64().unwrap() as usize).sum();
        assert_eq!(lengths, data, "{name}");
    }
}

/// A result that is missing or 0 everywhere would test nothing.
#[test]
fn every_layer_has_a_result() {
    for name in names() {
        let (_, wanted) = files(&name);
        let decisions = wanted["decisions"].as_array().unwrap();
        for layer in decisions[0]["layers"].as_object().unwrap().keys() {
            let values = |d: &Value| d["layers"][layer].as_array().unwrap().clone();
            let mut all = decisions.iter().flat_map(values);
            assert!(all.any(|v| v.as_f64().is_some_and(|v| v != 0.0)), "{name}: {layer}");
        }
    }
}

#[test]
fn every_function_and_every_kind_of_trained_model_is_there() {
    let split = |text: String| -> Vec<String> {
        let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        text.split(|c| !word(c)).map(String::from).collect()
    };
    let used: BTreeSet<String> = names().iter().flat_map(|name| split(text(name))).collect();
    let is_used = |word: &&str| *word == "memory" || used.contains(*word); // a reserved word only
    let absent: Vec<_> = strata::words().into_iter().filter(|w| !is_used(w)).collect();
    assert!(absent.is_empty(), "no script in tests/models uses {absent:?}");
    let kinds: BTreeSet<_> = names()
        .iter()
        .flat_map(|name| Model::from_bytes(&files(name).0).unwrap().data().clone().into_values())
        .map(|data| data.kind())
        .collect();
    assert_eq!(kinds, ["trees", "linear", "network", "states", "custom"].into());
}
