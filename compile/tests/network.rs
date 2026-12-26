//! Linear models and neural networks. tests/data/networks.py says what each network computes.

use std::collections::BTreeMap;

use strata::{Feed, Memory, Model, Outcome};

mod common;
use common::build;

const NAN: f64 = f64::NAN;
const CHANGE: &[u8] = include_bytes!("data/change.onnx");
const ABOVE_MEAN: &[u8] = include_bytes!("data/above-mean.onnx");
const MIXED: &[u8] = include_bytes!("data/mixed.onnx");

fn compile(layer: &str, data: &[(&str, &[u8])]) -> Result<Model, String> {
    let blank = if layer.contains("fill") { "if_missing = \"blank\"," } else { "" };
    let recipe = format!(
        "name = \"t\"\ndecide = \"every 1m\"\noutput.weights = \"w\"\n\
         pipes.p = {{ fields = [\"x\", \"y\"], per = \"symbol\", {blank} every = \"1m\" }}\n\
         [layers]\n{layer}\nw = {{ type = \"long_short\", of = \"v\", fraction = 0.4 }}\n"
    );
    let data = data.iter().map(|(name, bytes)| (name.to_string(), bytes.to_vec())).collect();
    let symbols = ["A", "B", "C"].map(String::from).to_vec();
    build(&recipe, &data, symbols, "2024-06-28").map_err(|e| e.to_string())
}

fn run(model: &Model, x: &[[f64; 3]], y: &[[f64; 3]]) -> Outcome {
    let (x, y, rows) = (x.concat(), y.concat(), x.len());
    let fields = BTreeMap::from([("x".into(), &x[..]), ("y".into(), &y[..])]);
    let feeds = BTreeMap::from([("p".to_string(), Feed { rows, fields, session: &[] })]);
    model.run(&feeds, &Memory::default()).unwrap()
}

fn same(found: &[f64], wanted: &[f64]) {
    let close = |(a, b): (&f64, &f64)| (a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-5;
    assert!(
        found.len() == wanted.len() && found.iter().zip(wanted).all(close),
        "{found:?}, not {wanted:?}"
    );
}

const OLDER: &str = r#"v = { type = "network", of = ["p.x", "p.y"], history = 3, data = "n" }"#;
const TOGETHER: &str = r#"s = { type = "difference", of = ["p.x", "p.y"] }
v = { type = "network", of = "s", symbols = "together", data = "n" }"#;

#[test]
fn a_network_sees_each_symbols_history_oldest_first() {
    let model = compile(OLDER, &[("n", CHANGE)]).unwrap();
    assert_eq!(model.plan().pipes["p"].bars, 3);
    // B has only two bars, so nothing comes out for it, and it is given no weight.
    let x = [[1.0, NAN, 5.0], [2.0, 2.0, 5.0], [4.0, 3.0, 4.0]];
    let out = run(&model, &x, &[[0.0; 3], [0.0; 3], [0.1, 0.2, 0.3]]);
    same(&out.layers["v"], &[4.0, NAN, 2.0]);
    same(&out.weights, &[0.0; 3]);
}

#[test]
fn a_network_can_see_all_symbols_and_who_takes_part() {
    let model = compile(TOGETHER, &[("n", ABOVE_MEAN)]).unwrap();
    let out = run(&model, &[[1.0, 2.0, 6.0]], &[[0.0; 3]]);
    same(&out.layers["v"], &[-4.0, -2.0, 6.0]);
    same(&out.weights, &[-0.5, 0.0, 0.5]);
    let out = run(&model, &[[1.0, NAN, 6.0]], &[[0.0; 3]]); // B sits out of the mean too
    same(&out.layers["v"], &[-5.0, NAN, 5.0]);
}

#[test]
fn a_linear_model_is_a_weighted_sum() {
    let layer = r#"v = { type = "linear", of = ["p.x", "p.y"], data = ["l", "m"] }"#;
    let l = br#"{"features": ["a", "b"], "weights": [2, -1], "offset": 1}"#;
    let m = br#"{"features": ["a", "b"], "weights": [2, 0], "mean": [1, 0], "scale": [4, 1]}"#;
    let model = compile(layer, &[("l", l), ("m", m)]).unwrap();
    let out = run(&model, &[[1.0, 3.0, 5.0]], &[[0.0, 1.0, 2.0]]);
    same(&out.layers["v"], &[1.5, 3.5, 5.5]);
    let again = Model::from_bytes(&model.to_bytes()).unwrap();
    assert_eq!(again, model);
    let one = br#"{"features": ["a", "b"], "weights": [1, 1], "sigmoid": true}"#;
    let model = compile(&layer.replace("[\"l\", \"m\"]", "\"l\""), &[("l", one)]).unwrap();
    same(&run(&model, &[[0.0; 3]], &[[0.0; 3]]).layers["v"], &[0.5; 3]);
}

#[test]
fn fill_replaces_missing_values() {
    let layer = r#"r = { type = "return", of = "p.x", bars = 1 }
f = { type = "fill", of = "r", value = -1 }
y = { type = "fill", of = "p.y", value = 0 }
v = { type = "difference", of = ["f", "y"] }"#;
    let model = compile(layer, &[]).unwrap();
    let out = run(&model, &[[1.0, NAN, 1.0], [2.0, 1.0, 4.0]], &[[1.0; 3], [1.0; 3]]);
    same(&out.layers["v"], &[0.0, -2.0, 2.0]);
}

#[test]
fn a_file_keeps_the_network_but_nothing_about_where_it_came_from() {
    let notes = |bytes: &[u8]| bytes.windows(11).any(|w| w == b"networks.py");
    assert!(notes(CHANGE)); // the exporter wrote the path of the source file
    let model = compile(OLDER, &[("n", CHANGE)]).unwrap();
    let strata::Data::Network(network) = &model.data()["n"] else { panic!() };
    assert!(!notes(&network.to_bytes()));
    let again = Model::from_bytes(&model.to_bytes()).unwrap();
    assert_eq!((again.to_bytes(), &again), (model.to_bytes(), &model));
    let (x, y) = ([[1.0, 2.0, 3.0], [2.0; 3], [4.0; 3]], [[0.1; 3]; 3]);
    assert_eq!(run(&again, &x, &y), run(&model, &x, &y));
}

#[test]
fn what_does_not_fit_is_refused() {
    let wrong = |layer: &str, data: &[u8]| compile(layer, &[("n", data)]).unwrap_err();
    let one_by_one = TOGETHER.replace("symbols = \"together\", ", "");
    for (layer, data, message) in [
        (OLDER.replace(", \"p.y\"", ", \"p.x\", \"p.y\""), CHANGE, "takes 2 features"),
        (OLDER.replace("history = 3", "history = 4"), CHANGE, "exported for 3 bars, not 4"),
        (OLDER.replace("history = 3, ", ""), CHANGE, "has 3 dimensions"),
        (OLDER.replace("history = 3", "history = 0"), CHANGE, "from 1 to"),
        (
            OLDER.replace("\"network\"", "\"trees\"").replace("history = 3, ", ""),
            CHANGE,
            "type \"network\"",
        ),
        (TOGETHER.replace("\"together\"", "\"all\""), ABOVE_MEAN, "use \"together\""),
        (one_by_one.clone(), ABOVE_MEAN, "has 3 dimensions"),
        (one_by_one, MIXED, "one symbol's values change another's"),
        (OLDER.into(), b"what is this", "not a LightGBM model, a linear model"),
        (OLDER.into(), &CHANGE[..CHANGE.len() / 2], "ONNX"),
        (OLDER.into(), b"{\"features\": [], \"weights\": []}", "without repeats"),
        (OLDER.into(), b"{\"features\": [\"a\"], \"weights\": [1, 2]}", "one number for each"),
        (OLDER.into(), b"{\"features\": [\"a\"], \"weights\": [1], \"scale\": [0]}", "above 0"),
    ] {
        let problem = wrong(&layer, data);
        assert!(problem.contains(message), "{problem:?} should say {message:?}");
    }
}

#[test]
fn a_network_with_another_symbol_count_is_refused() {
    let recipe = "name = \"t\"\ndecide = \"every 1m\"\noutput.weights = \"w\"\n\
        pipes.p = { fields = [\"x\"], per = \"symbol\", every = \"1m\" }\n[layers]\n\
        v = { type = \"network\", of = \"p.x\", symbols = \"together\", data = \"n\" }\n\
        w = { type = \"long_short\", of = \"v\", fraction = 0.4 }\n";
    let data = BTreeMap::from([("n".to_string(), ABOVE_MEAN.to_vec())]);
    let symbols = ["A", "B"].map(String::from).to_vec();
    let problem = build(recipe, &data, symbols, "2024-06-28").unwrap_err().to_string();
    assert!(problem.contains("exported for 3 symbols, not 2"), "{problem}");
}
