//! What each layer computes, on data small enough to check by hand.

use std::collections::BTreeMap;

use serde_json::Value;
use strata::{build, Feed, Forest, Outcome};

const NAN: f64 = f64::NAN;

/// Rows of bars for symbols A, B and C, run through one recipe.
fn run(layers: &str, rows: &[[f64; 3]], session: &[i64]) -> Outcome {
    let recipe = format!(
        "name = \"t\"\ndecide = \"every 1m\"\noutput.weights = \"w\"\n\
         pipes.p = {{ fields = [\"x\"], per = \"symbol\", every = \"1m\" }}\n[layers]\n{layers}\n"
    );
    let symbols = ["A", "B", "C"].map(String::from).to_vec();
    let model = build(&recipe, &BTreeMap::new(), symbols, "2024-06-28").unwrap();
    let x = rows.concat();
    let fields = BTreeMap::from([("x".to_string(), &x[..])]);
    let feeds = BTreeMap::from([("p".to_string(), Feed { rows: rows.len(), fields, session })]);
    model.run(&feeds).unwrap()
}

/// The newest values of one layer.
fn layer(definition: &str, rows: &[[f64; 3]], session: &[i64]) -> Vec<f64> {
    let layers = format!(
        "v = {{ {definition} }}\nw = {{ type = \"long_short\", of = \"v\", fraction = 0.4 }}"
    );
    run(&layers, rows, session).layers["v"].clone()
}

fn same(found: &[f64], wanted: &[f64]) {
    let close = |(a, b): (&f64, &f64)| (a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-12;
    assert!(
        found.len() == wanted.len() && found.iter().zip(wanted).all(close),
        "{found:?}, not {wanted:?}"
    );
}

#[test]
fn looking_back_counts_a_symbols_own_bars_and_can_stay_in_the_session() {
    // B has no bar in the third row; C has only just begun.
    let rows = [[1.0, 10.0, NAN], [2.0, 20.0, NAN], [4.0, NAN, NAN], [8.0, 40.0, 5.0]];
    same(&layer(r#"type = "return", of = "p.x", bars = 2"#, &rows, &[]), &[3.0, 3.0, NAN]);
    let today = [0, 1, 1, 1];
    same(
        &layer(r#"type = "return", of = "p.x", bars = 2, within = "session""#, &rows, &today),
        &[3.0, NAN, NAN],
    );
    same(
        &layer(r#"type = "return", of = "p.x", bars = 1, within = "session""#, &rows, &today),
        &[1.0, 1.0, NAN],
    );
}

#[test]
fn rolling_layers() {
    let rows = [[100.0, 7.0, NAN], [1.0, 2.0, NAN], [2.0, 4.0, 3.0], [6.0, 9.0, 5.0]];
    same(&layer(r#"type = "rolling_sum", of = "p.x", window = 3"#, &rows, &[]), &[9.0, 15.0, NAN]);
    same(
        &layer(r#"type = "rolling_mean", of = "p.x", window = 3, min_bars = 2"#, &rows, &[]),
        &[3.0, 5.0, 4.0],
    );
    same(
        &layer(r#"type = "rolling_std", of = "p.x", window = 3"#, &rows, &[]),
        &[7f64.sqrt(), 13f64.sqrt(), NAN],
    );
    let short = layer(
        r#"type = "rolling_sum", of = "p.x", window = 4, min_bars = 1, within = "session""#,
        &rows,
        &[0, 0, 1, 1],
    );
    same(&short, &[8.0, 13.0, 8.0]);
}

#[test]
fn layers_that_read_whole_sessions() {
    let rows = [
        [1.0, 1.0, NAN],
        [3.0, 1.0, NAN],
        [10.0, 2.0, 4.0],
        [5.0, 3.0, 1.0],
        [7.0, NAN, 1.0],
        [2.0, 6.0, 1.0],
    ];
    let session = [1, 1, 2, 3, 3, 3];
    same(&layer(r#"type = "session_sum", of = "p.x""#, &rows, &session), &[14.0, 9.0, 3.0]);
    same(&layer(r#"type = "session_bar", of = "p.x""#, &rows, &session), &[2.0, 1.0, 2.0]);
    let past = r#"type = "past_sessions_mean", of = "p.x", sessions = 2"#;
    same(&layer(past, &rows, &session), &[6.0, 1.5, NAN]); // each session counts once
}

#[test]
fn layers_that_combine_or_compare() {
    let rows = [[2.0, 4.0, 4.0], [1.0, 3.0, 3.0]];
    same(&layer(r#"type = "log", of = "p.x""#, &rows, &[]), &[0.0, 3f64.ln(), 3f64.ln()]);
    same(&layer(r#"type = "log1p", of = "p.x""#, &rows, &[]), &[2f64.ln(), 4f64.ln(), 4f64.ln()]);
    same(&layer(r#"type = "ratio", of = ["p.x", "p.x"]"#, &rows, &[]), &[1.0; 3]);
    same(&layer(r#"type = "rank", of = "p.x""#, &rows, &[]), &[-1.0, 0.5, 0.5]);
    let layers = r#"
        m = { type = "market_mean", of = "p.x" }
        v = { type = "difference", of = ["p.x", "m"] }
        w = { type = "long_short", of = "v", fraction = 0.4 }"#;
    let out = run(layers, &rows, &[]);
    same(&out.layers["m"], &[7.0 / 3.0]);
    same(&out.layers["v"], &[-4.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0]);
    same(&out.weights, &[-0.5, 0.5, 0.0]); // equal scores keep the order of the universe
}

#[test]
fn symbols_without_the_newest_bar_sit_out() {
    let rows = [[1.0, 2.0, 9.0], [1.0, 2.0, NAN]];
    let out = run(
        r#"r = { type = "rank", of = "p.x" }
        w = { type = "long_short", of = "r", fraction = 0.5 }"#,
        &rows,
        &[],
    );
    assert_eq!(out.active, [true, true, false]);
    same(&out.layers["r"], &[-1.0, 1.0, NAN]);
    same(&out.weights, &[-0.5, 0.5, NAN]);
}

#[test]
fn too_few_symbols_hold_nothing() {
    let rows = [[1.0, 2.0, 3.0]];
    let weights = |more: &str| {
        run(&format!("r = {{ type = \"rank\", of = \"p.x\" }}\nw = {{ type = \"long_short\", of = \"r\", {more} }}"), &rows, &[]).weights
    };
    same(&weights("fraction = 0.4, min_symbols = 4"), &[0.0; 3]);
    same(&weights("fraction = 0.3"), &[0.0; 3]);
    same(&weights("fraction = 0.4, min_symbols = 3"), &[-0.5, 0.0, 0.5]);
}

#[test]
fn trees_predict_what_lightgbm_predicts() {
    let cases: Value = serde_json::from_str(include_str!("data/lightgbm.json")).unwrap();
    for case in cases.as_array().unwrap() {
        let forest = Forest::from_lightgbm(case["trees"].as_str().unwrap()).unwrap();
        let rows = case["inputs"].as_array().unwrap();
        for (row, wanted) in rows.iter().zip(case["outputs"].as_array().unwrap()) {
            let x: Vec<f64> =
                row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap_or(NAN)).collect();
            let (found, wanted) = (forest.predict(&x), wanted.as_f64().unwrap());
            assert!(
                (found - wanted).abs() < 1e-14,
                "{}: {x:?}: {found}, not {wanted}",
                case["name"]
            );
        }
    }
}

#[test]
fn data_that_does_not_match_the_pipes_is_refused() {
    let recipe = r#"
        name = "t"
        decide = "every 1m"
        pipes.p = { fields = ["x"], per = "symbol", every = "1m" }
        layers.s = { type = "session_sum", of = "p.x" }
        layers.w = { type = "long_short", of = "s", fraction = 0.5 }
        output.weights = "w""#;
    let model =
        build(recipe, &BTreeMap::new(), vec!["A".into(), "B".into()], "2024-06-28").unwrap();
    let x = [1.0, 2.0, 3.0, 4.0];
    let attempt = |pipe: &str, field: &str, rows: usize, session: &[i64]| {
        let fields = BTreeMap::from([(field.to_string(), &x[..])]);
        let feeds = BTreeMap::from([(pipe.to_string(), Feed { rows, fields, session })]);
        model.run(&feeds).map_err(|e| e.to_string())
    };
    assert!(attempt("p", "x", 2, &[0, 0]).is_ok());
    for (found, message) in [
        (attempt("q", "x", 2, &[0, 0]), "pipe \"p\" was given no data"),
        (attempt("p", "y", 2, &[0, 0]), "field \"x\" was given no data"),
        (attempt("p", "x", 3, &[0, 0, 0]), "should be 3 by 2"),
        (attempt("p", "x", usize::MAX, &[]), "should be"),
        (attempt("p", "x", 0, &[]), "no rows"),
        (attempt("p", "x", 2, &[0]), "2 sessions"),
        (attempt("p", "x", 2, &[]), "needs a session for every row"),
    ] {
        let found = found.unwrap_err();
        assert!(found.contains(message), "{found}");
    }
}
