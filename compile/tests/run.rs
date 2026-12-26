//! What each layer computes, on data small enough to check by hand.

use std::collections::BTreeMap;

use serde_json::Value;
use strata::{Feed, Forest, Memory, Model, Outcome, Widths};

mod common;
use common::{build, build_with};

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
    model.run(&feeds, &Memory::default()).unwrap()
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
fn an_older_bar_never_takes_the_place_of_the_newest() {
    let recipe = |fields: &str, layer: &str| {
        format!(
            "name = \"t\"\ndecide = \"daily at close\"\noutput.weights = \"w\"\n\
             [pipes.p]\nfields = [{fields}]\nper = \"symbol\"\nevery = \"1D\"\n\
             if_missing = \"blank\"\n[layers]\nx = {{ {layer} }}\n\
             w = {{ type = \"weights\", of = \"x\" }}\n"
        )
    };
    let symbols = || ["AAA", "BBB", "CCC"].map(String::from).to_vec();
    let nan = f64::NAN;
    // BBB has a gap in the middle, which is skipped, and CCC has nothing for the newest bar.
    let rows = [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, nan, 4.0], [6.0, 8.0, nan]];
    let layer = "type = \"return\", of = \"p.a\", bars = 1";
    let model = build(&recipe("\"a\"", layer), &BTreeMap::new(), symbols(), "2024-06-28");
    let model = model.unwrap();
    // The same however much history there is.
    for from in 0..2 {
        let a = rows[from..].concat();
        let fields = BTreeMap::from([("a".to_string(), &a[..])]);
        let feed = Feed { rows: 4 - from, fields, session: &[] };
        let feeds = BTreeMap::from([("p".to_string(), feed)]);
        let outcome = model.run(&feeds, &Memory::default()).unwrap();
        assert_eq!(outcome.active, [true; 3]);
        same(&outcome.layers["x"], &[1.0, 3.0, nan]);
        same(&outcome.weights, &[1.0, 3.0, 0.0]);
    }
    // What did arrive of the newest bar is used.
    let layer = "type = \"formula\", of = [\"p.a\", \"p.b\"], value = \"first(p.b, p.a)\"";
    let model = build(&recipe("\"a\", \"b\"", layer), &BTreeMap::new(), symbols(), "2024-06-28");
    let (a, b) = ([1.0, 2.0, 3.0, 4.0, 5.0, nan], [10.0, 20.0, 30.0, 40.0, nan, nan]);
    let fields = BTreeMap::from([("a".to_string(), &a[..]), ("b".to_string(), &b[..])]);
    let feeds = BTreeMap::from([("p".to_string(), Feed { rows: 2, fields, session: &[] })]);
    let outcome = model.unwrap().run(&feeds, &Memory::default()).unwrap();
    same(&outcome.layers["x"], &[40.0, 5.0, nan]);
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
        model.run(&feeds, &Memory::default()).map_err(|e| e.to_string())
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

/// Layers `v` and `w` on one pipe that keeps its gaps, and the weights held now.
fn keep(layers: &str, rows: &[[f64; 3]], held: [f64; 3]) -> Outcome {
    let recipe = format!(
        "name = \"t\"\ndecide = \"every 5 sessions at close+5m\"\noutput.weights = \"w\"\n\
         pipes.p = {{ fields = [\"x\"], per = \"symbol\", every = \"1D\", gaps = \"keep\" }}\n\
         pipes.now = {{ fields = [\"weight\"], per = \"symbol\", every = \"irregular\", \
         from = \"portfolio\" }}\n[layers]\n{layers}\n"
    );
    let symbols = ["A", "B", "C"].map(String::from).to_vec();
    let model = build(&recipe, &BTreeMap::new(), symbols, "2024-06-28").unwrap();
    let x = rows.concat();
    let feed = |rows, name: &str, values| Feed {
        rows,
        fields: BTreeMap::from([(name.to_string(), values)]),
        session: &[],
    };
    let feeds = BTreeMap::from([
        ("p".to_string(), feed(rows.len(), "x", &x[..])),
        ("now".to_string(), feed(1, "weight", &held[..])),
    ]);
    model.run(&feeds, &Memory::default()).unwrap()
}

const BOOK: &str = "raw = { type = \"formula\", of = [\"v\", \"now.weight\"], \
     value = \"abs(v) + 0 * now.weight\" }\n\
     w = { type = \"capped\", of = \"raw\", cap = 1.0 }";

fn kept(definition: &str, rows: &[[f64; 3]]) -> Vec<f64> {
    keep(&format!("v = {{ {definition} }}\n{BOOK}"), rows, [0.0; 3]).layers["v"].clone()
}

#[test]
fn with_gaps_kept_every_symbol_has_the_same_bars() {
    let rows = [[1.0, 10.0, NAN], [2.0, NAN, 7.0], [4.0, 40.0, 5.0]];
    same(&kept(r#"type = "lag", of = "p.x", bars = 1"#, &rows), &[2.0, NAN, 7.0]);
    same(&kept(r#"type = "return", of = "p.x", bars = 2"#, &rows), &[3.0, 3.0, NAN]);
    same(
        &kept(r#"type = "rolling_max", of = "p.x", window = 3, min_bars = 2"#, &rows),
        &[4.0, 40.0, 7.0],
    );
    same(
        &kept(r#"type = "rolling_min", of = "p.x", window = 3, min_bars = 2"#, &rows),
        &[1.0, 10.0, 5.0],
    );
    same(
        &kept(r#"type = "rolling_median", of = "p.x", window = 3, min_bars = 2"#, &rows),
        &[2.0, 25.0, 6.0],
    );
}

#[test]
fn layers_that_compare_symbols_can_be_looked_back_over() {
    let rows = [[1.0, 3.0, NAN], [2.0, 6.0, 4.0], [5.0, 5.0, 2.0]];
    let layers = |kind: &str| {
        format!(
            "m = {{ type = \"{kind}\", of = \"p.x\" }}\n\
             before = {{ type = \"lag\", of = \"m\", bars = 1 }}\n\
             v = {{ type = \"formula\", of = [\"p.x\", \"before\"], value = \"0 * p.x + before\" }}\n{BOOK}"
        )
    };
    let before = |kind| keep(&layers(kind), &rows, [0.0; 3]).layers["before"].clone();
    same(&before("market_mean"), &[4.0]);
    same(&before("market_sum"), &[12.0]);
    same(&before("market_std"), &[(8f64 / 3.0).sqrt()]);
    same(&before("place"), &[3.0, 1.0, 2.0]);
    same(&before("rank_share"), &[1.0 / 3.0, 1.0, 2.0 / 3.0]);
    same(&kept(r#"type = "place", of = "p.x""#, &rows), &[1.0, 2.0, 3.0]);
    same(&kept(r#"type = "rank_share", of = "p.x""#, &rows), &[2.5 / 3.0, 2.5 / 3.0, 1.0 / 3.0]);
    same(&kept(r#"type = "market_quantile", of = "p.x", share = 0.25"#, &rows), &[3.5]);
}

#[test]
fn lines_and_averages_that_fade() {
    // A = 1 + 2 * B until the last bar, where it is 3 above the line.
    let rows = [[3.0, 1.0, 1.0], [5.0, 2.0, 1.0], [9.0, 4.0, 1.0], [11.0, 5.0, 1.0]];
    let line = "m = { type = \"market_sum\", of = \"p.x\" }\n";
    let run = |kind: &str, window: usize| {
        let v = format!("v = {{ type = \"{kind}\", of = [\"p.x\", \"m\"], window = {window} }}");
        keep(&format!("{line}{v}\n{BOOK}"), &rows, [0.0; 3]).layers["v"].clone()
    };
    // The sums are 5, 8, 14 and 17: A rises by 2/3 of them, B by 1/3 and C not at all.
    same(&run("rolling_beta", 4), &[2.0 / 3.0, 1.0 / 3.0, 0.0]);
    same(&run("rolling_residual", 4), &[0.0, 0.0, 0.0]);
    same(&run("rolling_beta", 5), &[NAN, NAN, NAN]);
    let wilder = kept(r#"type = "wilder_mean", of = "p.x", window = 2, history = 4"#, &rows);
    same(&wilder, &[8.75, 3.875, 1.0]); // 4, then half of each new value: 6.5, 8.75
    let std = kept(r#"type = "ewm_std", of = "p.x", window = 2, decay = 0.5"#, &rows);
    same(&std, &[8f64.sqrt() / 3.0, 2f64.sqrt() / 3.0, 0.0]);
}

#[test]
fn a_drawdown_starts_from_the_oldest_level() {
    let rows = [[-0.9, 0.0, 0.1], [0.5, 0.0, 0.1], [-0.2, -0.5, 0.1]];
    same(&kept(r#"type = "drawdown", of = "p.x", window = 3"#, &rows), &[-0.2, -0.5, 0.0]);
}

#[test]
fn what_is_held_stays_until_it_drops_far_enough() {
    let layers = "in = { type = \"formula\", of = \"p.x\", value = \"if(p.x > 0, 0.34, nan)\" }\n\
        enter = { type = \"market_mean\", of = \"in\" }\n\
        v = { type = \"keep_top\", of = [\"p.x\", \"now.weight\", \"enter\", \"stay\"] }\n\
        stay = { type = \"formula\", of = \"enter\", value = \"2 * enter\" }\n\
        w = { type = \"capped\", of = \"v\", cap = 1.0 }";
    let rows = [[3.0, 2.0, 1.0]];
    same(&keep(layers, &rows, [0.0; 3]).layers["v"], &[1.0, 0.0, 0.0]);
    let out = keep(layers, &rows, [0.0, 0.5, 0.5]);
    same(&out.layers["v"], &[1.0, 1.0, 0.0]);
    same(&out.weights, &[0.5, 0.5, 0.0]);
    // Nothing below its limit, and no value means out.
    same(&keep(layers, &[[NAN, 2.0, 1.0]], [1.0, 0.0, 0.0]).layers["v"], &[0.0; 3]);
    let least = layers.replace("\"stay\"]", "\"stay\"], min_enter = 2");
    same(&keep(&least, &rows, [0.0; 3]).layers["v"], &[1.0, 1.0, 0.0]);
}

#[test]
fn weights_are_capped_and_small_changes_left_alone() {
    let capped = |settings: &str, x: [f64; 3]| {
        let w = format!(
            "v = {{ type = \"formula\", of = [\"p.x\", \"now.weight\"], value = \"p.x + 0 * now.weight\" }}\n\
             w = {{ type = \"capped\", of = \"v\", {settings} }}"
        );
        keep(&w, &[x], [0.0; 3]).weights
    };
    same(&capped("cap = 0.5", [8.0, 1.0, 1.0]), &[0.5, 0.25, 0.25]);
    same(&capped("cap = 0.3", [8.0, 1.0, 1.0]), &[0.3, 0.3, 0.3]);
    same(&capped("cap = 0.6", [8.0, NAN, -1.0]), &[0.6, 0.0, 0.0]);
    same(&capped("cap = 0.1, min_symbols = 3", [3.0, NAN, 1.0]), &[0.5, 0.0, 0.5]);
    same(&capped("cap = 0.5", [0.0, 0.0, NAN]), &[0.0, 0.0, 0.0]);

    let lazy = "new = { type = \"capped\", of = \"p.x\", cap = 1.0 }\n\
        w = { type = \"rebalance\", of = [\"new\", \"now.weight\"], least = 0.02 }";
    let x = [[0.5, 0.5, 0.0]];
    same(&keep(lazy, &x, [0.51, 0.49, 0.0]).weights, &[0.51, 0.49, 0.0]);
    same(&keep(lazy, &x, [0.53, 0.47, 0.0]).weights, &[0.5, 0.5, 0.0]);
    same(&keep(lazy, &x, [0.5, 0.49, 0.01]).weights, &[0.5, 0.5, 0.0]);
}

#[test]
fn a_budget_can_come_from_another_layer() {
    let layers = "half = { type = \"formula\", of = \"top\", value = \"top / 4\" }\n\
        top = { type = \"market_quantile\", of = \"p.x\", share = 1.0 }\n\
        v = { type = \"formula\", of = [\"p.x\", \"now.weight\"], value = \"p.x + 0 * now.weight\" }\n\
        w = { type = \"capped\", of = [\"v\", \"half\"], cap = 0.4 }";
    same(&keep(layers, &[[2.0, 1.0, 1.0]], [0.0; 3]).weights, &[0.25, 0.125, 0.125]);
}

#[test]
fn a_layer_can_round_its_results_to_32_bits() {
    let rows = [[1.0, 1.0 + 1e-9, 0.1]];
    let places = |width: &str| {
        let layers = format!(
            "narrow = {{ type = \"formula\", of = \"p.x\", value = \"p.x\"{width} }}\n\
             v = {{ type = \"rank_share\", of = \"narrow\" }}\n{BOOK}"
        );
        keep(&layers, &rows, [0.0; 3]).layers
    };
    same(&places("")["v"], &[2.0 / 3.0, 1.0, 1.0 / 3.0]);
    same(&places(", width = 64")["v"], &[2.0 / 3.0, 1.0, 1.0 / 3.0]);
    same(&places(", width = 32")["v"], &[2.5 / 3.0, 2.5 / 3.0, 1.0 / 3.0]);
    assert_eq!(places(", width = 32")["narrow"][2], f64::from(0.1f32));
}

#[test]
fn widths_can_be_chosen_when_compiling() {
    let recipe = "name = \"t\"\ndecide = \"every 1m\"\noutput.weights = \"w\"\n\
         pipes.p = { fields = [\"x\"], per = \"symbol\", every = \"1m\" }\n[layers]\n\
         a = { type = \"log\", of = \"p.x\" }\nb = { type = \"log\", of = \"a\", width = 64 }\n\
         w = { type = \"long_short\", of = \"b\", fraction = 0.4 }";
    let compile = |all, layers: &[(&str, u64)]| {
        let layers = layers.iter().map(|(name, bits)| (name.to_string(), *bits)).collect();
        let symbols = vec!["A".to_string(), "B".to_string()];
        build_with(recipe, &BTreeMap::new(), symbols, "2024-06-28", &Widths { all, layers })
    };
    let width = |all, layers: &[(&str, u64)]| {
        let model = strata::Model::from_bytes(&compile(all, layers).unwrap().to_bytes()).unwrap();
        ["a", "b"].map(|name| model.recipe().layers[name].settings.get("width").cloned())
    };
    assert_eq!(width(None, &[]), [None, Some(64.into())]);
    assert_eq!(width(Some(32), &[]), [Some(32.into()), Some(64.into())]);
    assert_eq!(width(Some(64), &[("b", 32)]), [Some(64.into()), Some(32.into())]);
    assert!(compile(None, &[("c", 32)]).unwrap_err().to_string().contains("no layer \"c\""));
    assert!(compile(Some(16), &[]).unwrap_err().to_string().contains("use 32 or 64"));
}

/// Runs one recipe on three symbols day after day, handing the memory on as text each time.
fn days(recipe: &str, x: &[[f64; 3]]) -> Vec<Outcome> {
    let model = three(recipe).unwrap();
    let mut memory = Memory::default();
    let decide = |row: &[f64; 3]| {
        let fields = BTreeMap::from([("x".to_string(), &row[..])]);
        let feeds = BTreeMap::from([("p".to_string(), Feed { rows: 1, fields, session: &[] })]);
        let out = model.run(&feeds, &memory).unwrap();
        memory = Memory::from_text(&out.memory.to_text()).unwrap();
        assert_eq!(memory, out.memory);
        out
    };
    x.iter().map(decide).collect()
}

fn three(recipe: &str) -> Result<Model, String> {
    let head = "name = \"t\"\ndecide = \"daily at close+5m\"\noutput.weights = \"w\"\n\
                pipes.p = { fields = [\"x\"], per = \"symbol\", every = \"1D\", \
                if_missing = \"blank\" }\n";
    let symbols = ["A", "B", "C"].map(String::from).to_vec();
    let model = build(&format!("{head}{recipe}"), &BTreeMap::new(), symbols, "2024-06-28");
    model.map_err(|e| e.to_string())
}

/// Sells what fell a tenth below its highest price since it was bought, and does not buy it again
/// for two decisions.
const STOP: &str = r#"
[layers]
top = { type = "formula", of = ["p.x", "memory.top", "memory.held"], value = "if(memory.held > 0, max(p.x, memory.top), p.x)" }
hit = { type = "formula", of = ["p.x", "top", "memory.held"], value = "memory.held > 0 and p.x < 0.9 * top" }
rest = { type = "formula", of = ["hit", "memory.rest"], value = "if(hit, 2, max(memory.rest - 1, 0))" }
hold = { type = "formula", of = "rest", value = "if(rest > 0, 0, 1)" }
w = { type = "weights", of = "third" }
third = { type = "formula", of = "hold", value = "hold / 3" }
[memory]
top = { layer = "top", per = "symbol" }
held = { layer = "hold", per = "symbol", start = 0 }
rest = { layer = "rest", per = "symbol", start = 0 }
"#;

#[test]
fn a_model_remembers_what_it_saved() {
    let prices = [
        [10.0, 10.0, 10.0],
        [20.0, 10.0, 9.5],
        [17.0, 10.0, 8.9], // A fell from 20, and C from 10
        [30.0, 10.0, 8.9],
        [30.0, 10.0, 8.9], // both have rested
        [28.0, 10.0, 8.9], // A counts from 30 now, not from 20
    ];
    let third = 1.0 / 3.0;
    let wanted = [
        [third, third, third],
        [third, third, third],
        [0.0, third, 0.0],
        [0.0, third, 0.0],
        [third, third, third],
        [third, third, third],
    ];
    for (found, wanted) in days(STOP, &prices).iter().zip(wanted) {
        same(&found.weights, &wanted);
    }
}

#[test]
fn past_decisions_are_the_bars_of_the_memory() {
    let recipe = r#"
        [layers]
        total = { type = "market_sum", of = "p.x" }
        highest = { type = "rolling_max", of = "memory.total", window = 3, min_bars = 1 }
        before = { type = "lag", of = "memory.total", bars = 1 }
        v = { type = "formula", of = ["highest", "before", "p.x"], value = "0 * first(highest, before, p.x)" }
        w = { type = "weights", of = "v" }
        [memory]
        total = { layer = "total", per = "market", start = 100 }
    "#;
    let rows = [1.0, 5.0, 2.0, 3.0, 1.0].map(|v| [v, 0.0, 0.0]);
    let found = days(recipe, &rows);
    let of = |name: &str| found.iter().map(|o| o.layers[name][0]).collect::<Vec<_>>();
    same(&of("highest"), &[100.0, 100.0, 100.0, 5.0, 5.0]);
    same(&of("before"), &[NAN, 100.0, 1.0, 5.0, 2.0]);
    let text = found[4].memory.to_text();
    assert_eq!(text, r#"{"symbols":["A","B","C"],"values":{"total":[[2.0],[3.0],[1.0]]}}"#);
}

#[test]
fn memory_follows_symbols_to_another_version_and_forgets_what_does_not_fit() {
    let recipe = |per: &str, layer: &str| {
        format!(
            "name = \"t\"\ndecide = \"daily at close+5m\"\noutput.weights = \"w\"\n\
             pipes.p = {{ fields = [\"x\"], per = \"symbol\", every = \"1D\" }}\n\
             memory.m = {{ layer = \"{layer}\", per = \"{per}\", start = -1 }}\n[layers]\n\
             all = {{ type = \"market_sum\", of = \"p.x\" }}\n\
             v = {{ type = \"formula\", of = [\"p.x\", \"all\", \"memory.m\"], \
             value = \"0 * (p.x + all) + memory.m\" }}\n\
             one = {{ type = \"formula\", of = \"p.x\", value = \"p.x\" }}\n\
             w = {{ type = \"weights\", of = \"keep\" }}\n\
             keep = {{ type = \"formula\", of = [\"v\", \"one\"], value = \"v + 0 * one\" }}\n"
        )
    };
    let run = |recipe: &str, symbols: &[&str], x: &[f64], memory: &Memory| {
        let symbols = symbols.iter().map(|s| s.to_string()).collect();
        let model = build(recipe, &BTreeMap::new(), symbols, "2024-06-28").unwrap();
        let fields = BTreeMap::from([("x".to_string(), x)]);
        let feeds = BTreeMap::from([("p".to_string(), Feed { rows: 1, fields, session: &[] })]);
        model.run(&feeds, memory).unwrap()
    };
    let own = recipe("symbol", "one");
    let first = run(&own, &["A", "B"], &[7.0, 8.0], &Memory::default());
    same(&first.layers["v"], &[-1.0, -1.0]);
    let moved = run(&own, &["C", "B", "A"], &[1.0, 2.0, 3.0], &first.memory);
    same(&moved.layers["v"], &[-1.0, 8.0, 7.0]);
    let other = run(&recipe("market", "all"), &["A", "B"], &[1.0, 2.0], &first.memory);
    same(&other.layers["v"], &[-1.0, -1.0]);
    assert!(Memory::from_text("{}").is_err());
}

#[test]
fn mistakes_with_memory_are_explained() {
    for (old, new, message) in [
        ("layer = \"rest\"", "layer = \"rests\"", "there is no layer \"rests\""),
        (
            "rest = { layer = \"rest\", per = \"symbol\"",
            "rest = { layer = \"rest\", per = \"market\"",
            "gives one per symbol",
        ),
        ("\"memory.rest\"", "\"memory.rst\"", "nothing is saved as \"memory.rst\""),
        ("[memory]", "[memory]\nmore = { layer = \"top\", per = \"symbol\" }", "no layer uses it"),
        ("[layers]", "[layers]\nmemory = { type = \"log\", of = \"p.x\" }", "the name is reserved"),
        (
            r#"{ type = "formula", of = "hold", value = "hold / 3" }"#,
            r#"{ type = "lag", of = "memory.held", bars = 1, within = "session" }"#,
            "has no sessions",
        ),
    ] {
        assert!(STOP.contains(old), "{old}");
        let found = three(&STOP.replacen(old, new, 1)).unwrap_err();
        assert!(found.contains(message), "{new}: {found}");
    }
}

#[test]
fn formulas_that_replace_missing_values_can_go_into_a_portfolio() {
    let with = |formula: &str| {
        three(&format!(
            "memory.v = {{ layer = \"v\", per = \"symbol\", start = 0 }}\n[layers]\n\
             v = {{ type = \"formula\", of = [\"p.x\", \"memory.v\"], value = \"{formula}\" }}\n\
             w = {{ type = \"long_short\", of = \"v\", fraction = 0.4 }}\n"
        ))
    };
    for formula in [
        "first(p.x, memory.v, 0)",
        "p.x > memory.v",
        "missing(p.x) + missing(memory.v)",
        "2 * sum(p.x, memory.v, 1)",
        "count(p.x, memory.v)",
    ] {
        assert!(with(formula).is_ok(), "{formula}");
    }
    for formula in [
        "first(p.x, memory.v)",
        "first(p.x, 0) + memory.v",
        "first(memory.v, 0) + p.x",
        "if(p.x > 0, memory.v, 0)",
        "first(p.x, memory.v, nan)",
    ] {
        assert!(with(formula).unwrap_err().contains("or the memory reaches it"), "{formula}");
    }
}

#[test]
fn pipes_that_the_harness_fills_have_fixed_fields() {
    let with = |pipe: &str| {
        three(
            &format!(
                "pipes.own = {{ {pipe} }}\n[layers]\nv = {{ type = \"formula\", \
             of = [\"p.x\", \"own.F\"], value = \"p.x + own.F\" }}\n\
             w = {{ type = \"weights\", of = \"v\" }}\n"
            )
            .replace('F', if pipe.contains("equity") { "equity" } else { "sessions" }),
        )
    };
    let form = "every = \"irregular\", per = \"market\"";
    assert!(with(&format!("fields = [\"sessions\"], from = \"clock\", {form}")).is_ok());
    assert!(with(&format!("fields = [\"equity\"], from = \"portfolio\", {form}")).is_ok());
    for (pipe, message) in [
        ("fields = [\"sessions\"], from = \"portfolio\", every = \"irregular\", per = \"market\"", "has no field \"sessions\""),
        ("fields = [\"sessions\"], from = \"clock\", every = \"irregular\", per = \"symbol\"", "sessions, minutes"),
        ("fields = [\"sessions\"], from = \"clock\", every = \"1D\", per = \"market\"", "goes with every"),
    ] {
        let found = with(pipe).unwrap_err();
        assert!(found.contains(message), "{found}");
    }
}
