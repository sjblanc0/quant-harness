//! From recipe to file and back, and every way that should fail.

use std::collections::BTreeMap;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use strata::{build, Forest, Model, Transform};

const RECIPE: &str = include_str!("data/day.toml");
const TREES: &str = include_str!("data/trees.txt");

fn compile_with(recipe: &str, trees: &str) -> Result<Model, String> {
    let data = BTreeMap::from([("trees".to_string(), trees.as_bytes().to_vec())]);
    let symbols = ["AAA", "BBB", "BRK.B"].map(String::from).to_vec();
    build(recipe, &data, symbols, "2024-06-28").map_err(|e| e.to_string())
}

fn day() -> Model {
    compile_with(RECIPE, TREES).unwrap()
}

/// The problems with the recipe after one change.
fn wrong(old: &str, new: &str) -> String {
    assert!(RECIPE.contains(old), "{old}");
    compile_with(&RECIPE.replace(old, new), TREES).expect_err(new)
}

#[test]
fn a_file_gives_back_the_model_and_always_the_same_bytes() {
    let model = day();
    let bytes = model.to_bytes();
    assert_eq!(Model::from_bytes(&bytes).unwrap(), model);
    assert_eq!(day().to_bytes(), bytes);
}

#[test]
fn the_compiler_works_out_history_order_and_what_each_pipe_feeds() {
    let model = day();
    let plan = model.plan();
    // r30 needs 31 bars. rolling_std needs 20 of r5, the oldest of which looks 5 further back.
    assert_eq!(plan.pipes["bars"].bars, 31);
    let longer = compile_with(&RECIPE.replace("window = 20", "window = 40"), TREES).unwrap();
    assert_eq!(longer.plan().pipes["bars"].bars, 45);
    assert_eq!(plan.pipes["quotes"].bars, 1);
    assert_eq!(plan.pipes["quotes"].feeds, ["spread", "score", "book"]);
    let place = |name: &str| plan.order.iter().position(|n| n == name).unwrap();
    assert!(place("r5") < place("rank5") && place("rank5") < place("score"));
    assert_eq!(plan.order.last().unwrap(), "book");
}

#[test]
fn trees_come_through_exactly() {
    let forest = Forest::from_lightgbm(TREES).unwrap();
    assert_eq!(forest.features, ["r5", "r30", "wild", "volume", "rank5", "spread"]);
    assert_eq!((forest.trees.len(), forest.transform), (4, Transform::Sigmoid(1.0)));
    let line = TREES.lines().find(|l| l.starts_with("leaf_value=")).unwrap();
    let leaves: Vec<f64> = line[11..].split(' ').map(|v| v.parse().unwrap()).collect();
    assert_eq!(forest.trees[0].leaf, leaves);
    assert_eq!(Forest::from_bytes(&forest.to_bytes()).unwrap(), forest);
}

#[test]
fn mistakes_in_a_recipe_are_named() {
    for (old, new, message) in [
        ("rolling_std", "rolling_sdt", "there is no layer type \"rolling_sdt\""),
        ("of = \"r5\", window", "of = \"r6\", window", "there is no pipe or layer \"r6\""),
        ("of = \"bars.volume\"", "of = \"bars.vol\"", "pipe \"bars\" has no field \"vol\""),
        ("of = \"bars.volume\"", "of = \"bars\"", "name a field"),
        (
            "\"close\", \"volume\"",
            "\"close\", \"volume\", \"low\"",
            "no layer uses its field \"low\"",
        ),
        ("of = \"quotes\"", "of = \"bars\"", "pipe \"bars\" has no field \"bid\""),
        ("of = \"quotes\"", "of = \"r5\"", "takes a whole pipe with bid and ask"),
        ("weights = \"book\"", "weights = \"score\"", "layer \"book\": nothing uses it"),
        ("fraction = 0.2", "fraction = 0.6", "up to 0.5"),
        ("bars = 5", "bars = 0", "use a whole number from 1"),
        ("bars = 5", "bars = 5, lag = 1", "return has no setting \"lag\"; it has bars, within"),
        ("window = 20", "window = 20, min_bars = 21", "min_bars is more than window"),
        ("window = 20", "window = 20, within = \"day\"", "use \"session\""),
        ("decide =", "flat_from = \"noon\"\ndecide =", "flat_from"),
        (
            "\"rolling_std\", of = \"r5\", window = 20",
            "\"session_sum\", of = \"r5\"",
            "takes a pipe's field",
        ),
        (
            "\"rolling_std\", of = \"r5\"",
            "\"rolling_std\", of = \"rank5\"",
            "only has a newest value",
        ),
        (", bars = 5", "", "return needs \"bars\""),
        (", data = \"trees\"", "", "trees needs data"),
        ("fraction = 0.2", "fraction = 0.2, data = \"trees\"", "long_short does not take data"),
        ("data = \"trees\"", "data = \"tree\"", "no data was given for \"tree\""),
        ("\"spread\"]", "\"spread\", \"volume\"]", "trained on 6 features, but \"of\" lists 7"),
        ("\"r5\", \"r30\", \"wild\"", "\"r30\", \"r5\", \"wild\"", "another order than trained"),
        ("every 30m from", "every 30 from", "decide"),
        ("if_missing =", "max_age = \"2m\"\nif_missing =", "max_age is for irregular data"),
        ("per = \"symbol\"", "per = \"stock\"", "stock"),
        ("if_missing", "if_mising", "if_mising"),
        ("name = \"day-1\"", "name = \"../day\"", "is not a name"),
        (
            "[layers]",
            "[layers]\nbars = { type = \"rank\", of = \"r5\" }",
            "a layer has the same name",
        ),
    ] {
        let found = wrong(old, new);
        assert!(found.contains(message), "{new}: {found}");
    }
}

#[test]
fn all_mistakes_are_reported_at_once() {
    assert!(wrong("fraction = 0.2", "fraction = ").starts_with("recipe, line 23: "));
    let recipe = RECIPE.replace("bars = 5", "bars = 0").replace("fraction = 0.2", "fraction = 9");
    assert_eq!(compile_with(&recipe, TREES).unwrap_err().lines().count(), 2);
}

#[test]
fn inputs_of_the_wrong_kind_are_refused() {
    let circle = wrong("of = \"bars.close\", bars = 5", "of = \"wild\", bars = 5");
    assert!(circle.contains("in a circle") && circle.contains("r5, ") && circle.contains("wild"));
    let market = RECIPE.replacen("per = \"symbol\"", "per = \"market\"", 1);
    assert!(compile_with(&market, TREES).unwrap_err().contains("rank needs one value per symbol"));
    // Irregular data has bars to look back over, but no sessions.
    let irregular = RECIPE.replacen("every = \"1m\"", "every = \"irregular\"", 1);
    assert_eq!(compile_with(&irregular, TREES).unwrap().plan().pipes["bars"].bars, 31);
    let session = irregular.replacen("bars = 5", "bars = 5, within = \"session\"", 1);
    assert!(compile_with(&session, TREES).unwrap_err().contains("is about sessions"));
    let twice = wrong("of = \"r5\" }", "of = \"book\" }");
    assert!(twice.contains("circle"));
}

#[test]
fn missing_values_stop_at_the_trees_but_may_not_reach_the_weights() {
    let blank = RECIPE.replace("skip_symbol", "blank");
    assert!(compile_with(&blank, TREES).is_ok());
    let recipe = r#"
        name = "m"
        decide = "daily at close+5m"
        pipes.q = { fields = ["bid", "ask"], per = "symbol", every = "1D", if_missing = "blank" }
        layers.s = { type = "spread_bps", of = "q" }
        layers.b = { type = "long_short", of = "s", fraction = 0.5 }
        output.weights = "b"
    "#;
    let compile = |recipe: &str| build(recipe, &BTreeMap::new(), vec!["A".into()], "2024-06-28");
    assert!(compile(recipe).unwrap_err().to_string().contains("cannot take missing values"));
    let model = compile(&recipe.replace("blank", "wait")).unwrap();
    assert_eq!(Model::from_bytes(&model.to_bytes()).unwrap(), model); // a file without data
}

#[test]
fn unsupported_or_broken_trees_are_refused() {
    let first = |key: &str| TREES.lines().find(|l| l.starts_with(key)).unwrap().to_string();
    let left = first("left_child=");
    for (old, new, message) in [
        ("num_class=1", "num_class=3", "several classes"),
        ("num_cat=0", "num_cat=1", "categorical"),
        ("is_linear=0", "is_linear=1", "linear trees"),
        ("binary sigmoid:1", "poisson", "\"poisson\" is not supported"),
        ("binary sigmoid:1", "regression sqrt", "not supported"),
        ("end of trees", "", "cut off"),
        ("num_leaves=6", "num_leaves=7", "num_leaves"),
        (&left, "left_child=0 0 0 0 0", "do not form a tree"),
        (&left, "left_child=1 2", "matching lengths"),
        ("split_feature=", "split_feature=9 ", "matching lengths"),
    ] {
        let found = compile_with(RECIPE, &TREES.replace(old, new)).expect_err(new);
        assert!(found.contains(message), "{new}: {found}");
    }
    assert!(compile_with(RECIPE, "").is_err());
}

#[test]
fn no_byte_can_change_unnoticed_and_no_part_can_be_missing() {
    let bytes = day().to_bytes();
    for i in 0..bytes.len() {
        let mut changed = bytes.clone();
        changed[i] ^= 1;
        assert!(Model::from_bytes(&changed).is_err(), "byte {i}");
        assert!(Model::from_bytes(&bytes[..i]).is_err(), "cut at {i}");
    }
    assert!(Model::from_bytes(&[&bytes[..], &[0]].concat()).is_err());
}

/// A file whose checksum is right, whatever it says.
fn forge(description: &Value, data: &[u8]) -> Vec<u8> {
    let text = serde_json::to_vec(description).unwrap();
    pack(&[&(text.len() as u64).to_le_bytes(), &text[..], data].concat(), None)
}

fn pack(contents: &[u8], length: Option<u64>) -> Vec<u8> {
    let packed = miniz_oxide::deflate::compress_to_vec(contents, 1);
    let mut out = b"\x89STRATA\n\x03\0\0\0\0\0\0\0".to_vec();
    out.extend(length.unwrap_or(contents.len() as u64).to_le_bytes());
    out.extend(Sha256::digest(&packed));
    out.extend(packed);
    out
}

#[test]
fn a_file_has_no_readable_text() {
    let bytes = day().to_bytes();
    let has = |text: &str| bytes.windows(text.len()).any(|w| w == text.as_bytes());
    assert!(has("STRATA"));
    for text in ["bars", "close", "return", "rolling_std", "BRK.B", "2024-06-28"] {
        assert!(!has(text), "{text}");
    }
}

#[test]
fn a_file_cannot_unpack_to_more_than_it_says() {
    let zeros = vec![0; 50_000_000];
    for length in [None, Some(10), Some(u64::MAX), Some(1 << 40)] {
        assert!(Model::from_bytes(&pack(&zeros, length)).is_err());
    }
}

#[test]
fn a_forged_file_passes_the_same_checks_as_a_recipe() {
    let good = day().to_json();
    let trees = Forest::from_lightgbm(TREES).unwrap().to_bytes();
    assert_eq!(Model::from_bytes(&forge(&good, &trees)).unwrap(), day());
    let change = |path: &str, value: Value| {
        let mut bad = good.clone();
        *bad.pointer_mut(path).expect(path) = value;
        Model::from_bytes(&forge(&bad, &trees)).expect_err(path).to_string()
    };
    for (path, value, message) in [
        ("/plan/pipes/bars/bars", json!(2), "does not follow from its recipe"),
        ("/plan/order", json!([]), "does not follow from its recipe"),
        ("/recipe/layers/book/fraction", json!(5), "up to 0.5"),
        ("/recipe/layers/r5/of", json!("wild"), "in a circle"),
        ("/universe", json!(["A", "A"]), "listed twice"),
        ("/universe", json!([]), "no symbols"),
        ("/through", json!("2024-06-31"), "through"),
        ("/data/0/length", json!(u64::MAX), "cut off"),
        ("/data/0/length", json!(8), "cut off"),
        ("/data/0/kind", json!("code"), "unknown kind"),
        ("/data", json!([]), "extra data"),
    ] {
        let found = change(path, value);
        assert!(found.contains(message), "{path}: {found}");
    }
}

#[test]
fn random_damage_with_right_checksums_never_crashes_the_reader() {
    let good = day().to_json();
    let trees = Forest::from_lightgbm(TREES).unwrap().to_bytes();
    let mut state = 1u64;
    let mut random = |below: usize| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as usize % below
    };
    for _ in 0..20_000 {
        let mut data = trees.clone();
        for _ in 0..=random(3) {
            let i = random(data.len());
            data[i] = [0, 1, 0x7f, 0x80, 0xff, random(256) as u8][random(6)];
        }
        data.truncate(if random(4) == 0 { random(data.len()) } else { data.len() });
        let mut description = good.clone();
        description["data"][0]["length"] = json!(data.len());
        if let Ok(model) = Model::from_bytes(&forge(&description, &data)) {
            assert_eq!(Model::from_bytes(&model.to_bytes()).unwrap(), model);
        }
    }
}
