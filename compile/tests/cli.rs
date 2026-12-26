//! The command line, as `stratac` and as `strata compile`.

use strata::{cli, Model, Said};

fn run(args: &[&str]) -> Said {
    cli("strata", &args.iter().map(|a| a.to_string()).collect::<Vec<_>>())
}

#[test]
fn compiles_describes_and_explains() {
    let folder = std::env::temp_dir().join(format!("strata-cli-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = |name: &str| folder.join(name).to_str().unwrap().to_string();
    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/");
    std::fs::write(path("symbols"), "AAA BBB CCC").unwrap();
    let (script, trees) = (format!("{data}day.strata"), format!("trees={data}trees.txt"));
    let (symbols, out) = (path("symbols"), path("day.sco"));
    let mut args = vec!["compile", &script, "--data", &trees, "--universe", &symbols];
    args.extend(["--through", "2024-06-28", "--out", &out]);

    let said = run(&args);
    assert_eq!(said.code, 0, "{}", said.text);
    assert!(said.text.contains("3 symbols") && said.text.contains("wrote"));
    let model = Model::from_bytes(&std::fs::read(&out).unwrap()).unwrap();
    assert!(said.text.starts_with(&strata::summary(&model)));
    assert_eq!(run(&["show", &out]).text, strata::summary(&model));
    assert!(run(&["show", &out, "--json"]).text.starts_with('{'));

    args.extend(["--width", "r5=32", "--width", "r5=64"]);
    let twice = run(&args);
    assert!(twice.code == 1 && twice.text.contains("given twice"), "{}", twice.text);
    assert!(run(&["layers"]).text.contains("rolling_mean"));
    let missing = run(&["show", "/no/such.sco"]);
    assert!(missing.code == 1 && missing.text.starts_with("error: /no/such.sco"));
    let source = run(&["show", &script]);
    assert!(source.code == 1 && source.text.contains("run `strata compile` on it first"));
    let toml = run(&["compile", &format!("{data}day.toml")]);
    assert!(toml.code == 1 && toml.text.contains("end in .strata"), "{}", toml.text);
    let python = run(&["compile", &script, "--universe", &symbols]);
    assert!(python.code == 1 && python.text.contains("--data"), "{}", python.text);
    let checked = run(&["check", &script]);
    assert!(checked.code == 0 && checked.text.contains("no problems"), "{}", checked.text);
    let usage = run(&["compile"]);
    assert!(usage.code == 2 && usage.text.contains("strata compile"), "{}", usage.text);
    assert_eq!(run(&["--help"]).code, 0);
    std::fs::remove_dir_all(&folder).unwrap();
}

/// A folder that is gone after the test.
struct Folder(std::path::PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let path = std::env::temp_dir().join(format!("strata-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }

    fn write(&self, name: &str, text: &str) -> String {
        std::fs::write(self.0.join(name), text).unwrap();
        self.path(name)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const SMALL: &str = "model(name=\"small\", decide=\"daily at close+5m\", universe=[\"A\", \"B\"], \
                     through=\"2024-06-28\")\n\
                     p = pipe(\"x\", per=\"symbol\", every=\"1D\", if_missing=\"blank\")\n\
                     r = rank(p.x)\n\
                     output(weights=weights(r))\n";

fn fails(args: &[&str], why: &str) {
    let said = run(args);
    assert!(said.code == 1 && said.text.starts_with("error: "), "{args:?}: {}", said.text);
    assert!(said.text.contains(why), "{args:?}: {}", said.text);
}

#[test]
fn arguments_that_make_no_sense_are_explained() {
    let folder = Folder::new("wrong");
    let (script, out) = (folder.write("small.strata", SMALL), folder.path("small.sco"));
    let data = folder.write("linear.json", r#"{"features": ["x"], "weights": [1]}"#);
    let given = format!("a={data}");
    for (more, why) in [
        (vec!["--data", "a"], "--data takes NAME=FILE"),
        (vec!["--data", "a=/nowhere"], "/nowhere: "),
        (vec!["--data", &given, "--data", &given], "--data a is given twice"),
        (vec!["--universe", "/nowhere"], "/nowhere: "),
        (vec!["--through", "June"], "through"),
        (vec!["--width", "16"], "32 or 64"),
        (vec!["--width", "wide"], "--width wide: use 32 or 64"),
        (vec!["--width", "32", "--width", "64"], "--width 64: it is given twice"),
        (vec!["--width", "r=32", "--width", "r=64"], "it is given twice"),
        (vec!["--width", "q=32"], "there is no layer \"q\""),
    ] {
        fails(&[&["compile", &script, "--out", &out], &more[..]].concat(), why);
        assert!(!std::path::Path::new(&out).exists(), "{more:?}");
    }
    fails(&["compile", "/nowhere.strata"], "/nowhere.strata: ");
    fails(&["check", &folder.path("small.sco")], "this is compiled already");
    fails(&["show", &script], "this is text, not a compiled model");
}

#[test]
fn widths_can_be_chosen_for_every_layer_or_one() {
    let folder = Folder::new("width");
    let (script, out) = (folder.write("small.strata", SMALL), folder.path("small.sco"));
    let width = |more: &[&str], layer: &str| {
        let said = run(&[&["compile", &script, "--out", &out], more].concat());
        assert_eq!(said.code, 0, "{}", said.text);
        let model = Model::from_bytes(&std::fs::read(&out).unwrap()).unwrap();
        model.recipe().layers[layer].settings.get("width").and_then(|w| w.as_u64())
    };
    assert_eq!(width(&[], "r"), None);
    assert_eq!(width(&["--width", "32"], "r"), Some(32));
    assert_eq!(width(&["--width", "32", "--width", "r=64"], "r"), Some(64));
    assert_eq!(width(&["--width", "r=32"], "weights"), None);
}

#[test]
fn a_summary_says_all_that_a_model_needs() {
    let folder = Folder::new("summary");
    let text = r#"model(name="s", decide="daily at close+5m", flat_from="close-1m",
      universe=["A", "B"], through="2024-06-28")
p = pipe("x", per="symbol", every="1m", if_missing="skip_symbol")
m = pipe("y", per="market", every="1D", if_missing="skip_decision")
q = pipe("z", per="symbol", every="irregular", max_age="9D", if_missing="blank")
near = 0.5 * session_sum(p.x) + 0.5 * first(previous(near), 0) + group("B")
output(weights=weights(near + m.y + first(q.z, 0)))
"#;
    let (script, out) = (folder.write("s.strata", text), folder.path("s.sco"));
    let said = run(&["compile", &script, "-o", &out]);
    assert_eq!(said.code, 0, "{}", said.text);
    let shown = run(&["show", &out]).text;
    for line in [
        "s, trained through 2024-06-28, 2 symbols",
        "decides daily at close+5m, flat from close-1m",
        "pipe    p: x per symbol, 1m",
        "needs 1 bars, and all of the session",
        "if missing: skip the symbol",
        "pipe    m: y for the market, 1D",
        "if missing: skip the decision",
        "if missing or older than 9D: leave it blank",
        "group   group: B",
        "memory  near: near per symbol, of the last 1 decisions",
    ] {
        assert!(shown.contains(line), "{line}\n\n{shown}");
    }
    let json: serde_json::Value =
        serde_json::from_str(&run(&["show", &out, "--json"]).text).unwrap();
    assert_eq!(json["recipe"]["name"], "s");
}

#[test]
fn checking_tells_what_is_left_for_later() {
    let folder = Folder::new("check");
    let text = format!("from training import ranker\n{SMALL}").replace("rank(p.x)", "ranker(p.x)");
    let script = folder.write("s.strata", &format!("{text}def spare(x): return x\n"));
    let said = run(&["check", &script]);
    assert_eq!(said.code, 0, "{}", said.text);
    assert!(said.text.contains("what comes from training is checked when compiling"));
    assert!(said.text.contains("spare is never called, so only its syntax was checked"));
    fails(&["compile", &script], "imports training from Python");
}

#[test]
fn lists_and_declarations() {
    let layers = run(&["layers"]).text;
    assert!(layers.lines().any(|l| l.starts_with("rank ") && l.contains("place among")));
    assert!(layers.lines().any(|l| l.starts_with("change ")) && !layers.contains("\nreturn "));
    assert!(run(&["stubs"]).text.contains("def rank("));
}
