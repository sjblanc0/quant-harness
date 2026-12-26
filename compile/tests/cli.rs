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
    let (recipe, trees) = (format!("{data}day.toml"), format!("trees={data}trees.txt"));
    let (symbols, out) = (path("symbols"), path("day.sco"));
    let mut args = vec!["compile", &recipe, "--data", &trees, "--universe", &symbols];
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
    std::fs::remove_dir_all(&folder).unwrap();

    assert!(run(&["layers"]).text.contains("rolling_mean"));
    let missing = run(&["show", "/no/such.sco"]);
    assert!(missing.code == 1 && missing.text.starts_with("error: /no/such.sco"));
    let script = run(&["show", &recipe]);
    assert!(script.code == 1 && script.text.contains("run `strata compile` on it first"));
    let usage = run(&["compile"]);
    assert!(usage.code == 2 && usage.text.contains("strata compile"), "{}", usage.text);
    assert_eq!(run(&["--help"]).code, 0);
}
