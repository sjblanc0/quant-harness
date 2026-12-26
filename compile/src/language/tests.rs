//! What scripts are read as, what they mean, and how their mistakes are explained. The tests in
//! compile/python compare the syntax with Python's own, and the results with numpy's.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::json;

use super::tokens::{split, Token};
use super::*;
use crate::{Feed, Memory};

// Words -----------------------------------------------------------------------------------------

fn tokens(text: &str) -> Vec<Token> {
    split(text).unwrap().into_iter().map(|(token, _)| token).collect()
}

fn name(text: &str) -> Token {
    Token::Name(text.into())
}

#[test]
fn a_line_is_split_into_words() {
    use Token::*;
    let found = tokens("x = a**2 <= .5 != 1e-3  # why\n");
    let wanted = [
        name("x"),
        Sign("="),
        name("a"),
        Sign("**"),
        Whole(2),
        Sign("<="),
        Number(0.5),
        Sign("!="),
        Number(1e-3),
        Line,
        End,
    ];
    assert_eq!(found, wanted);
}

#[test]
fn indentation_opens_and_closes() {
    use Token::*;
    let wanted = [name("a"), Line, Indent, name("b"), Line, Dedent, name("c"), Line, End];
    assert_eq!(tokens("a\n\n    # odd\n  b\n\t\nc"), wanted);
    let nested = tokens("a\n b\n  c"); // everything is closed at the end
    assert_eq!(nested[nested.len() - 3..], [Dedent, Dedent, End]);
}

#[test]
fn brackets_and_backslashes_continue_a_line() {
    use Token::*;
    let wanted = [name("f"), Sign("("), name("a"), Sign(","), name("b"), Sign(")"), Line, End];
    for text in ["f(a, b)", "f(\na,  # first\n\n    b\n)", "f(a, \\\n b)", "f(a, \\\r\n b)\r\n"] {
        assert_eq!(tokens(text), wanted, "{text:?}");
    }
}

#[test]
fn places_count_characters_and_not_bytes() {
    let found = split("x = 'é'\ny = 'éé' + z").unwrap();
    let place = |word: &str| found.iter().find(|(t, _)| *t == name(word)).unwrap().1;
    assert_eq!(place("y"), Place { line: 2, column: 1 });
    assert_eq!(place("z"), Place { line: 2, column: 12 });
}

#[test]
fn text_and_its_escapes() {
    let of = |text: &str| tokens(text)[0].clone();
    assert_eq!(of(r#""a\n\t\\\"'""#), Token::Text("a\n\t\\\"'".into()));
    assert_eq!(of("'''a\n\"b\" \\\nc'''"), Token::Text("a\n\"b\" c".into()));
    assert_eq!(of("''"), Token::Text(String::new()));
}

#[test]
fn numbers_as_python_writes_them() {
    for (text, wanted) in [
        ("1_000", Token::Whole(1000)),
        ("0", Token::Whole(0)),
        ("00", Token::Whole(0)),
        ("1.", Token::Number(1.0)),
        ("1_0.5e+1", Token::Number(105.0)),
        ("9223372036854775807", Token::Whole(i64::MAX)),
    ] {
        assert_eq!(tokens(text)[0], wanted, "{text}");
    }
    for text in ["01", "1__0", "1_", "1e", "1e999", "0b1", "1x", "9223372036854775808", "1._5"] {
        assert!(split(text).unwrap_err().why.ends_with("is not a number"), "{text}");
    }
}

#[test]
fn words_that_cannot_be_read_are_explained() {
    for (text, column, why) in [
        ("x = 'a", 5, "never closed"),
        ("x = 'a\n'", 5, "not closed on its line"),
        ("x = '\\d'", 6, "for a backslash"),
        ("x = r'a'", 5, "prefix r"),
        ("x = (a]", 7, "does not close anything"),
        ("x = [a", 5, "never closed"),
        ("x = $", 5, "'$' is not expected"),
        ("x = é", 5, "letters from a to z"),
        ("x = a \\ b", 7, "nothing can follow"),
        ("\tx = 1", 1, "not tabs"),
        ("a\n    b\n  c", 3, "indented differently"),
    ] {
        let fault = split(text).unwrap_err();
        assert!(fault.why.contains(why), "{text:?}: {}", fault.why);
        assert_eq!(fault.place.column, column, "{text:?}");
    }
}

// Syntax ----------------------------------------------------------------------------------------

fn tree(text: &str) -> Value {
    serde_json::from_str(&syntax_of("t", text).unwrap()).unwrap()
}

/// An expression with every operation in brackets, so that its order can be seen.
fn order(text: &str) -> String {
    fn show(v: &Value) -> String {
        let Some(parts) = v.as_array() else { return v.to_string() };
        match (parts[0].as_str().unwrap(), &parts[1..]) {
            ("name" | "int" | "float", [v]) => v.to_string().replace('"', ""),
            ("compare", [first, rest]) => {
                let rest = rest.as_array().unwrap().iter();
                let rest = rest.map(|r| format!(" {} {}", r[0].as_str().unwrap(), show(&r[1])));
                format!("({}{})", show(first), rest.collect::<String>())
            }
            ("if", [condition, yes, no]) => {
                format!("({} if {} else {})", show(yes), show(condition), show(no))
            }
            (sign, [a]) => format!("({sign} {})", show(a)),
            (sign, [a, b]) => format!("({} {sign} {})", show(a), show(b)),
            _ => panic!("{v}"),
        }
    }
    show(&tree(&format!("x = {text}"))[0][2])
}

#[test]
fn operators_bind_as_in_python() {
    for (text, wanted) in [
        ("a + b * c - d", "((a + (b * c)) - d)"),
        ("a / b / c % d", "(((a / b) / c) % d)"),
        ("-a ** -b ** c", "(- (a ** (- (b ** c))))"),
        ("not a == b and c or d", "(((not (a == b)) and c) or d)"),
        ("a < b + 1 <= c", "(a < (b + 1) <= c)"),
        ("a if b else c if d else e", "(a if b else (c if d else e))"),
        ("(a + b) * c", "((a + b) * c)"),
        ("- + a", "(- (+ a))"),
    ] {
        assert_eq!(order(text), wanted, "{text}");
    }
}

#[test]
fn statements_become_a_tree() {
    assert_eq!(
        tree("from a.b import (c as d, e,)\n'''Text.'''\nx, y = f(1, k=[2, None],)\n"),
        json!([
            ["from", "a.b", [["c", "d"], ["e", "e"]]],
            ["say", ["text", "Text."]],
            [
                "=",
                ["x", "y"],
                ["call", ["name", "f"], [[null, ["int", 1]], ["k", ["list", [["int", 2], null]]]]]
            ],
        ])
    );
    assert_eq!(
        tree("def f(a, b=True):\n    c = a.x\n    return c, b\n"),
        json!([[
            "def",
            "f",
            [["a", null], ["b", true]],
            [["=", ["c"], [".", ["name", "a"], "x"]]],
            ["tuple", [["name", "c"], ["name", "b"]]]
        ]])
    );
}

#[test]
fn reading_goes_on_after_a_mistake() {
    let problems = syntax_of("t", "a = 1 +\nb = 2\nclass C:\n    x = [\n  1]\nd = 1 1\n");
    let problems = problems.unwrap_err().0;
    let places: Vec<_> = problems.iter().map(|p| p.split(": ").next().unwrap()).collect();
    assert_eq!(places, ["t:1:8", "t:3:1", "t:6:7"]);
}

#[test]
fn a_mark_is_below_the_mistake() {
    let fault = Fault::new(Place { line: 2, column: 7 }, "no");
    assert_eq!(fault.explain("f", "a\n  b = c\n"), "f:2:7: no\n    b = c\n        ^");
    // Of a long line only the part around it is shown.
    let long = format!("{}!{}", "a".repeat(300), "b".repeat(300));
    let said = Fault::new(Place { line: 1, column: 301 }, "no").explain("f", &long);
    let lines: Vec<&str> = said.lines().collect();
    assert!(lines[1].len() < 115 && lines[1].starts_with("    ...") && lines[1].ends_with("..."));
    assert_eq!(lines[1].find('!'), lines[2].find('^'));
    // The end of a script has no line to show.
    assert_eq!(Fault::new(Place { line: 9, column: 1 }, "no").explain("f", "a"), "f:9:1: no");
}

// Meaning ---------------------------------------------------------------------------------------

const HEAD: &str = "model(name=\"t\", decide=\"daily at close+5m\", universe=[\"A\", \"B\", \"C\"], \
                    through=\"2024-06-28\")\n\
                    p = pipe(\"x\", per=\"symbol\", every=\"1D\", gaps=\"keep\", if_missing=\"blank\")\n";

fn checked(body: &str) -> Result<Checked> {
    let text = format!("{HEAD}{body}\noutput(weights=weights(a))\n");
    check(Script { file: "t".into(), text }, Path::new("/nonexistent"), &Supply::default())
}

fn compiled(body: &str) -> Model {
    let checked = checked(body).unwrap_or_else(|e| panic!("{e}"));
    let model = checked.build(&BTreeMap::new(), None, None, &Widths::default());
    model.unwrap_or_else(|e| panic!("{e}"))
}

/// The newest values of `a`.
fn newest(body: &str, x: &[[f64; 3]]) -> Vec<f64> {
    let values = x.concat();
    let fields = BTreeMap::from([("x".to_string(), &values[..])]);
    let feeds = BTreeMap::from([("p".to_string(), Feed { rows: x.len(), fields, session: &[] })]);
    compiled(body).run(&feeds, &Memory::default()).unwrap().layers["a"].clone()
}

const X: [[f64; 3]; 3] = [[1.0, 2.0, 30.0], [3.0, 6.0, 40.0], [5.0, 1.0, 80.0]];

#[test]
fn values_get_the_names_of_the_script() {
    let recipe =
        checked("def f(x):\n    y = x * 2\n    return y + 1\na = rank(f(p.x))").unwrap().recipe;
    assert_eq!(recipe["layers"]["a"]["type"], "rank");
    assert_eq!(recipe["layers"]["a"]["of"], json!(["a.f"]));
    assert_eq!(recipe["pipes"]["p"]["fields"], json!(["x"]));
    assert_eq!(recipe["output"], json!({"weights": "weights"}));
}

#[test]
fn a_group_needs_no_name_of_its_own() {
    let found = newest("a = p.x * (not group(\"C\")) + group(\"A\", \"B\")", &X);
    assert_eq!(found, [6.0, 2.0, 0.0]);
    assert_eq!(newest("a = market_sum(p.x, among=group(\"C\")) + 0 * p.x", &X), [80.0; 3]);
    let named = "group_ = group(\"B\")\na = p.x * group_ + p.x * group(\"A\")";
    assert_eq!(newest(named, &X), [5.0, 1.0, 0.0]);
}

#[test]
fn a_pipe_needs_no_name_of_its_own() {
    let model = compiled("a = p.x + pipe(\"y\", per=\"symbol\", every=\"1D\").y");
    assert_eq!(model.recipe().pipes.keys().collect::<Vec<_>>(), ["p", "pipe"]);
}

#[test]
fn what_is_made_of_groups_can_be_looked_back_over() {
    // The mean of A and B is 1.5, 4.5 and 3.
    for among in ["not etfs", "stocks", "not etfs and stocks"] {
        let text = format!(
            "etfs = group(\"C\")\nstocks = not etfs\n_ = stocks\n\
             a = rolling_sum(market_mean(p.x, among={among}), 3) + 0 * p.x"
        );
        assert_eq!(newest(&text, &X), [9.0; 3], "{among}");
    }
    let found = newest("a = rolling_sum(p.x * (2 - group(\"C\")), 2)", &X);
    assert_eq!(found, [16.0, 14.0, 120.0]);
}

#[test]
fn mistakes_are_explained_where_they_are() {
    for (body, why) in [
        ("a = ranks(p.x)", "3:5: ranks is not defined; did you mean rank?"),
        ("a = rank(1)", "3:10: rank takes values that change"),
        ("a = p.x if p.x else 0", "3:12: p.x is one number per symbol, not a condition"),
        ("a: float = p.x", "3:2: scripts do not write types"),
        ("a = p.x\na = p.x", "4:1: a has a value since line 3"),
        ("b = p.x\na = p.x", "3:1: b is never used"),
        ("a = b\nb = p.x", "3:5: b has no value before line 4"),
        ("a = p.x * group()", "3:11: a group has at least one symbol"),
    ] {
        let said = checked(body).unwrap_err().to_string();
        assert!(said.starts_with(&format!("t:{why}")), "{body}: {said}");
    }
}

#[test]
fn problems_of_the_recipe_get_a_place_in_the_script() {
    let build = |body: &str| {
        let checked = checked(body).unwrap();
        checked.build(&BTreeMap::new(), None, None, &Widths::default()).unwrap_err().to_string()
    };
    assert!(build("a = rolling_mean(p.x, 0)").starts_with("t:3:5: layer \"a\": window = 0"));
    assert!(build("g = group(\"Z\")\na = p.x * g").starts_with("t:3:5: group \"g\""));
    // What has no place still says which script it is about.
    let known = checked("a = p.x").unwrap();
    assert_eq!(known.locate("odd".to_string().into()).0, ["t: odd"]);
}

#[test]
fn what_is_given_when_compiling_replaces_the_script() {
    let checked = checked("a = p.x").unwrap();
    let widths = Widths::default();
    let model =
        checked.build(&BTreeMap::new(), Some(vec!["Z".into()]), Some("2025-01-31"), &widths);
    let model = model.unwrap();
    assert_eq!((model.universe(), model.through()), (&["Z".to_string()][..], "2025-01-31"));
    let bare = Checked { universe: None, ..checked };
    let said = bare.build(&BTreeMap::new(), None, None, &widths).unwrap_err().to_string();
    assert!(said.contains("say universe=[...]"), "{said}");
}

// Names -----------------------------------------------------------------------------------------

#[test]
fn built_in_names_are_sorted_and_have_a_declaration() {
    let words = words();
    assert!(words.is_sorted_by(|a, b| a < b)); // which looking them up relies on
    assert!(words.iter().all(|w| functions::is_built_in(w)));
    for not in ["return", "ratio", "trees", "if", "bars", ""] {
        assert!(!functions::is_built_in(not), "{not}");
    }
    let stubs = stubs();
    for word in words.iter().filter(|w| **w != "memory") {
        let known = [format!("def {word}("), format!("\n{word}: ")];
        let python = ["abs", "max", "min", "round", "sum"].contains(word);
        assert!(python || known.iter().any(|k| stubs.contains(k)), "{word}");
    }
}

#[test]
fn layers_of_recipes_have_other_names_in_scripts() {
    assert_eq!(called("return"), Some("change"));
    assert_eq!(called("rank"), Some("rank"));
    assert_eq!(called("ratio"), None);
    assert_eq!(trained_kind("trees"), Some("trees"));
    assert_eq!(trained_kind("rank"), None);
}
