//! Comparing some symbols and not others, and several strategies in one model.

use std::collections::BTreeMap;

use strata::{Feed, Memory, Model, Outcome};

mod common;
use common::build;

const NAN: f64 = f64::NAN;
const SYMBOLS: [&str; 5] = ["A", "B", "C", "D", "ETF"];

fn model(recipe: &str) -> Result<Model, String> {
    let head = "name = \"t\"\ndecide = \"daily at close+5m\"\noutput.weights = \"w\"\n\
                pipes.p = { fields = [\"x\", \"sector\"], per = \"symbol\", every = \"1D\", \
                gaps = \"keep\", if_missing = \"blank\" }\n";
    let symbols = SYMBOLS.map(String::from).to_vec();
    let model = build(&format!("{head}{recipe}"), &BTreeMap::new(), symbols, "2024-06-28");
    model.map_err(|e| e.to_string())
}

/// `x` has a row for each day; the sectors stay the same.
fn run(model: &Model, x: &[[f64; 5]], sector: [f64; 5], memory: &Memory) -> Outcome {
    let (x, sectors) = (x.concat(), sector.repeat(x.len()));
    let rows = sectors.len() / 5;
    let fields = BTreeMap::from([("x".to_string(), &x[..]), ("sector".to_string(), &sectors)]);
    let feeds = BTreeMap::from([("p".to_string(), Feed { rows, fields, session: &[] })]);
    model.run(&feeds, memory).unwrap()
}

fn same(found: &[f64], wanted: &[f64]) {
    let close = |(a, b): (&f64, &f64)| (a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-12;
    assert!(
        found.len() == wanted.len() && found.iter().zip(wanted).all(close),
        "{found:?}, not {wanted:?}"
    );
}

const USES_ALL: &str = r#"
[groups]
etfs = ["ETF"]
stocks = { except = "etfs" }
[layers]
w = { type = "weights", of = "all" }
"#;

/// The newest values of a layer `v`, whatever it takes.
fn layer(definition: &str, x: &[[f64; 5]], sector: [f64; 5]) -> Vec<f64> {
    let all = "all = { type = \"formula\", of = [\"v\", \"p.x\", \"p.sector\", \"group.etfs\", \
               \"group.stocks\"], value = \"0 * (v + p.x + p.sector + group.etfs + group.stocks)\" }";
    let model = model(&format!("{USES_ALL}v = {{ {definition} }}\n{all}\n")).unwrap();
    run(&model, x, sector, &Memory::default()).layers["v"].clone()
}

const X: [f64; 5] = [1.0, 2.0, 3.0, 8.0, 100.0];
const SECTORS: [f64; 5] = [7.0, 9.0, 7.0, 9.0, NAN];

#[test]
fn only_some_symbols_are_compared() {
    let of = |text: &str| layer(text, &[X], SECTORS);
    same(&of(r#"type = "place", of = "p.x""#), &[5.0, 4.0, 3.0, 2.0, 1.0]);
    let stocks = r#"of = "p.x", among = "group.stocks""#;
    same(&of(&format!("type = \"place\", {stocks}")), &[4.0, 3.0, 2.0, 1.0, NAN]);
    same(&of(&format!("type = \"rank\", {stocks}")), &[-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0, NAN]);
    same(&of(&format!("type = \"market_mean\", {stocks}")), &[3.5]);
    same(&of(&format!("type = \"market_max\", {stocks}")), &[8.0]);
    same(&of(&format!("type = \"market_min\", {stocks}")), &[1.0]);
    same(&of(&format!("type = \"market_count\", {stocks}")), &[4.0]);
    // One symbol alone gives its own value to the whole market.
    same(&of(r#"type = "market_sum", of = "p.x", among = "group.etfs""#), &[100.0]);
    // Any layer can say who takes part, not only a group.
    same(&of(r#"type = "market_sum", of = "p.x", among = "p.sector""#), &[14.0]);
}

#[test]
fn symbols_are_compared_with_their_own_kind() {
    let of = |text: &str| layer(text, &[X], SECTORS);
    let sector = r#"of = "p.x", by = "p.sector""#;
    // A symbol without a sector belongs to none.
    same(&of(&format!("type = \"place\", {sector}")), &[2.0, 2.0, 1.0, 1.0, NAN]);
    same(&of(&format!("type = \"market_mean\", {sector}")), &[2.0, 5.0, 2.0, 5.0, NAN]);
    same(&of(&format!("type = \"rank_share\", {sector}")), &[0.5, 0.5, 1.0, 1.0, NAN]);
    let both = format!("type = \"market_sum\", {sector}, among = \"group.etfs\"");
    same(&of(&both), &[NAN; 5]);
}

#[test]
fn groups_do_not_get_in_the_way_of_looking_back() {
    let recipe = r#"
        [groups]
        etfs = ["ETF"]
        [layers]
        kept = { type = "formula", of = ["group.etfs", "p.x", "p.sector"], value = "group.etfs * p.x + 0 * p.sector" }
        index = { type = "market_sum", of = "kept", among = "group.etfs" }
        r = { type = "return", of = "index", bars = 2 }
        w = { type = "weights", of = "v" }
        v = { type = "formula", of = ["r", "p.x"], value = "r + 0 * p.x" }
    "#;
    let x = [[1.0, 1.0, 1.0, 1.0, 10.0], [1.0, 1.0, 1.0, 1.0, 11.0], [1.0, 1.0, 1.0, 1.0, 15.0]];
    let sector = [1.0; 5];
    same(&run(&model(recipe).unwrap(), &x, sector, &Memory::default()).layers["r"], &[0.5]);
}

#[test]
fn portfolios_of_a_group_leave_the_others_at_zero() {
    for (book, wanted) in [
        (r#"type = "long_short", of = "f", fraction = 0.25"#, [-0.5, 0.0, 0.0, 0.5, 0.0]),
        (
            r#"type = "capped", of = "f", cap = 0.6"#,
            [1.0 / 14.0, 2.0 / 14.0, 3.0 / 14.0, 8.0 / 14.0, 0.0],
        ),
        (r#"type = "weights", of = "f""#, [1.0, 2.0, 3.0, 8.0, 0.0]),
    ] {
        let recipe = format!(
            "[groups]\netfs = [\"ETF\"]\nstocks = {{ except = [\"etfs\"] }}\n[layers]\n\
             f = {{ type = \"formula\", of = [\"filled\", \"known\"], value = \"filled + 0 * known\" }}\n\
             filled = {{ type = \"fill\", of = \"p.x\", value = 0 }}\n\
             known = {{ type = \"fill\", of = \"p.sector\", value = 0 }}\n\
             w = {{ {book}, among = \"group.stocks\" }}\n"
        );
        let out = run(&model(&recipe).unwrap(), &[X], SECTORS, &Memory::default());
        same(&out.weights, &wanted);
    }
}

/// Two strategies, each with a record of its own returns, sized by how much they moved, and a
/// hedge in a symbol that neither of them trades.
const SLEEVES: &str = r#"
[groups]
etfs = ["ETF"]
stocks = { except = "etfs" }
[memory]
book_a = { layer = "book_a", per = "symbol", start = 0 }
book_b = { layer = "book_b", per = "symbol", start = 0 }
ret_a = { layer = "ret_a", per = "market" }
ret_b = { layer = "ret_b", per = "market" }
[layers]
r = { type = "return", of = "p.x", bars = 1 }
known = { type = "fill", of = "p.sector", value = 0 }
# Winners, and losers.
book_a = { type = "long_short", of = "up", fraction = 0.25, among = "group.stocks" }
book_b = { type = "long_short", of = "down", fraction = 0.25, among = "group.stocks" }
up = { type = "fill", of = "r", value = 0 }
down = { type = "formula", of = ["up", "known"], value = "0 * known - up" }
# What each earned since the last decision.
made_a = { type = "formula", of = ["memory.book_a", "r"], value = "memory.book_a * r" }
made_b = { type = "formula", of = ["memory.book_b", "r"], value = "memory.book_b * r" }
ret_a = { type = "market_sum", of = "made_a" }
ret_b = { type = "market_sum", of = "made_b" }
risk_a = { type = "rolling_std", of = "memory.ret_a", window = 3 }
risk_b = { type = "rolling_std", of = "memory.ret_b", window = 3 }
share_a = { type = "formula", of = ["risk_a", "risk_b"], value = "first((1 / risk_a) / (1 / risk_a + 1 / risk_b), 0.5)" }
net = { type = "formula", of = ["share_a", "book_a", "book_b", "group.etfs"], value = "if(group.etfs, -0.1, share_a * book_a + (1 - share_a) * book_b)" }
w = { type = "weights", of = "net" }
"#;

#[test]
fn several_strategies_share_one_portfolio() {
    let model = model(SLEEVES).unwrap();
    // B always wins and A always loses, by more each day; A then recovers.
    let days = [
        [100.0, 100.0, 100.0, 100.0, 50.0],
        [90.0, 110.0, 101.0, 100.0, 50.0],
        [81.0, 132.0, 101.0, 101.0, 50.0],
        [79.0, 145.2, 101.0, 101.0, 50.0],
        [80.0, 150.0, 90.0, 101.0, 50.0],
        [81.0, 151.0, 90.0, 102.0, 50.0],
    ];
    let mut memory = Memory::default();
    let mut held = [[0.0; 5]; 2];
    let mut past: Vec<[f64; 2]> = vec![];
    for (today, yesterday) in days[1..].iter().zip(&days) {
        let out = run(&model, &[*yesterday, *today], [1.0; 5], &memory);
        let r: Vec<f64> = today.iter().zip(yesterday).map(|(t, y)| t / y - 1.0).collect();
        let made = held.map(|book| book.iter().zip(&r).map(|(w, r)| w * r).sum::<f64>());
        same(&[out.layers["ret_a"][0], out.layers["ret_b"][0]], &made);

        let deviation = |i: usize| {
            let last: Vec<f64> = past.iter().rev().take(3).map(|d| d[i]).collect();
            let mean = last.iter().sum::<f64>() / 3.0;
            (last.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 2.0).sqrt()
        };
        let share = match past.len() {
            0..=2 => 0.5,
            _ => (1.0 / deviation(0)) / (1.0 / deviation(0) + 1.0 / deviation(1)),
        };
        // The best stock and the worst one, half each.
        let order = |a: &usize, b: &usize| r[*b].total_cmp(&r[*a]);
        let mut stocks = [0, 1, 2, 3];
        stocks.sort_by(order);
        let mut book = [0.0; 5];
        (book[stocks[0]], book[stocks[3]]) = (0.5, -0.5);
        held = [book, book.map(|w| 0.0 - w)];
        let mut wanted: Vec<f64> = book.iter().map(|w| share * w - (1.0 - share) * w).collect();
        wanted[4] = -0.1;
        same(&out.weights, &wanted);
        past.push(made);
        memory = out.memory;
    }
}

#[test]
fn mistakes_with_groups_are_explained() {
    for (old, new, message) in [
        ("[\"ETF\"]", "[\"SPX\"]", "does not trade \"SPX\""),
        ("[\"ETF\"]", "[]", "has no symbols"),
        ("[\"ETF\"]", "[\"ETF\", \"A\", \"B\", \"C\", \"D\"]", "no symbol is left"),
        ("except = \"etfs\"", "except = \"stocks\"", "groups that list their symbols"),
        ("among = \"group.stocks\"", "among = \"group.stock\"", "there is no \"group.stock\""),
        ("[groups]", "[groups]\nmore = [\"A\"]", "no layer uses it"),
        ("of = \"made_a\"", "of = \"made_a\", among = \"share_a\"", "not one for the market"),
        ("of = \"made_a\"", "of = \"made_a\", among = \"book_a\"", "not weights"),
        ("bars = 1", "bars = 1, among = \"group.etfs\"", "return does not take \"among\""),
        ("fraction = 0.25", "fraction = 0.25, by = \"known\"", "long_short does not take \"by\""),
        ("[layers]", "[layers]\ngroup = { type = \"log\", of = \"p.x\" }", "the name is reserved"),
    ] {
        assert!(SLEEVES.contains(old), "{old}");
        let found = model(&SLEEVES.replacen(old, new, 1)).unwrap_err();
        assert!(found.contains(message), "{new}: {found}");
    }
}
