//! The command line: `stratac`, and `strata compile` in the harness.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};

use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};

use crate::{Checked, Data, Group, IfMissing, Model, Per, Script, Supply, Widths};

/// Compile layered trading models, and look inside them.
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Compile a script, or a recipe in TOML, with its trained data into one .sco file.
    Compile {
        /// NAME.strata, or NAME.toml.
        file: PathBuf,
        /// What a layer was trained to: LightGBM text, a linear model as JSON, or an ONNX network.
        /// Repeat for more.
        #[arg(long, value_name = "NAME=FILE")]
        data: Vec<String>,
        /// Text file of the symbols it trades, instead of those in the script.
        #[arg(long)]
        universe: Option<PathBuf>,
        /// Last day of data it was trained on, YYYY-MM-DD, instead of the one in the script.
        #[arg(long)]
        through: Option<String>,
        /// Round results to 32 bits: of every layer (32), or of one (NAME=32). Repeat for more.
        /// Without it they keep what the recipe says, or 64.
        #[arg(long, value_name = "[LAYER=]BITS")]
        width: Vec<String>,
        /// Where to write it; NAME.sco here by default, with the name of the model.
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Check a script without compiling it.
    Check {
        /// NAME.strata
        file: PathBuf,
    },
    /// List the layer types a recipe can use.
    Layers,
    /// Print the built-in names of scripts for editors: save it as __builtins__.pyi.
    Stubs,
    /// Check a .sco file and describe it.
    Show {
        file: PathBuf,
        /// Print the whole description.
        #[arg(long)]
        json: bool,
    },
}

/// What a command said, and its exit code. Anything but zero is trouble, meant for stderr.
pub struct Said {
    pub text: String,
    pub code: u8,
}

/// A script to compile, and what the command line says about it.
pub struct Order {
    pub file: PathBuf,
    pub data: BTreeMap<String, Vec<u8>>,
    pub universe: Option<Vec<String>>,
    pub through: Option<String>,
    pub widths: Widths,
}

/// Compiles a script. Python has its own way, which can also run what the script imports.
pub type Build<'a> = &'a dyn Fn(Order) -> Result<Model, Box<dyn Error>>;

/// Run one command. `name` is what the program is called, and `args` is what follows it.
pub fn cli(name: &'static str, args: &[String]) -> Said {
    cli_with(name, args, &build_script)
}

/// The same, with another way to compile scripts.
pub fn cli_with(name: &'static str, args: &[String], build: Build) -> Said {
    let whole = [name.to_string()].into_iter().chain(args.iter().cloned());
    let matches = Cli::command().name(name).bin_name(name).try_get_matches_from(whole);
    let parsed = matches.and_then(|found| Cli::from_arg_matches(&found));
    let done = match parsed {
        Ok(cli) => run(cli.command, build),
        Err(usage) => {
            let code = u8::try_from(usage.exit_code()).unwrap_or(2);
            return Said { text: usage.render().to_string(), code };
        }
    };
    match done {
        Ok(text) => Said { text, code: 0 },
        Err(problem) => {
            let lines = problem.to_string();
            // A line of a script goes with the problem above it.
            let mark = |line: &str| if line.starts_with(' ') { "" } else { "error: " };
            let text = lines.lines().map(|line| format!("{}{line}\n", mark(line))).collect();
            Said { text, code: 1 }
        }
    }
}

fn run(command: Command, build: Build) -> Result<String, Box<dyn Error>> {
    let mut said = String::new();
    match command {
        Command::Compile { file, data, universe, through, width, out } => {
            let mut files = BTreeMap::new();
            for pair in data {
                let (name, path) = pair.split_once('=').ok_or("--data takes NAME=FILE")?;
                if files.insert(name.to_string(), read_bytes(Path::new(path))?).is_some() {
                    return Err(format!("--data {name} is given twice").into());
                }
            }
            let split = |text: String| text.split_whitespace().map(String::from).collect();
            let symbols = universe.map(|path| read(&path)).transpose()?.map(split);
            let widths = read_widths(&width)?;
            let model = if is_script(&file) {
                build(Order { file, data: files, universe: symbols, through, widths })?
            } else {
                let symbols = symbols.ok_or("a recipe needs --universe FILE")?;
                let through = through.ok_or("a recipe needs --through YYYY-MM-DD")?;
                crate::build_with(&read(&file)?, &files, symbols, &through, &widths)?
            };
            let name = &model.recipe().name;
            let out = match out {
                Some(out) => out,
                None if name.contains(['/', '\\']) => return Err("say where with --out".into()),
                None => format!("{name}.sco").into(),
            };
            crate::write(&out, &model.to_bytes())?;
            said = summary(&model);
            writeln!(said, "wrote   {}", out.display())?;
        }
        Command::Check { file } => {
            if !is_script(&file) {
                return Err(format!("{}: only scripts can be checked", file.display()).into());
            }
            said = about(&file, &read_script(&file, &Supply::default())?);
        }
        Command::Layers => {
            for (name, about) in crate::layer_types() {
                writeln!(said, "{name:<20}{about}")?;
            }
        }
        Command::Stubs => said = crate::stubs(),
        Command::Show { file, json } => {
            let bytes = fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
            let model = Model::from_bytes(&bytes)?;
            if json {
                writeln!(said, "{}", serde_json::to_string_pretty(&model.to_json())?)?;
            } else {
                said = summary(&model);
            }
        }
    }
    Ok(said)
}

fn is_script(file: &Path) -> bool {
    file.extension().is_some_and(|e| e == "strata")
}

fn build_script(order: Order) -> Result<Model, Box<dyn Error>> {
    let mut supply = Supply::default();
    for (name, bytes) in &order.data {
        let data = Data::read(bytes).map_err(|e| format!("data {name:?}: {e}"))?;
        supply.data.insert(name.clone(), data.kind());
    }
    let script = read_script(&order.file, &supply)?;
    let through = order.through.as_deref();
    Ok(script.build(&order.data, order.universe, through, &order.widths)?)
}

fn read_script(file: &Path, supply: &Supply) -> Result<Checked, Box<dyn Error>> {
    let script = Script { file: file.display().to_string(), text: read(file)? };
    Ok(crate::check(script, file.parent().unwrap_or(Path::new("")), supply)?)
}

/// What checking a script found.
fn about(file: &Path, script: &Checked) -> String {
    let count = script.recipe["layers"].as_object().map_or(0, |l| l.len());
    let layers = if count == 1 { "layer" } else { "layers" };
    let mut said = format!("{}: no problems found in {count} {layers}\n", file.display());
    for name in &script.unused {
        said.push_str(&format!("{name} is never called, so only its syntax was checked\n"));
    }
    if script.waits {
        let modules: Vec<_> = script.python.keys().map(String::as_str).collect();
        let modules = modules.join(", ");
        said.push_str(&format!("what comes from {modules} is checked when compiling\n"));
    }
    said
}

fn read_widths(given: &[String]) -> Result<Widths, String> {
    let mut widths = Widths::default();
    for text in given {
        let (layer, bits) = match text.split_once('=') {
            Some((layer, bits)) => (Some(layer), bits),
            None => (None, text.as_str()),
        };
        let bits = bits.parse().map_err(|_| format!("--width {text}: use 32 or 64"))?;
        let repeated = match layer {
            Some(layer) => widths.layers.insert(layer.to_string(), bits).is_some(),
            None => widths.all.replace(bits).is_some(),
        };
        if repeated {
            return Err(format!("--width {text}: it is given twice"));
        }
    }
    Ok(widths)
}

fn read_bytes(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn read(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// What a model needs and does, in a few lines.
pub fn summary(model: &Model) -> String {
    let mut said = String::new();
    let mut line = |text: String| {
        said.push_str(&text);
        said.push('\n');
    };
    let (recipe, plan) = (model.recipe(), model.plan());
    let count = model.universe().len();
    line(format!("{}, trained through {}, {count} symbols", recipe.name, model.through()));
    let flat = recipe.flat_from.as_ref().map_or(String::new(), |f| format!(", flat from {f}"));
    line(format!("decides {}{flat}", recipe.decide));
    for (name, pipe) in &recipe.pipes {
        let missing = match pipe.if_missing {
            IfMissing::Wait => "wait",
            IfMissing::SkipSymbol => "skip the symbol",
            IfMissing::SkipDecision => "skip the decision",
            IfMissing::Blank => "leave it blank",
        };
        let per = if pipe.per == Per::Symbol { "per symbol" } else { "for the market" };
        let age = pipe.max_age.as_ref().map_or(String::new(), |a| format!(" or older than {a}"));
        line(format!("pipe    {name}: {} {per}, {}", pipe.fields.join(", "), pipe.every));
        let needs = match plan.pipes[name].sessions {
            None => String::new(),
            Some(0) => ", and all of the session".into(),
            Some(n) => format!(", and all of the session and the {n} before"),
        };
        line(format!("          needs {} bars{needs}", plan.pipes[name].bars));
        line(format!("          if missing{age}: {missing}"));
        line(format!("          feeds {}", plan.pipes[name].feeds.join(", ")));
    }
    line(format!("layers  {} -> weights", plan.order.join(" -> ")));
    for (name, group) in &recipe.groups {
        let about = match group {
            Group::Symbols(symbols) if symbols.len() > 8 => format!("{} symbols", symbols.len()),
            Group::Symbols(symbols) => symbols.join(", "),
            Group::Except(rest) => format!("all but {}", rest.except.list().join(", ")),
        };
        line(format!("group   {name}: {about}"));
    }
    for (name, saved) in &recipe.memory {
        let per = if saved.per == Per::Symbol { "per symbol" } else { "for the market" };
        let count = plan.memory[name];
        line(format!("memory  {name}: {} {per}, of the last {count} decisions", saved.layer));
    }
    for (name, data) in model.data() {
        line(format!("data    {name}: {}", data.about()));
    }
    said
}
