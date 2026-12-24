use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use strata::{IfMissing, Model, Per, Widths};

/// Compile layered trading models, and look inside them.
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Check a recipe and write it, with its trained data, as one .strata file.
    Build {
        recipe: PathBuf,
        /// What a layer was trained to: LightGBM text, a linear model as JSON, or an ONNX network.
        /// Repeat for more.
        #[arg(long, value_name = "NAME=FILE")]
        data: Vec<String>,
        /// Text file of the symbols it trades.
        #[arg(long)]
        universe: PathBuf,
        /// Last day of data it was trained on, YYYY-MM-DD.
        #[arg(long)]
        through: String,
        /// Round results to 32 bits: of every layer (32), or of one (NAME=32). Repeat for more.
        /// Without it they keep what the recipe says, or 64.
        #[arg(long, value_name = "[LAYER=]BITS")]
        width: Vec<String>,
        #[arg(long)]
        out: PathBuf,
    },
    /// List the layer types a recipe can use.
    Layers,
    /// Check a .strata file and describe it.
    Show {
        file: PathBuf,
        /// Print the whole description.
        #[arg(long)]
        json: bool,
    },
}

fn main() -> ExitCode {
    match run(Cli::parse().command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(problem) => {
            for line in problem.to_string().lines() {
                eprintln!("error: {line}");
            }
            ExitCode::FAILURE
        }
    }
}

fn run(command: Command) -> Result<(), Box<dyn Error>> {
    match command {
        Command::Build { recipe, data, universe, through, width, out } => {
            let mut files = BTreeMap::new();
            for pair in data {
                let (name, path) = pair.split_once('=').ok_or("--data takes NAME=FILE")?;
                if files.insert(name.to_string(), read_bytes(Path::new(path))?).is_some() {
                    return Err(format!("--data {name} is given twice").into());
                }
            }
            let symbols = read(&universe)?.split_whitespace().map(String::from).collect();
            let widths = read_widths(&width)?;
            let recipe = read(&recipe)?;
            let model = strata::build_with(&recipe, &files, symbols, &through, &widths)?;
            strata::write(&out, &model.to_bytes())?;
            print(&model);
            println!("wrote   {}", out.display());
        }
        Command::Layers => {
            for (name, about) in strata::layer_types() {
                println!("{name:<20}{about}");
            }
        }
        Command::Show { file, json } => {
            let bytes = fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
            let model = Model::from_bytes(&bytes)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&model.to_json())?);
            } else {
                print(&model);
            }
        }
    }
    Ok(())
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

fn print(model: &Model) {
    let (recipe, plan) = (model.recipe(), model.plan());
    let count = model.universe().len();
    println!("{}, trained through {}, {count} symbols", recipe.name, model.through());
    let flat = recipe.flat_from.as_ref().map_or(String::new(), |f| format!(", flat from {f}"));
    println!("decides {}{flat}", recipe.decide);
    for (name, pipe) in &recipe.pipes {
        let missing = match pipe.if_missing {
            IfMissing::Wait => "wait",
            IfMissing::SkipSymbol => "skip the symbol",
            IfMissing::SkipDecision => "skip the decision",
            IfMissing::Blank => "leave it blank",
        };
        let per = if pipe.per == Per::Symbol { "per symbol" } else { "for the market" };
        let age = pipe.max_age.as_ref().map_or(String::new(), |a| format!(" or older than {a}"));
        println!("pipe    {name}: {} {per}, {}", pipe.fields.join(", "), pipe.every);
        let needs = match plan.pipes[name].sessions {
            None => String::new(),
            Some(0) => ", and all of the session".into(),
            Some(n) => format!(", and all of the session and the {n} before"),
        };
        println!("          needs {} bars{needs}", plan.pipes[name].bars);
        println!("          if missing{age}: {missing}");
        println!("          feeds {}", plan.pipes[name].feeds.join(", "));
    }
    println!("layers  {} -> weights", plan.order.join(" -> "));
    for (name, data) in model.data() {
        println!("data    {name}: {}", data.about());
    }
}
