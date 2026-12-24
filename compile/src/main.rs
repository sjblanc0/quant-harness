use std::io::Write;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let said = strata::cli("stratac", &args);
    // Whoever reads this may stop early, as `head` does.
    let _ = match said.code {
        0 => std::io::stdout().write_all(said.text.as_bytes()),
        _ => std::io::stderr().write_all(said.text.as_bytes()),
    };
    ExitCode::from(said.code)
}
