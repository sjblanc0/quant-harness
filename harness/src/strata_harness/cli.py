"""The ``strata`` command."""

from __future__ import annotations

import logging
import os
import pwd
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from rich.box import SIMPLE_HEAD
from rich.console import Console
from rich.markup import escape
from rich.progress import Progress
from rich.table import Table

from . import daemon, installed, places, settings
from .archive import show_size
from .backtest import backtest as run_backtest
from .broker import Costs
from .collector import collect as collect_feed
from .collector import wanted
from .config import ConfigError, Deployment, Workspace, _is_class, _make, newest
from .exported import SUFFIX, _strata
from .model import NoNewModel
from .notify import Notice
from .notify import build as build_notifiers
from .report import breakdown, metrics, shortfall
from .templates import FILES, SETTINGS

app = typer.Typer(
    help="Compile trading models and run them on a schedule: backtest, paper and live.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
out = Console(highlight=False)
errors = Console(stderr=True, highlight=False, markup=False)

Root = Annotated[
    Path | None,
    typer.Option(
        "--workspace",
        "-w",
        help="Workspace folder. By default this one if it is a workspace, else ~/.strata, "
        "or /etc/strata for root.",
    ),
]
Names = Annotated[list[str] | None, typer.Argument(help="Deployments; all of them by default.")]
Live = Annotated[bool, typer.Option("--live", help="Allow deployments that trade real money.")]


def main() -> None:
    try:
        app()
    except ConfigError as problem:
        errors.print(problem, style="red", soft_wrap=True)
        sys.exit(1)
    except PermissionError as problem:
        errors.print(
            f"{problem.filename}: permission denied; it may need sudo", style="red", soft_wrap=True
        )
        sys.exit(1)


def _open(folder: Path | None) -> Workspace:
    """The workspace a command is about, and the right to its records."""
    ws = Workspace(places.find(folder))
    places.step_down(ws.root)
    if ws.data.exists() and not os.access(ws.data, os.R_OK | os.W_OK | os.X_OK):
        owner = pwd.getpwuid(ws.data.stat().st_uid).pw_name
        raise ConfigError(f"{ws.data} belongs to {owner}; try again with sudo")
    return ws


def _pick(ws: Workspace, names: list[str] | None) -> list[Deployment]:
    return [ws.deployment(n) for n in names] if names else ws.deployments()


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{x:+.1%}"


def _num(x: float | None) -> str:
    return "–" if x is None else f"{x:.2f}"


def _value(x: float) -> str:
    return "–" if pd.isna(x) else f"{x:.6g}"


def _when(iso: str | None, tz) -> str:
    return "–" if not iso else f"{pd.Timestamp(iso).tz_convert(tz):%a %b %d %H:%M}"


@app.command()
def new(folder: Path) -> None:
    """Create a private workspace with a working example."""
    if folder.exists() and any(folder.iterdir()):
        raise ConfigError(f"{folder} is not empty")
    for name, text in FILES.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    out.print(f"Created [bold]{folder}[/]. Next:\n\n  cd {folder}", soft_wrap=True)
    out.print("  strata backtest example")
    out.print("  strata up -d")


@app.command()
def init(workspace: Root = None) -> None:
    """Set up the folders for yourself in ~/.strata, or as root the system's."""
    root = workspace or (places.SYSTEM if os.geteuid() == 0 else places.user())
    places.check_moved(root)
    places.prepare(root)
    for folder in (root / "deployments", root / "models"):
        folder.mkdir(exist_ok=True)
    path = root / places.SETTINGS
    if not path.exists():
        path.write_text(SETTINGS)
    data = Workspace(root).make_data()
    out.print(f"Settings, deployments and models: {root}\nData: {data}", soft_wrap=True)
    if not places.is_system(root):
        return
    try:
        owner = pwd.getpwnam("strata")
    except KeyError:
        out.print("There is no user called strata yet; the daemon should not run as root.")
        return
    os.chown(data, owner.pw_uid, owner.pw_gid)


@app.command()
def backtest(
    name: str,
    start: Annotated[str, typer.Option(help="First day.")] = "2015-01-01",
    end: Annotated[str | None, typer.Option(help="Last day; yesterday by default.")] = None,
    by: Annotated[str, typer.Option(help="Breakdown: year, quarter, month or week.")] = "year",
    model: Annotated[
        Path | None, typer.Option(help="A .sco file to use instead of the deployment's model.")
    ] = None,
    collected: Annotated[
        bool, typer.Option("--collected", help="Use the collected data instead of the feeds.")
    ] = False,
    execution: Annotated[
        str | None, typer.Option(help="A style to use instead of the deployment's, by name.")
    ] = None,
    note: Annotated[str, typer.Option(help="A remark to save with it.")] = "",
    workspace: Root = None,
) -> None:
    """Replay history on the model's own schedule, and again at twice the costs."""
    ws = _open(workspace)
    d = ws.deployment(name)
    d.collected = collected
    if execution:
        d.execution = {"use": execution}
    if model:
        if _is_class(d.model):
            raise ConfigError(f"--model is for {SUFFIX} models")
        d.model, d.refit = str(model.absolute()), {}
        d.symbols = newest(d.model, ws.root).universe
    end = end or str((pd.Timestamp.now() - pd.Timedelta("1D")).date())
    began = time.monotonic()
    built = d.build_model()
    d.check_feeds(built)
    with Progress(console=out, transient=True) as bar:
        task = bar.add_task(f"Backtesting {name}", total=1.0)
        result = run_backtest(
            built, d.build_market(built.window), start, end, d.cash,
            _make(Costs, d.costs, "costs"), d.build_limits(), warm_up=d.warm_up,
            execution=d.build_execution(),
            progress=lambda x: bar.update(task, completed=x),
        )  # fmt: skip
    per_year = d.cal.per_year
    double = metrics(result.stressed[2.0], per_year)
    used = {
        "data": d.data, "feeds": d.feeds, "costs": d.costs, "limits": d.limits, "refit": d.refit,
        "execution": d.execution, "params": d.params, "cash": d.cash, "warm_up": d.warm_up,
        "collected": collected,
    }  # fmt: skip
    about = {
        "model": str(model) if model else d.model, "symbols": len(d.symbols),
        "settings": {k: v for k, v in used.items() if v},
        "seconds": round(time.monotonic() - began, 1),
    }  # fmt: skip
    id = ws.runs().save(name, result, about, note)

    table = Table(title=f"{name}, {start} to {end}", title_justify="left")
    for column in (by.title(), "Return", "Sharpe", "Sharpe at 2x costs", "Max drawdown", "Days"):
        table.add_column(column, justify="left" if column == by.title() else "right")
    rows = breakdown(result.returns, by, per_year)
    doubled = {r["period"]: r for r in breakdown(result.stressed[2.0], by, per_year)}
    for r in [*rows, {"period": "Total", **result.metrics}]:
        twice = double if r["period"] == "Total" else doubled[r["period"]]
        table.add_row(
            r["period"], _pct(r["total_return"]), _num(r["sharpe"]), _num(twice["sharpe"]),
            _pct(r["max_drawdown"]), str(r["days"]),
            style="bold" if r["period"] == "Total" else None,
        )  # fmt: skip
        if r is rows[-1]:
            table.add_section()
    out.print(table)
    out.print(f"{result.fills} fills. Saved as {id}", soft_wrap=True)
    if result.halted:
        out.print(f"[yellow]Trading halted partway: {result.halted}[/]")
    if (served := daemon.dashboard(ws)) and served.get("url"):
        out.print(f"{served['url']}/b/{id}", soft_wrap=True)


@app.command()
def backtests(
    name: Annotated[str | None, typer.Argument(help="Only those of this deployment.")] = None,
    n: Annotated[int, typer.Option("-n", help="How many.")] = 20,
    workspace: Root = None,
) -> None:
    """List saved backtests, the newest first."""
    runs = [r for r in _open(workspace).runs().list() if name in (None, r["name"])]
    table = Table(box=SIMPLE_HEAD, padding=(0, 1), pad_edge=False)
    for column in ("Backtest", "From", "To", "Return", "Sharpe", "at 2x costs", "Drawdown", "Note"):
        table.add_column(column, overflow="fold")
    for r in runs[:n]:
        m = r["metrics"]
        table.add_row(
            r["id"], r["start"], r["end"], _pct(m["total_return"]), _num(m["sharpe"]),
            _num(m["sharpe_2x"]), _pct(m["max_drawdown"]), escape(r["note"]),
        )  # fmt: skip
    out.print(table if runs else "No backtests yet.")


@app.command()
def up(
    names: Names = None,
    detach: Annotated[bool, typer.Option("--detach", "-d", help="Run in the background.")] = False,
    live: Live = False,
    workspace: Root = None,
) -> None:
    """Start the daemon: every deployment runs on its own schedule."""
    ws = _open(workspace)
    deployments = _pick(ws, names)
    daemon.check(deployments, live)
    if not detach:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
        return daemon.run(ws, deployments, live)
    if daemon.running_pid(ws):
        raise daemon.AlreadyRunning(f"strata is already running for {ws.root}")
    log = ws.make_data() / "daemon.log"
    command = [sys.executable, "-m", "strata_harness", "up", *(names or []), "-w", str(ws.root)]
    with open(log, "a") as sink:
        child = subprocess.Popen(
            command + ["--live"] * live, stdin=subprocess.DEVNULL, stdout=sink, stderr=sink,
            start_new_session=True,
        )  # fmt: skip
    for _ in range(150):  # wait until it has survived its own checks
        if child.poll() is not None:
            tail = "\n".join(log.read_text().splitlines()[-5:])
            raise ConfigError(f"the daemon could not start:\n{tail}")
        if daemon.dashboard(ws):
            break
        time.sleep(0.1)
    out.print(
        f"Running {len(deployments)} deployment(s) in the background. Log: {log}", soft_wrap=True
    )
    _say_dashboard(ws)


def _say_dashboard(ws: Workspace) -> None:
    said = daemon.dashboard(ws) or {}
    if said.get("url"):
        out.print(f"Dashboard: {said['url']}")
    elif said.get("problem"):
        out.print(f"[yellow]No dashboard: {said['problem']}. Set another port in config.toml.[/]")


@app.command()
def down(workspace: Root = None) -> None:
    """Stop the daemon once it has finished what it is doing. Positions stay open."""
    stopped = daemon.stop(_open(workspace))
    out.print("Stopped." if stopped else "Nothing was running.")


@app.command()
def tick(names: Names = None, live: Live = False, workspace: Root = None) -> None:
    """Do whatever is due and exit, for cron instead of the daemon."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ws = _open(workspace)
    daemon.tick(ws, _pick(ws, names), live)


@app.command()
def notify(
    text: Annotated[str, typer.Argument(help="What to say.")] = "Notifications work.",
    workspace: Root = None,
) -> None:
    """Send a test to every notifier in config.toml, and report what goes wrong."""
    ws = _open(workspace)
    notifiers = build_notifiers(settings.read(ws.root)["notify"], ws.root)
    if not notifiers:
        raise ConfigError("there are no notifiers: add [notify.NAME] to config.toml")
    failed = False
    for name, (notifier, _) in notifiers.items():
        try:
            notifier.send(Notice("test", f"strata: test of {name}", text))
            out.print(f"{name}: sent")
        except Exception as problem:  # that of a notifier can be anything
            failed = True
            errors.print(f"{name}: {type(problem).__name__}: {problem}", style="red")
    if failed:
        raise typer.Exit(1)


@app.command()
def status(workspace: Root = None) -> None:
    """Show every deployment: how it is doing and when it next runs."""
    from .web import summary

    ws = _open(workspace)
    out.print(ws.root, style="dim", soft_wrap=True)
    store = ws.store()
    pid = daemon.running_pid(ws)
    out.print(f"Daemon {'[green]running[/]' if pid else '[yellow]stopped[/]'}")
    _say_dashboard(ws)
    table = Table(box=SIMPLE_HEAD, padding=(0, 1), pad_edge=False)
    for column in ("Deployment", "Mode"):
        table.add_column(column, no_wrap=True)
    for column in ("Equity", "Return", "Sharpe"):
        table.add_column(column, justify="right", no_wrap=True)
    table.add_column("Next decision", no_wrap=True)
    table.add_column("State")
    for d in ws.deployments():
        s = summary(d, store)
        last = s["last"]
        state = f"{last['kind']} {last['status']}" if last else "not started"
        if s["trouble"]:
            state = f"[red]{s['trouble'][:60]}[/]"
        if s["halted"]:
            state = f"[red]halted: {s['halted']}[/]"
        table.add_row(
            d.name, "[bold red]live[/]" if d.mode == "live" else "paper",
            "–" if s["equity"] is None else f"{s['equity']:,.0f}",
            _pct(s["metrics"]["total_return"]), _num(s["metrics"]["sharpe"]),
            _when(s["next"], d.cal.tz), state,
        )  # fmt: skip
    out.print(table)


@app.command()
def log(
    name: str,
    n: Annotated[int, typer.Option("-n", help="How many events.")] = 20,
    workspace: Root = None,
) -> None:
    """Show what a deployment has done lately."""
    ws = _open(workspace)
    d = ws.deployment(name)
    table = Table()
    for column in ("Time", "Event", "Result", "Detail"):
        table.add_column(column)
    for e in reversed(ws.store().rows("events", d.key, n)):
        table.add_row(_when(e["at"], d.cal.tz), e["kind"], e["status"], e["detail"])
    out.print(table)


@app.command()
def orders(
    name: str,
    n: Annotated[int, typer.Option("-n", help="How many.")] = 20,
    workspace: Root = None,
) -> None:
    """Show the latest orders, and how their fills compare with the prices at the decision."""
    ws = _open(workspace)
    d = ws.deployment(name, anyhow=True)
    found = ws.store().rows("orders", d.key, n)
    average = shortfall(found)
    table = Table(box=SIMPLE_HEAD, padding=(0, 1), pad_edge=False)
    for column in ("Time", "Symbol", "Kind"):
        table.add_column(column, no_wrap=True)
    for column in ("Shares", "Decided at", "Filled at", "Shortfall"):
        table.add_column(column, justify="right")
    table.add_column("Status")
    for o in reversed(found):
        lost = "–" if o["shortfall"] is None else f"{o['shortfall']:+.1f}"
        table.add_row(
            _when(o["at"], d.cal.tz), o["symbol"], o["kind"] or "market", f"{o['qty']:,.6g}",
            _num(o["price"]), _num(o["filled_price"]), lost,
            escape(": ".join(filter(None, (o["status"], o["detail"])))),
        )  # fmt: skip
    if not found:
        return out.print("No orders yet.")
    out.print(table)
    if average is not None:
        out.print(f"Average shortfall: {average:+.1f} basis points")


@app.command()
def replay(
    name: str,
    at: Annotated[
        str | None, typer.Option(help="The last decision up to this time; the newest by default.")
    ] = None,
    symbol: Annotated[str | None, typer.Option(help="Show every layer for this one.")] = None,
    every: Annotated[
        bool, typer.Option("--all", help="Check every recorded decision instead.")
    ] = False,
    csv: Annotated[Path | None, typer.Option(help="Write all layers and weights here.")] = None,
    workspace: Root = None,
) -> None:
    """Run a recorded decision of a .sco model again, and show how it came about."""
    from .replay import replay as run_again

    ws = _open(workspace)
    d, store = ws.deployment(name), ws.store()
    times = store.recordings(d.key)
    if not times:
        raise ConfigError(f"{name} has no recorded decisions; only {SUFFIX} models keep them")
    if every:
        off = [t for t in times if not run_again(store, d.key, t).same]
        out.print(f"{len(times) - len(off)} of {len(times)} decisions came out the same.")
        for t in off:
            out.print(f"[red]different: {_when(t, d.cal.tz)}[/]")
        raise typer.Exit(1 if off else 0)
    if at:
        try:
            moment = pd.Timestamp(at)
        except ValueError as problem:
            raise ConfigError(f"--at {at}: use a time such as 2024-06-28 15:30") from problem
        moment = moment.tz_convert("UTC") if moment.tz else moment.tz_localize(d.cal.tz)
        if not (times := [t for t in times if pd.Timestamp(t) <= moment]):
            raise ConfigError(f"{name} has no recorded decision up to {at}")
    found = run_again(store, d.key, times[0])
    weights = pd.Series(found.weights, dtype=float).reindex(found.layers.index)
    if csv:
        found.layers.assign(weight=weights).to_csv(csv)
    out.print(f"{name}, {_when(found.at, d.cal.tz)}, model through {found.through}")
    if found.recorded is None:
        out.print("[yellow]It did not decide on weights then; strata log says why.[/]")
    elif found.same:
        out.print("[green]The same weights as recorded.[/]")
    else:
        out.print("[red]Not the weights that were recorded.[/]")
    table = Table(box=SIMPLE_HEAD, padding=(0, 1), pad_edge=False)
    if symbol:
        if symbol not in found.layers.index:
            raise ConfigError(f"the model does not trade {symbol}")
        table.add_column("Layer")
        table.add_column(symbol, justify="right")
        for layer, value in found.layers.loc[symbol].items():
            table.add_row(layer, _value(value))
        out.print(table)
        return
    held = weights[weights.notna() & (weights != 0)].sort_values(ascending=False)
    shown = list(found.layers.columns[-6:-1])  # the last ones before the weights
    table.add_column("Symbol")
    for column in ("Weight", *shown):
        table.add_column(column, justify="right")
    for s, weight in held.items():
        table.add_row(s, f"{weight:+.2%}", *(_value(found.layers.at[s, c]) for c in shown))
    out.print(table)
    sat_out = int(weights.isna().sum())
    out.print(f"{len(held)} of {len(weights)} symbols held, {sat_out} sat out for lack of data.")


@app.command()
def versions(name: str, workspace: Root = None) -> None:
    """List the fitted models a deployment keeps, and which one is in charge."""
    ws = _open(workspace)
    d, store = ws.deployment(name), ws.store()
    active = store.get(d.key, "active")
    table = Table()
    for column in ("Version", "Fitted", "Size", ""):
        table.add_column(column)
    for version, size in store.fits(d.key):
        mark = "[green]in charge[/]" if version == active else ""
        table.add_row(version, _when(version, d.cal.tz), f"{size / 1e6:.1f} MB", mark)
    out.print(table)


@app.command()
def rollback(
    name: str,
    to: Annotated[str | None, typer.Option(help="A version; the one before by default.")] = None,
    workspace: Root = None,
) -> None:
    """Put an older fitted model back in charge, until a refit brings a new one."""
    ws = _open(workspace)
    store, key = ws.store(), ws.deployment(name).key
    versions = [version for version, _ in store.fits(key)]
    if to is None:
        older = [v for v in versions if v < (store.get(key, "active") or "")]
        if not older:
            raise ConfigError(f"{name} has no older model to go back to")
        to = older[0]
    if to not in versions:
        raise ConfigError(f"{name} does not keep {to}; see `strata versions {name}`")
    store.set(key, "active", to)
    out.print(
        f"{name} uses the model from {to} from its next decision, until a refit brings a new one."
    )


@app.command()
def data(workspace: Root = None) -> None:
    """List the data that was collected from feeds, and the space it takes."""
    ws = _open(workspace)
    archive, options = ws.archive(), ws.storage()
    users = {name: ", ".join(w.users) for name, w in wanted(ws.deployments(), archive).items()}
    table = Table(box=SIMPLE_HEAD, padding=(0, 1), pad_edge=False)
    for column in ("Dataset", "Used by", "From", "To", "Size"):
        table.add_column(column, overflow="fold", justify="right" if column == "Size" else "left")
    found = archive.datasets()
    for each in found:
        first, last = (f"{t:%Y-%m-%d}" for t in each.span) if each.span else ("–", "–")
        table.add_row(each.id, users.get(each.id, "–"), first, last, show_size(each.size))
    if found:
        out.print(table)
    for each in found:
        if problem := each.about.get("problem"):
            out.print(f"[red]{each.id}: {escape(problem)}[/]", soft_wrap=True)
    total = show_size(sum(each.size for each in found))
    out.print(f"{total} of {options['limit']} in {archive.folder}", soft_wrap=True)
    if not options["collect"]:
        out.print("The daemon does not collect data: collect is off in config.toml.")


@app.command()
def collect(
    names: Names = None,
    since: Annotated[
        str | None, typer.Option(help="Fetch everything from this day on, for a head start.")
    ] = None,
    workspace: Root = None,
) -> None:
    """Collect data from the feeds of deployments now. The daemon does so by itself."""
    try:
        start = pd.Timestamp(since, tz="UTC") if since else None
    except ValueError as problem:
        raise ConfigError(f"--since {since}: use a day such as 2020-01-31") from problem
    ws = _open(workspace)
    deployments, archive = _pick(ws, names), ws.archive()
    if not (feeds := wanted(deployments, archive)):
        raise ConfigError(f"nothing to collect: only {SUFFIX} models have feeds")
    failed = False
    for name, w in feeds.items():
        try:
            count = collect_feed(w, archive.dataset(w.about), daemon.utcnow(), start)
            out.print(f"{name}: {count:,} new rows")
        except Exception as problem:  # that of a feed can be anything
            failed = True
            errors.print(f"{name}: {type(problem).__name__}: {problem}", style="red")
    if failed:
        raise typer.Exit(1)


@app.command()
def show(
    model: Annotated[str, typer.Argument(help="An installed model, a .sco file or a folder.")],
    json: Annotated[bool, typer.Option("--json", help="Everything but trained numbers.")] = False,
    workspace: Root = None,
) -> None:
    """Check a .sco model and describe it."""
    here = Path(model).expanduser()
    known = here.exists() or not installed.is_name(model)
    found = newest(str(here.absolute()) if known else model, places.find(workspace))
    if json:
        return out.print_json(found.describe())
    out.print(found.summary(), end="", markup=False, soft_wrap=True)


@app.command()
def models(workspace: Root = None) -> None:
    """List the installed models."""
    table = Table(box=SIMPLE_HEAD, padding=(0, 1), pad_edge=False)
    for column in ("Model", "Trained through", "Symbols", "File"):
        table.add_column(column, no_wrap=column != "File", overflow="fold")
    root = places.find(workspace)
    for found in installed.installed(root):
        try:
            model = newest(str(found.path), root)
            through, count = model.through, str(len(model.universe))
        except ConfigError:
            through, count = "[red]damaged[/]", ""
        hidden = " (hidden by the one above)" if found.hidden else ""
        table.add_row(found.name, through, count, f"{found.path}{hidden}")
    if not table.rows:
        return out.print("No models are installed. Add one with `strata install FILE`.")
    out.print(table)


@app.command()
def install(
    file: Annotated[Path, typer.Argument(help="A compiled model, NAME.sco.")],
    name: Annotated[str | None, typer.Option("--as", help="Another name than its own.")] = None,
    workspace: Root = None,
) -> None:
    """Install a compiled model: for everyone as root, else for yourself."""
    path, before, through = installed.install(file, places.find(workspace), name)
    replaced = f", replacing {before}" if before else ""
    out.print(f"Installed {path}, trained through {through}{replaced}.", soft_wrap=True)
    if before:
        out.print("A running deployment looks for it once a day; `strata refit` makes it look now.")


@app.command()
def uninstall(name: str, workspace: Root = None) -> None:
    """Remove an installed model. Deployments keep the versions they already ran."""
    root = places.find(workspace)
    path = root / "models" / f"{name}{SUFFIX}"
    if not installed.is_name(name) or not path.is_file():
        raise ConfigError(f"no model called {name!r} is installed in {path.parent}")
    users = [d.name for d in Workspace(root).deployments() if d.model == name]
    if users:
        raise ConfigError(f"{name} is used by {', '.join(users)}; remove its deployment first")
    path.unlink()
    out.print(f"Removed {path}.", soft_wrap=True)


def _compiler(command: str, args: list[str]) -> None:
    """The compiler reads its own arguments, so that it is the same with and without the harness."""
    try:
        said, code = _strata().cli([command, *args])
    except RuntimeError as problem:
        raise ConfigError(str(problem)) from problem
    typer.echo(said, nl=False, err=code != 0)
    raise typer.Exit(code)


PASS_ON = {
    "context_settings": {"ignore_unknown_options": True, "allow_extra_args": True},
    "add_help_option": False,
}


@app.command(**PASS_ON)
def compile(ctx: typer.Context) -> None:
    """Compile a script or a recipe, with its trained data, into a .sco file."""
    _compiler("compile", ctx.args)


@app.command(**PASS_ON)
def check(ctx: typer.Context) -> None:
    """Check the syntax and types of a script without compiling it."""
    _compiler("check", ctx.args)


@app.command(**PASS_ON)
def stubs(ctx: typer.Context) -> None:
    """Print the built-in names of scripts, for editors."""
    _compiler("stubs", ctx.args)


@app.command(**PASS_ON)
def layers(ctx: typer.Context) -> None:
    """List the layer types that a recipe can use."""
    _compiler("layers", ctx.args)


@app.command()
def refit(name: str, workspace: Root = None) -> None:
    """Ask for a new model now, outside the schedule."""
    ws = _open(workspace)
    d = ws.deployment(name)
    if d.build_model().refit is None:
        raise ConfigError(f"{name} has nothing to fit")
    ws.store().set(d.key, "refit", True)
    out.print(f"{name} refits within a minute if the daemon is running, or when it next starts.")


@app.command()
def train(
    name: str,
    file: Annotated[
        Path | None, typer.Option("--out", "-o", help="Where to save it; NAME.sco by default.")
    ] = None,
    inputs: Annotated[
        Path | None, typer.Option(help="Only write what the training gets to this new folder.")
    ] = None,
    workspace: Root = None,
) -> None:
    """Train a .sco model now and save it to a file, without putting it in charge."""
    ws = _open(workspace)
    trainer = ws.deployment(name).build_trainer()
    if trainer is None:
        raise ConfigError(f"{name} has no command to train it: set run and when in [refit]")
    if inputs:
        if inputs.exists():
            raise ConfigError(f"{inputs} is there already")
        about = trainer.prepare(inputs, daemon.utcnow())
        return out.print(f"{inputs}: {', '.join(about['pipes'])} through {about['through']}")
    file = file or Path(f"{name}{SUFFIX}")
    try:
        data = trainer.train(daemon.utcnow(), None, show=True)
    except NoNewModel as why:
        raise ConfigError(str(why)) from why
    except (OSError, ValueError, RuntimeError) as problem:
        raise ConfigError(str(problem)) from problem
    file.write_bytes(data)
    through = _strata().from_bytes(data).through
    out.print(f"Saved {file}, trained through {through}. To use it, install it.", soft_wrap=True)


@app.command()
def halt(name: str, reason: str = "halted by hand", workspace: Root = None) -> None:
    """Stop a deployment from trading and cancel its open orders. Positions stay open."""
    ws = _open(workspace)
    ws.store().set(ws.deployment(name, anyhow=True).key, "halted", reason)
    out.print(f"{name} is halted. A running daemon cancels its open orders within a minute.")


@app.command()
def cancel(name: str, workspace: Root = None) -> None:
    """Cancel the open orders of a deployment. It trades again at its next decision."""
    ws = _open(workspace)
    later = daemon.command(ws, ws.deployment(name), "cancel")
    out.print(
        f"The daemon cancels the open orders of {name} now; see `strata log {name}`."
        if later
        else f"Cancelled the open orders of {name}."
    )


@app.command()
def flatten(
    name: str,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask.")] = False,
    workspace: Root = None,
) -> None:
    """Close all positions of a deployment at market, and halt it."""
    ws = _open(workspace)
    d, store = ws.deployment(name), ws.store()
    if store.get(d.key, "broker") is None:
        raise ConfigError(f"{name} has not started yet: there is nothing to close")
    held = {s: q for s, q in store.get(d.key, "positions", {}).items() if q}
    money = "with REAL MONEY" if d.mode == "live" else "on paper"
    out.print(f"{name} trades {money} and last held {len(held)} positions:", soft_wrap=True)
    out.print(", ".join(f"{s} {q:,.6g}" for s, q in held.items()) or "none", soft_wrap=True)
    if not yes:
        typer.confirm("Halt it and close everything in its account?", abort=True)
    store.set(d.key, "halted", "flattened by hand")
    later = daemon.command(ws, d, "flatten")
    out.print("The daemon sends the orders now." if later else "The orders are sent.")
    out.print(f"See `strata orders {name}`. It stays halted until `strata resume {name}`.")


@app.command()
def resume(name: str, workspace: Root = None) -> None:
    """Let a halted deployment trade again, measuring drawdown from here."""
    ws = _open(workspace)
    store, key = ws.store(), ws.deployment(name).key
    equity = store.equity(key)
    store.set(key, "peak", float(equity.iloc[-1]) if len(equity) else 0.0)
    store.set(key, "halted", None)
    out.print(f"{name} will trade at its next decision.")
