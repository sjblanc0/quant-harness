"""The ``harness`` command."""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from rich.box import SIMPLE_HEAD
from rich.console import Console
from rich.progress import Progress
from rich.table import Table

from . import daemon
from .backtest import backtest as run_backtest
from .broker import Costs
from .config import ConfigError, Deployment, Workspace, _make, _newest
from .exported import SUFFIX
from .report import breakdown, metrics
from .templates import FILES

app = typer.Typer(
    help="Run trading models on a schedule: backtest, paper and live.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
out = Console(highlight=False)

Root = Annotated[Path, typer.Option("--workspace", "-w", help="Workspace folder.")]
Names = Annotated[list[str] | None, typer.Argument(help="Deployments; all of them by default.")]
Live = Annotated[bool, typer.Option("--live", help="Allow deployments that trade real money.")]
HERE = Path(".")


def main() -> None:
    try:
        app()
    except ConfigError as problem:
        out.print(f"[red]{problem}[/]", soft_wrap=True)
        sys.exit(1)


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
    out.print("  harness backtest example")
    out.print("  harness up -d\n  harness ui")


@app.command()
def backtest(
    name: str,
    start: Annotated[str, typer.Option(help="First day.")] = "2015-01-01",
    end: Annotated[str | None, typer.Option(help="Last day; yesterday by default.")] = None,
    by: Annotated[str, typer.Option(help="Breakdown: year, quarter, month or week.")] = "year",
    workspace: Root = HERE,
) -> None:
    """Replay history on the model's own schedule, and again at twice the costs."""
    ws = Workspace(workspace)
    d = ws.deployment(name)
    end = end or str((pd.Timestamp.now() - pd.Timedelta("1D")).date())
    model = d.build_model()
    d.check_feeds(model)
    with Progress(console=out, transient=True) as bar:
        task = bar.add_task(f"Backtesting {name}", total=1.0)
        result = run_backtest(
            model, d.build_market(model.window), start, end, d.cash,
            _make(Costs, d.costs, "costs"), d.build_limits(),
            progress=lambda x: bar.update(task, completed=x),
        )  # fmt: skip
    per_year = d.cal.per_year
    double = metrics(result.stressed[2.0], per_year)
    store, key = ws.store(), f"{name}@backtest"
    store.clear(key)
    store.add_equity(key, list(result.equity.items()))
    store.set(key, "summary", {"sharpe_2x": double["sharpe"], "fills": result.fills})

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
    out.print(f"{result.fills} fills. See it with [bold]harness ui[/].")
    if result.halted:
        out.print(f"[yellow]Trading halted partway: {result.halted}[/]")


@app.command()
def up(
    names: Names = None,
    detach: Annotated[bool, typer.Option("--detach", "-d", help="Run in the background.")] = False,
    live: Live = False,
    workspace: Root = HERE,
) -> None:
    """Start the daemon: every deployment runs on its own schedule."""
    ws = Workspace(workspace)
    deployments = _pick(ws, names)
    daemon.check(deployments, live)
    if not detach:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
        return daemon.run(ws, deployments, live)
    if daemon.running_pid(ws):
        raise daemon.AlreadyRunning("the harness is already running in this workspace")
    ws.state.mkdir(parents=True, exist_ok=True)
    log = ws.state / "daemon.log"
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
        if daemon.running_pid(ws) and any(ws.store().get(d.key, "seen") for d in deployments):
            break
        time.sleep(0.1)
    out.print(
        f"Running {len(deployments)} deployment(s) in the background. Log: {log}", soft_wrap=True
    )


@app.command()
def down(workspace: Root = HERE) -> None:
    """Stop the daemon once it has finished what it is doing. Positions stay open."""
    stopped = daemon.stop(Workspace(workspace))
    out.print("Stopped." if stopped else "Nothing was running.")


@app.command()
def tick(names: Names = None, live: Live = False, workspace: Root = HERE) -> None:
    """Do whatever is due and exit, for cron instead of the daemon."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ws = Workspace(workspace)
    daemon.tick(ws, _pick(ws, names), live)


@app.command()
def status(workspace: Root = HERE) -> None:
    """Show every deployment: how it is doing and when it next runs."""
    from .web import summary

    ws = Workspace(workspace)
    store = ws.store()
    pid = daemon.running_pid(ws)
    out.print(f"Daemon {'[green]running[/]' if pid else '[yellow]stopped[/]'}")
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
    workspace: Root = HERE,
) -> None:
    """Show what a deployment has done lately."""
    ws = Workspace(workspace)
    d = ws.deployment(name)
    table = Table()
    for column in ("Time", "Event", "Result", "Detail"):
        table.add_column(column)
    for e in reversed(ws.store().rows("events", d.key, n)):
        table.add_row(_when(e["at"], d.cal.tz), e["kind"], e["status"], e["detail"])
    out.print(table)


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
    workspace: Root = HERE,
) -> None:
    """Run a recorded decision of a .strata model again, and show how it came about."""
    from .replay import replay as run_again

    ws = Workspace(workspace)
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
        out.print("[yellow]It did not decide on weights then; harness log says why.[/]")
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
def models(name: str, workspace: Root = HERE) -> None:
    """List the fitted models a deployment keeps, and which one is in charge."""
    ws = Workspace(workspace)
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
    workspace: Root = HERE,
) -> None:
    """Put an older fitted model back in charge, until a refit brings a new one."""
    ws = Workspace(workspace)
    store, key = ws.store(), ws.deployment(name).key
    versions = [version for version, _ in store.fits(key)]
    if to is None:
        older = [v for v in versions if v < (store.get(key, "active") or "")]
        if not older:
            raise ConfigError(f"{name} has no older model to go back to")
        to = older[0]
    if to not in versions:
        raise ConfigError(f"{name} does not keep {to}; see `harness models {name}`")
    store.set(key, "active", to)
    out.print(
        f"{name} uses the model from {to} from its next decision, until a refit brings a new one."
    )


@app.command()
def show(path: Path) -> None:
    """Describe a .strata model, or the newest one in a folder, without its trained numbers."""
    out.print_json(_newest(path).describe())


@app.command()
def refit(name: str, workspace: Root = HERE) -> None:
    """Ask for a new model now, outside the schedule."""
    ws = Workspace(workspace)
    d = ws.deployment(name)
    if d.build_model().refit is None:
        raise ConfigError(f"{name} has nothing to fit")
    ws.store().set(d.key, "refit", True)
    out.print(f"{name} refits within a minute if the daemon is running, or when it next starts.")


@app.command()
def halt(name: str, reason: str = "halted by hand", workspace: Root = HERE) -> None:
    """Stop a deployment from trading and cancel its open orders. Positions stay open."""
    ws = Workspace(workspace)
    ws.store().set(ws.deployment(name).key, "halted", reason)
    out.print(f"{name} is halted. A running daemon cancels its open orders within a minute.")


@app.command()
def resume(name: str, workspace: Root = HERE) -> None:
    """Let a halted deployment trade again, measuring drawdown from here."""
    ws = Workspace(workspace)
    store, key = ws.store(), ws.deployment(name).key
    equity = store.equity(key)
    store.set(key, "peak", float(equity.iloc[-1]) if len(equity) else 0.0)
    store.set(key, "halted", None)
    out.print(f"{name} will trade at its next decision.")


@app.command()
def ui(port: int = 8788, workspace: Root = HERE) -> None:
    """Open the local web page."""
    from .web import make_server

    server = make_server(Workspace(workspace), port)
    out.print(f"http://127.0.0.1:{port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
