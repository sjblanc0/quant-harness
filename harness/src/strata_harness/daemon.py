"""Keeping deployments running: one thread each, one process per workspace."""

from __future__ import annotations

import fcntl
import logging
import os
import signal
import threading
import time
from collections.abc import Callable
from contextlib import closing, contextmanager

import pandas as pd

from . import settings
from .collector import Collector
from .config import ConfigError, Deployment, Workspace
from .engine import Engine, Limits
from .notify import Notice, silent
from .store import Store
from .web import make_server

log = logging.getLogger("strata_harness")
RETRY = 10.0  # seconds between looks at an event whose data is late
PATIENCE = 300.0  # how long data or a broker may be away before anybody is told
HEARTBEAT = 60.0  # longest sleep: equity stays current and a halt takes effect


def utcnow() -> pd.Timestamp:
    return pd.Timestamp.now("UTC")


class AlreadyRunning(ConfigError):
    pass


@contextmanager
def only_one(ws: Workspace):
    """Hold the workspace lock, so that nothing is ever traded twice."""
    ws.make_data()
    with open(ws.data / "daemon.lock", "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as busy:
            raise AlreadyRunning(f"strata is already running for {ws.root}") from busy
        lock.truncate(0)
        lock.write(str(os.getpid()))
        lock.flush()
        try:
            yield
        finally:
            lock.truncate(0)


def running_pid(ws: Workspace) -> int | None:
    """The daemon's process id, or None if nothing holds the lock."""
    try:
        with open(ws.data / "daemon.lock") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return int(lock.read() or 0) or None
    except FileNotFoundError:
        pass
    return None


def stop(ws: Workspace, timeout: float = 60.0) -> bool:
    """Ask the daemon to finish what it is doing and exit."""
    pid = running_pid(ws)
    if pid is None:
        return False
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    while running_pid(ws) and time.monotonic() < deadline:
        time.sleep(0.1)
    if running_pid(ws):
        raise ConfigError(f"process {pid} is still finishing an event; it will stop after it")
    return True


def check(deployments: list[Deployment], allow_live: bool) -> None:
    if not deployments:
        raise ConfigError("nothing to run: there is no file in deployments/")
    live = [d.name for d in deployments if d.mode == "live"]
    if live and not allow_live:
        raise ConfigError(f"{live} would trade real money; pass --live to allow it")


def start_engines(
    deployments: list[Deployment], store: Store, tell: Callable[[Notice], None] = silent
) -> dict[str, Engine]:
    """Build every engine before any of them trades, so a mistake stops them all."""
    engines, accounts = {}, {}
    for d in deployments:
        engine = d.build_engine(store, utcnow(), tell)
        account = engine.broker.id
        if account and account in accounts:
            raise ConfigError(f"{d.name} and {accounts[account]} share the account {account}")
        accounts[account] = d.name
        engines[d.name] = engine
    return engines


def tick(ws: Workspace, deployments: list[Deployment], allow_live: bool = False) -> None:
    """Do whatever is due once, then return. For cron and other schedulers."""
    check(deployments, allow_live)
    with only_one(ws):
        with closing(ws.notifications()) as tell:
            for engine in start_engines(deployments, ws.store(), tell).values():
                try:
                    engine.run_due(utcnow)
                except Exception as problem:
                    engine.notify("trouble", "cannot run", f"{type(problem).__name__}: {problem}")
                    raise
                engine.wait()
        if ws.storage()["collect"]:
            Collector(ws, deployments).run_due(utcnow())


def run(ws: Workspace, deployments: list[Deployment], allow_live: bool = False) -> None:
    """Run until SIGTERM or Ctrl-C."""
    check(deployments, allow_live)
    done = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: done.set())
    with only_one(ws), closing(ws.notifications()) as tell:
        engines = start_engines(deployments, ws.store(), tell)
        threads = [
            threading.Thread(target=_attend, args=(ws, engine, done), name=name)
            for name, engine in engines.items()
        ]
        if ws.storage()["collect"]:
            collector = Collector(ws, deployments)
            threads.append(
                threading.Thread(target=_collect, args=(collector, done), name="collector")
            )
        with _dashboard(ws):
            for thread in threads:
                thread.start()
            log.info("running %s", ", ".join(engines))
            tell(Notice("daemon", "strata started", ", ".join(engines)))
            for thread in threads:
                thread.join()
        log.info("stopped")
        tell(Notice("daemon", "strata stopped", "open positions stay open"))


@contextmanager
def _dashboard(ws: Workspace):
    """Serve the web page meanwhile. A port that is taken is reported, but never stops trading."""
    ui, server = settings.read(ws.root)["ui"], None
    said = {"pid": os.getpid(), "url": None, "problem": None}
    if ui["enabled"]:
        try:
            server = make_server(ws, ui)
            said["url"] = f"http://127.0.0.1:{server.server_address[1]}"
            threading.Thread(target=server.serve_forever, name="dashboard", daemon=True).start()
            log.info("dashboard: %s", said["url"])
        except OSError as problem:
            said["problem"] = f"port {ui['port']}: {problem.strerror}"
            log.warning("no dashboard: %s", said["problem"])
    ws.store().set("daemon", "dashboard", said)
    try:
        yield
    finally:
        if server:
            server.shutdown()
            server.server_close()


def dashboard(ws: Workspace) -> dict | None:
    """What the running daemon said of its web page: ``url`` or ``problem``, or neither if off."""
    pid = running_pid(ws)
    said = ws.store().get("daemon", "dashboard") if pid else None
    return said if said and said["pid"] == pid else None  # not that of an earlier daemon


def _collect(collector: Collector, done: threading.Event) -> None:
    """Look every minute if there is data to collect. Trouble with it never stops trading."""
    while not done.is_set():
        try:
            collector.run_due(utcnow())
        except Exception:
            log.exception("collecting data failed: will retry")
        done.wait(HEARTBEAT)


def _attend(ws: Workspace, engine: Engine, done: threading.Event) -> None:
    """Wake for each event. Trouble in one deployment never stops another."""
    engine.store = ws.store()
    failures, caught_up, since, told = 0, True, 0.0, False
    while not done.is_set():
        try:
            caught_up = engine.run_due(utcnow)
            if failures:
                engine.store.set(engine.key, "trouble", None)
            if told:
                engine.notify("trouble", "works again")
            failures, told = 0, False
        except Exception as problem:  # the data source or broker is unreachable, usually
            failures += 1
            log.exception("%s: will retry", engine.key)
            said = f"{type(problem).__name__}: {problem}"
            engine.store.set(engine.key, "trouble", said)
            if failures == 1:
                since = time.monotonic()
            if not told and time.monotonic() - since >= PATIENCE:
                engine.notify("trouble", "data or broker cannot be reached", said)
                told = True
        now = utcnow()
        engine.store.set(engine.key, "seen", now.isoformat())
        _sleep(engine, done, _pause(engine, now, caught_up, failures))


def _sleep(engine: Engine, done: threading.Event, seconds: float) -> None:
    """Wait, but react soon to a command that was given by hand."""
    until = time.monotonic() + seconds
    while (left := until - time.monotonic()) > 0 and not done.wait(min(left, 2.0)):
        if engine.store.get(engine.key, "command"):
            return


def command(ws: Workspace, d: Deployment, what: str) -> bool:
    """Have orders cancelled or positions closed. True if the daemon does it, False if it is done.

    Without the daemon this needs neither the model nor its data, so it works if they do not.
    """
    store = ws.store()
    if store.get(d.key, "broker") is None:
        raise ConfigError(f"{d.name} has not started yet: there is nothing to do")
    store.set(d.key, "command", what)
    if running_pid(ws):
        return True
    with only_one(ws):
        now = utcnow()
        engine = Engine(d.key, None, d.build_market("10D"), d.build_broker(now), store, Limits())
        engine.broker.restore(store.get(d.key, "broker"))
        engine.executor.restore()
        if engine.executor.simulated:
            engine.market.load(min(engine.broker.time, now), now)
        engine.obey(now)
    return False


def _pause(engine: Engine, now: pd.Timestamp, caught_up: bool, failures: int) -> float:
    if failures:
        return min(RETRY * 2 ** (failures - 1), HEARTBEAT)
    if not caught_up:
        return RETRY
    cursor = pd.Timestamp(engine.store.get(engine.key, "cursor"))
    schedules = [s for s in (engine.when, engine.model.refit) if s]
    times = [s.next(engine.market.cal, cursor) for s in schedules]
    times.append(engine.executor.next)
    if engine.executor.watching(now):
        times.append(now + pd.Timedelta(seconds=RETRY))
    waits = [(t - now).total_seconds() + 0.05 for t in times if t is not None]
    return max(min([*waits, HEARTBEAT]), 0.0)
