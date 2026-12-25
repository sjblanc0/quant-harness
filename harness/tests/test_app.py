"""Workspaces, the command line, the daemon and the web page, end to end."""

import json
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from strata_harness import Calendar, daemon, daily, settings
from strata_harness.cli import app
from strata_harness.config import ConfigError, Deployment, Workspace
from strata_harness.store import Store
from strata_harness.web import make_server

LIVELY = """
model = "models.example:AboveAverage"
symbols = ["AAA", "BBB"]
calendar = "24/7"
"""


def harness(*args, ok=True):
    result = CliRunner().invoke(app, [str(a) for a in args])
    if ok and result.exception:
        raise result.exception
    return result


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.path", list(sys.path))
    harness("new", tmp_path / "ws")
    (tmp_path / "ws" / "config.toml").write_text("[ui]\nport = 0\n")
    yield Workspace(tmp_path / "ws")
    for name in [m for m in sys.modules if m.split(".")[0] == "models"]:
        del sys.modules[name]


def test_a_new_workspace_backtests_and_reports(ws):
    said = harness(
        "backtest", "example", "--start", "2023-01-01", "--end", "2024-06-30", "-w", ws.root
    )
    assert "2023" in said.output and "Total" in said.output
    assert "example" in harness("status", "-w", ws.root).output
    assert ".strata/" in (ws.root / ".gitignore").read_text()


def write(ws, name, text):
    (ws.root / "deployments" / f"{name}.toml").write_text(text)


def test_mistakes_in_a_deployment_are_explained(ws):
    for text, message in (
        ("symbols = ['A']", "missing"),
        (LIVELY + "colour = 'red'", "unknown settings"),
        (LIVELY + "mode = 'real'", "'paper' or 'live'"),
        (LIVELY.replace('"BBB"', '"AAA"'), "without repeats"),
    ):
        write(ws, "bad", text)
        with pytest.raises(ConfigError, match=message):
            ws.deployments()
    write(ws, "bad", LIVELY + "[params]\nnope = 1")
    with pytest.raises(ConfigError, match="nope"):
        ws.deployment("bad").build_model()


def test_real_money_needs_to_be_asked_for_twice(ws):
    write(ws, "example", LIVELY + "mode = 'live'")
    with pytest.raises(ConfigError, match="--live"):
        harness("up", "-w", ws.root)
    with pytest.raises(ConfigError, match="broker is not"):  # and the simulator is not live
        harness("tick", "--live", "-w", ws.root)


def test_two_deployments_cannot_share_an_account(ws):
    class Shared:
        id = "acct"

    class FakeDeployment(Deployment):
        def build_engine(self, store, now, tell):
            return type("E", (), {"broker": Shared})()

    pair = [FakeDeployment(n, "m:M", ["A"]) for n in "ab"]
    with pytest.raises(ConfigError, match="share the account"):
        daemon.start_engines(pair, ws.store())


def test_daemon_starts_trades_and_stops(ws):
    quick = LIVELY.replace("example:AboveAverage", "quick:Quick")
    write(ws, "quick", quick + "[data]\nuse = 'synthetic'\nfreq = '2s'")
    (ws.root / "models" / "quick.py").write_text(
        "from strata_harness import Model, intraday\n"
        "class Quick(Model):\n"
        "    when = intraday('2s')\n"
        "    window = '10m'\n"
        "    def decide(self, ctx):\n"
        "        return {'AAA': 0.5, 'BBB': -0.5}\n"
    )
    harness("up", "-d", "-w", ws.root)
    try:
        assert daemon.running_pid(ws)
        with pytest.raises(ConfigError, match="already running"):
            harness("tick", "-w", ws.root)
        store, deadline = ws.store(), time.time() + 20
        while time.time() < deadline and not store.rows("fills", "quick@paper"):
            time.sleep(0.2)
        assert {o["symbol"] for o in store.rows("fills", "quick@paper")} == {"AAA", "BBB"}
        assert "running" in harness("status", "-w", ws.root).output
        url = daemon.dashboard(ws)["url"]
        assert url in harness("status", "-w", ws.root).output
        with urllib.request.urlopen(f"{url}/api/deployment?name=quick", timeout=10) as answer:
            assert json.loads(answer.read())["fills"]
        harness("halt", "quick", "-w", ws.root)
        deadline = time.time() + 20
        status = None
        while time.time() < deadline and status != "halted":
            time.sleep(0.2)
            status = store.rows("events", "quick@paper", 1)[0]["status"]
        assert status == "halted"
        harness("resume", "quick", "-w", ws.root)
    finally:
        assert "Stopped" in harness("down", "-w", ws.root).output
    assert daemon.running_pid(ws) is None and daemon.dashboard(ws) is None
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(url, timeout=10)
    assert store.db.execute("SELECT count(*) FROM events WHERE status='started'").fetchone()[0] == 0


def test_the_dashboard_can_be_off_and_never_stops_trading(ws):
    config = ws.root / "config.toml"
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = taken.getsockname()[1]
        for text, problem in (("enabled = false", False), (f"port = {port}", True)):
            config.write_text(f"[ui]\n{text}\n")
            said = harness("up", "minute", "-d", "-w", ws.root).output
            try:
                assert "Running 1 deployment" in said and "http://" not in said
                assert (f"No dashboard: port {port}" in said) == problem
                assert daemon.running_pid(ws)
            finally:
                harness("down", "-w", ws.root)


def test_daemon_backs_off_only_when_data_is_late():
    now = pd.Timestamp("2024-06-03 20:06Z")
    engine = SimpleNamespace(
        key="t@paper",
        store=Store(),
        when=daily(at="close+5m"),
        model=SimpleNamespace(refit=None),
        market=SimpleNamespace(cal=Calendar()),
        executor=SimpleNamespace(next=None, watching=lambda now: False),
    )
    engine.store.set("t@paper", "cursor", "2024-06-03T19:00:00+00:00")  # one event is due
    assert daemon._pause(engine, now, caught_up=True, failures=0) == 0
    assert daemon._pause(engine, now, caught_up=False, failures=0) == daemon.RETRY
    assert daemon._pause(engine, now, caught_up=True, failures=9) == daemon.HEARTBEAT
    engine.store.set("t@paper", "cursor", now.isoformat())
    assert daemon._pause(engine, now, caught_up=True, failures=0) == daemon.HEARTBEAT
    engine.executor.watching = lambda now: True  # an open order may be filled any moment
    assert daemon._pause(engine, now, caught_up=True, failures=0) == pytest.approx(
        daemon.RETRY, 0.1
    )
    engine.executor.next = now + pd.Timedelta("3s")
    assert daemon._pause(engine, now, caught_up=True, failures=0) == pytest.approx(3, abs=0.1)


def test_web_api_is_local_and_read_only(ws):
    harness("backtest", "example", "--start", "2024-01-01", "--end", "2024-06-30", "-w", ws.root)
    server = make_server(ws, settings.UI | {"port": 0, "title": "</script>é"})
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path, host=None, method="GET"):
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method)
        if host:
            request.add_header("Host", host)
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.read()

    try:
        assert b"<title>Strata" in get("/") and get("/d/example") == get("/")
        page = get("/").decode()
        assert page.count("</script>") == 2  # a title cannot end the script
        told = json.loads(page.split("const UI = ")[1].split(";\n")[0])
        assert told["title"] == "</script>é"
        metrics = page.split("const METRICS = {")[1].split("};")[0]
        assert set(re.findall(r"(\w+): \[", metrics)) == set(settings.CHOICES["rank_by"])
        assert f"const TOPS = {list(settings.CHOICES['top'])};" in page
        assert json.loads(get("/api/overview"))["deployments"][0]["name"] == "example"
        series = json.loads(get("/api/deployment?name=example"))["series"]["backtest"]
        assert series["metrics"]["days"] == 124 and len(series["breakdowns"]["month"]) == 6
        for args, status in (
            (("/api/deployment?name=nope",), 404),
            (("/api/overview", "evil.example"), 403),
            (("/api/overview", None, "POST"), 501),
        ):
            with pytest.raises(urllib.error.HTTPError) as problem:
                get(*args)
            assert problem.value.code == status
    finally:
        server.shutdown()
        server.server_close()
