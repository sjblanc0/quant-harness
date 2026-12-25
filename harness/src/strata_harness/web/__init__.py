"""A read-only local web page over the workspace's records, served by the daemon."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd

from ..config import ConfigError, Deployment, Workspace
from ..report import PERIODS, breakdown, daily_returns, metrics
from ..store import Store

PAGE = Path(__file__).with_name("index.html")
MAX_POINTS = 1500


def _points(equity: pd.Series) -> dict:
    """Growth of 1, thinned to what a screen can show."""
    if equity.empty:
        return {"t": [], "v": []}
    step = -(-len(equity) // MAX_POINTS)
    kept = equity.iloc[sorted({0, *range(len(equity) - 1, -1, -step)})]
    return {"t": (kept.index.as_unit("ms").asi8).tolist(), "v": (kept / equity.iloc[0]).tolist()}


def summary(d: Deployment, store: Store) -> dict:
    """One line of the overview. ``strata status`` prints the same thing."""
    equity = store.equity(d.key)
    returns = daily_returns(equity, d.cal)
    today = pd.Timestamp.now(d.cal.tz).tz_localize(None).normalize()
    last = store.rows("events", d.key, 1)
    try:
        model = d.build_model()
        cursor = pd.Timestamp.now("UTC")
        upcoming = model.when.next(d.cal, cursor)
        schedule, refit, problem = model.when.label, model.refit and model.refit.label, None
    except Exception as error:  # a broken model must not take the page down
        upcoming, schedule, refit, problem = None, None, None, f"{type(error).__name__}: {error}"
    return {
        "name": d.name,
        "mode": d.mode,
        "model": d.model,
        "schedule": schedule,
        "refit": refit,
        "equity": float(equity.iloc[-1]) if len(equity) else None,
        "today": float(returns.iloc[-1]) if len(returns) and returns.index[-1] == today else None,
        "metrics": metrics(returns, d.cal.per_year),
        "next": upcoming and upcoming.isoformat(),
        "last": last[0] if last else None,
        "fitted": store.get(d.key, "active"),
        "halted": store.get(d.key, "halted"),
        "trouble": problem or store.get(d.key, "trouble"),
        "seen": store.get(d.key, "seen"),
    }


def overview(ws: Workspace) -> dict:
    store = ws.store()
    items = [{**summary(d, store), "curve": _points(store.equity(d.key))} for d in ws.deployments()]
    return {"workspace": ws.name, "deployments": items}


def detail(ws: Workspace, name: str) -> dict:
    d, store = ws.deployment(name), ws.store()
    per_year = d.cal.per_year
    series = {}
    for source, key in ((d.mode, d.key), ("backtest", f"{d.name}@backtest")):
        equity = store.equity(key)
        if equity.empty:
            continue
        returns = daily_returns(equity, d.cal)
        series[source] = {
            "curve": _points(equity),
            "metrics": metrics(returns, per_year),
            "breakdowns": {by: breakdown(returns, by, per_year) for by in PERIODS},
            "start": str(equity.index[0]),
            "end": str(equity.index[-1]),
        }
    if "backtest" in series:
        series["backtest"].update(store.get(f"{d.name}@backtest", "summary", {}))
    return {
        **summary(d, store),
        "series": series,
        "targets": store.get(d.key, "targets", {}),
        "positions": store.get(d.key, "positions", {}),
        "events": store.rows("events", d.key, 60),
        "orders": store.rows("orders", d.key, 60),
        "fills": store.rows("fills", d.key, 60),
    }


def _page(ui: dict) -> bytes:
    """The page with its settings filled in. No text in them can end the script they are in."""
    told = json.dumps(ui).replace("<", "\\u003c")
    return PAGE.read_text(encoding="utf-8").replace("/* settings */ {}", told, 1).encode()


def make_server(ws: Workspace, ui: dict) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        timeout = 30  # browsers open connections that they may never use

        def do_GET(self) -> None:  # noqa: N802 - http.server's name
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            if host not in ("127.0.0.1", "localhost"):  # no other site may read this one
                return self._send(403, b"forbidden", "text/plain")
            url = urlsplit(self.path)
            try:
                if url.path == "/" or url.path.startswith("/d/"):
                    self._send(200, _page(ui), "text/html; charset=utf-8")
                elif url.path == "/api/overview":
                    self._json(200, overview(ws))
                elif url.path == "/api/deployment":
                    self._json(200, detail(ws, parse_qs(url.query).get("name", [""])[0]))
                else:
                    self._json(404, {"error": "not found"})
            except ConfigError as problem:
                self._json(404, {"error": str(problem)})
            except ConnectionError:  # the browser left
                pass

        def _json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, allow_nan=False).encode()
            self._send(status, body, "application/json")

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", ui["port"]), Handler)
