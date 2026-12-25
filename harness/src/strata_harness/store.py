"""Durable memory: one SQLite file holds what happened, what was fitted and what comes next."""

from __future__ import annotations

import hashlib
import json
import pickle
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    deployment TEXT, kind TEXT, at TEXT, status TEXT, detail TEXT, updated TEXT,
    PRIMARY KEY (deployment, kind, at)
);
CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY, deployment TEXT, at TEXT, symbol TEXT, qty REAL, price REAL,
    status TEXT, detail TEXT, kind TEXT, limit_price REAL, filled REAL, filled_price REAL
);
CREATE TABLE IF NOT EXISTS fills (
    id TEXT PRIMARY KEY, deployment TEXT, at TEXT, symbol TEXT, qty REAL, price REAL, cost REAL
);
CREATE TABLE IF NOT EXISTS equity (
    deployment TEXT, at TEXT, equity REAL, PRIMARY KEY (deployment, at)
);
CREATE TABLE IF NOT EXISTS fits (
    deployment TEXT, at TEXT, fitted BLOB, PRIMARY KEY (deployment, at)
);
CREATE TABLE IF NOT EXISTS recordings (
    deployment TEXT, at TEXT, model TEXT, weights TEXT, inputs BLOB, PRIMARY KEY (deployment, at)
);
CREATE TABLE IF NOT EXISTS recorded_models (id TEXT PRIMARY KEY, data BLOB);
CREATE TABLE IF NOT EXISTS state (
    deployment TEXT, key TEXT, value TEXT, PRIMARY KEY (deployment, key)
);
"""


ORDER_COLUMNS = {"kind": "TEXT", "limit_price": "REAL", "filled": "REAL", "filled_price": "REAL"}


def stamp(time: pd.Timestamp) -> str:
    """Fixed-width UTC text, so that text order is time order."""
    return pd.Timestamp(time).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class Store:
    """All records of all deployments. Open one per thread; SQLite handles the sharing."""

    def __init__(self, path: Path | str = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        if path != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        have = {row["name"] for row in self.db.execute("PRAGMA table_info(orders)")}
        for column, kind in ORDER_COLUMNS.items():  # a file from before there were these
            if column not in have:
                try:
                    self.db.execute(f"ALTER TABLE orders ADD COLUMN {column} {kind}")
                except sqlite3.OperationalError as problem:
                    if "duplicate column" not in str(problem):  # another process was faster
                        raise

    # events ---------------------------------------------------------------------------
    def record(self, name: str, kind: str, at: pd.Timestamp, status: str, detail: str = ""):
        self.db.execute(
            "INSERT OR REPLACE INTO events VALUES (?,?,?,?,?,?)",
            (name, kind, stamp(at), status, detail, stamp(pd.Timestamp.now("UTC"))),
        )

    def status(self, name: str, kind: str, at: pd.Timestamp) -> str | None:
        row = self.db.execute(
            "SELECT status FROM events WHERE deployment=? AND kind=? AND at=?",
            (name, kind, stamp(at)),
        ).fetchone()
        return row and row[0]

    def amend(self, name: str, kind: str, at: pd.Timestamp, detail: str) -> None:
        """Add to what was said about an event."""
        self.db.execute(
            "UPDATE events SET detail = CASE detail WHEN '' THEN ? ELSE detail || '; ' || ? END"
            " WHERE deployment=? AND kind=? AND at=?",
            (detail, detail, name, kind, stamp(at)),
        )

    def mark_interrupted(self, name: str) -> list[str]:
        """Anything still 'started' was cut off by a crash. It is never run twice.

        Returns the kinds of these events.
        """
        found = self.db.execute(
            "SELECT kind FROM events WHERE deployment=? AND status='started'", (name,)
        ).fetchall()
        self.db.execute(
            "UPDATE events SET status='interrupted', detail='the process stopped mid-event'"
            " WHERE deployment=? AND status='started'",
            (name,),
        )
        return [row["kind"] for row in found]

    # orders, fills, equity --------------------------------------------------------------
    def add_order(self, name: str, order, status: str, detail: str = "") -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO orders (id, deployment, at, symbol, qty, price, status, detail,"
            " kind, limit_price) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                order.id, name, stamp(order.at), order.symbol, order.qty, order.price, status,
                detail, order.kind, order.limit,
            ),
        )  # fmt: skip

    def update_order(
        self, id: str, status: str, filled: float, price: float | None, detail: str = ""
    ) -> None:
        self.db.execute(
            "UPDATE orders SET status=?, filled=?, filled_price=?, detail=? WHERE id=?",
            (status, filled, price, detail, id),
        )

    def add_fills(self, name: str, fills: list) -> None:
        self.db.executemany(
            "INSERT OR IGNORE INTO fills VALUES (?,?,?,?,?,?,?)",
            [(f.id, name, stamp(f.at), f.symbol, f.qty, f.price, f.cost) for f in fills],
        )

    def add_equity(self, name: str, marks: list[tuple[pd.Timestamp, float]]) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO equity VALUES (?,?,?)",
            [(name, stamp(at), value) for at, value in marks],
        )

    def equity(self, name: str) -> pd.Series:
        rows = self.db.execute(
            "SELECT at, equity FROM equity WHERE deployment=? ORDER BY at", (name,)
        ).fetchall()
        index = pd.to_datetime([r["at"] for r in rows], utc=True)
        return pd.Series([r["equity"] for r in rows], index=index, dtype=float)

    def rows(self, table: str, name: str, limit: int = 100) -> list[dict]:
        """The newest rows of events, orders or fills."""
        if table not in ("events", "orders", "fills"):
            raise ValueError(table)
        found = self.db.execute(
            f"SELECT * FROM {table} WHERE deployment=? ORDER BY at DESC, rowid DESC LIMIT ?",
            (name, limit),
        )
        return [dict(r) for r in found]

    # fitted models ------------------------------------------------------------------------
    def save_fit(self, name: str, at: pd.Timestamp, fitted: Any, keep: int = 5) -> bool:
        """Put a new model in charge, and drop the oldest ones beyond ``keep``.

        False if it is the newest one again: then nothing changes, and a rollback stands.
        """
        blob = pickle.dumps(fitted)
        same = (kept := self.fits(name)) and self._blob(name, kept[0][0]) == blob
        if same and self.get(name, "active"):
            return False
        self.db.execute("BEGIN IMMEDIATE")
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO fits VALUES (?,?,?)", (name, stamp(at), blob))
            self.set(name, "active", stamp(at))
            self.db.execute(
                "DELETE FROM fits WHERE deployment=? AND at NOT IN"
                " (SELECT at FROM fits WHERE deployment=? ORDER BY at DESC LIMIT ?) AND at<>?",
                (name, name, max(keep, 1), stamp(at)),
            )
        return True

    def fits(self, name: str) -> list[tuple[str, int]]:
        """(version, bytes) of every model kept, newest first. A version is when it was fitted."""
        rows = self.db.execute(
            "SELECT at, length(fitted) FROM fits WHERE deployment=? ORDER BY at DESC", (name,)
        )
        return [tuple(r) for r in rows]

    def load_fit(self, name: str, version: str) -> Any:
        return pickle.loads(self._blob(name, version))

    def _blob(self, name: str, version: str) -> bytes:
        row = self.db.execute(
            "SELECT fitted FROM fits WHERE deployment=? AND at=?", (name, version)
        ).fetchone()
        return row[0]

    # recorded decisions -------------------------------------------------------------------
    def add_recording(
        self,
        name: str,
        at: pd.Timestamp,
        model: bytes,
        weights: dict[str, float] | None,
        inputs: bytes,
        keep: int,
    ) -> None:
        """Save what a decision saw, and drop the oldest recordings beyond ``keep``."""
        used = hashlib.sha256(model).hexdigest()  # decisions of one version share its file
        self.db.execute("BEGIN IMMEDIATE")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO recorded_models VALUES (?,?)", (used, model))
            self.db.execute(
                "INSERT OR REPLACE INTO recordings VALUES (?,?,?,?,?)",
                (name, stamp(at), used, None if weights is None else json.dumps(weights), inputs),
            )
            self.db.execute(
                "DELETE FROM recordings WHERE deployment=? AND at NOT IN"
                " (SELECT at FROM recordings WHERE deployment=? ORDER BY at DESC LIMIT ?)",
                (name, name, keep),
            )
            self.db.execute(
                "DELETE FROM recorded_models WHERE id NOT IN (SELECT model FROM recordings)"
            )

    def recordings(self, name: str) -> list[str]:
        """When each recorded decision was, newest first."""
        rows = self.db.execute(
            "SELECT at FROM recordings WHERE deployment=? ORDER BY at DESC", (name,)
        )
        return [r["at"] for r in rows]

    def recording(self, name: str, at: str) -> tuple[bytes, str | None, bytes]:
        """The model, the weights it gave as JSON, and its inputs."""
        row = self.db.execute(
            "SELECT m.data, r.weights, r.inputs FROM recordings r"
            " JOIN recorded_models m ON m.id = r.model WHERE r.deployment=? AND r.at=?",
            (name, at),
        ).fetchone()
        return tuple(row)

    # state ------------------------------------------------------------------------------
    def get(self, name: str, key: str, default: Any = None) -> Any:
        row = self.db.execute(
            "SELECT value FROM state WHERE deployment=? AND key=?", (name, key)
        ).fetchone()
        return default if row is None else json.loads(row[0])

    def set(self, name: str, key: str, value: Any) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO state VALUES (?,?,?)", (name, key, json.dumps(value))
        )

    def clear(self, name: str) -> None:
        for table in ("events", "orders", "fills", "equity", "fits", "recordings", "state"):
            self.db.execute(f"DELETE FROM {table} WHERE deployment=?", (name,))


class Ledger:
    """The records of one backtest, with as much of `Store` as an engine needs. Nothing is
    written anywhere: that would take longer than the backtest."""

    def __init__(self):
        self.events: list[tuple[pd.Timestamp, str, str, str]] = []
        self.orders: list[tuple] = []
        self.fills: list = []
        self.marks: dict[pd.Timestamp, float] = {}
        self.targets: list[tuple[pd.Timestamp, dict[str, float]]] = []
        self._done: set[tuple[str, pd.Timestamp]] = set()
        self._state: dict[str, str] = {}
        self._now: pd.Timestamp | None = None

    def record(self, name, kind, at, status, detail=""):
        self._done.add((kind, at))
        self._now = at
        if status != "started":
            self.events.append((at, kind, status, detail))

    def status(self, name, kind, at):
        return "done" if (kind, at) in self._done else None

    def amend(self, name, kind, at, detail):
        for i in range(len(self.events) - 1, -1, -1):
            if self.events[i][:2] == (at, kind):
                before = self.events[i]
                said = f"{before[3]}; {detail}" if before[3] else detail
                self.events[i] = (*before[:3], said)
                return

    def add_order(self, name, order, status, detail=""):
        self.orders.append((order, status, detail))

    def update_order(self, id, status, filled, price, detail=""):
        pass  # the fills say it all

    def add_fills(self, name, fills):
        self.fills += fills

    def add_equity(self, name, marks):
        self.marks |= dict(marks)

    def equity(self, name) -> pd.Series:
        index = pd.DatetimeIndex(list(self.marks), tz="UTC").as_unit("us")
        return pd.Series(list(self.marks.values()), index=index, dtype=float)

    def get(self, name, key, default=None):
        return json.loads(self._state[key]) if key in self._state else default

    def set(self, name, key, value):
        if key == "targets":
            self.targets.append((self._now, value))
        else:
            self._state[key] = json.dumps(value)  # a model may remember only what this can hold
