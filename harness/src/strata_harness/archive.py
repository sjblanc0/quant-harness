"""Collected data: what the feeds delivered, kept on disk for training and backtests.

Each feed has a folder with one more folder for each month of its rows. Files are only ever added:
a value that a feed changes later is written again with a later ``received_at``, and reading gives
the newest. When the space runs out, the oldest months go.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyarrow.dataset import dataset

IRREGULAR = "irregular"
KEYS = ("time", "symbol", "known_at", "received_at")
ABOUT = "about.json"
SMALL, MANY = 32_000_000, 30  # files below this many bytes are joined once there are that many
SPARE = 1_000_000_000  # never fill a disk beyond this: trading needs to write as well


class NoRoom(Exception):
    """There is not enough space for more data."""


class Archive:
    """All datasets of a workspace, and the space they may use together."""

    def __init__(self, folder: Path, limit: int):
        self.folder, self.limit = Path(folder), limit

    def datasets(self) -> list[Dataset]:
        return [Dataset(self, path.parent) for path in sorted(self.folder.glob(f"*/{ABOUT}"))]

    def dataset(self, about: dict) -> Dataset:
        """The one for a feed, made if there is none. ``about`` says which feed it is: its class,
        options, freq, per and calendar. Another option means another dataset."""
        text = json.dumps(about, sort_keys=True, default=str)
        plain = re.sub(r"[^a-z0-9]+", "-", about["use"].lower()).strip("-")
        code = hashlib.sha256(text.encode()).hexdigest()[:8]
        found = Dataset(self, self.folder / f"{plain}-{about['freq'].lower()}-{code}")
        if not (found.folder / ABOUT).exists():
            found.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            found.note(**json.loads(text))
        return found

    @property
    def size(self) -> int:
        return sum(data.size for data in self.datasets())

    def make_room(self) -> list[Path]:
        """Delete months until everything fits, and say which.

        Each time the oldest month of the largest dataset goes. So minutes never push out days,
        which take little space and are worth keeping for long.
        """
        gone: list[Path] = []
        sizes = {data.folder: data.size for data in self.datasets()}
        while sum(sizes.values()) > self.limit:
            months = {f: sorted(f.glob("????-??")) for f in sizes}
            long = [f for f in sizes if len(months[f]) > 1]
            if not long:
                raise NoRoom(f"the limit of {show_size(self.limit)} is too small for one month")
            month = months[max(long, key=sizes.__getitem__)][0]
            size = _size(month)
            with self._lock():
                shutil.rmtree(month)
            sizes[month.parent] -= size
            gone.append(month)
        return gone

    def require_space(self) -> None:
        if self.size > self.limit:
            self.make_room()
        if (free := shutil.disk_usage(self.folder).free) < SPARE:
            raise NoRoom(f"the disk has only {show_size(free)} left")

    @contextmanager
    def _lock(self, shared: bool = False) -> Iterator[None]:
        """Nobody reads while files are being replaced. This also holds between processes."""
        with open(self.folder / "lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
            yield


class Dataset:
    """What one feed delivered. It can be used as a feed itself."""

    def __init__(self, archive: Archive, folder: Path):
        self.archive, self.folder, self.id = archive, folder, folder.name

    @property
    def about(self) -> dict:
        try:
            return json.loads((self.folder / ABOUT).read_text())
        except FileNotFoundError:
            return {}

    def note(self, **facts) -> None:
        """Remember something about it, such as how far it has been collected."""
        text = json.dumps(self.about | facts, indent=1, default=str)
        _replace(self.folder / ABOUT, lambda draft: draft.write_text(text))

    freq = property(lambda self: self.about["freq"])
    per = property(lambda self: self.about["per"])

    @property
    def keys(self) -> list[str]:
        """What makes two rows the same: an irregular feed can correct a value at a known time."""
        return ["symbol", "time", *(["known_at"] if self.freq == IRREGULAR else [])]

    @property
    def fields(self) -> tuple[str, ...]:
        return tuple(name for name in self._schema().names if name not in KEYS)

    @property
    def size(self) -> int:
        return _size(self.folder)

    @property
    def span(self) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        """The times of the oldest and the newest row."""
        months = sorted({path.parent for path in self.files()})
        if not months:
            return None
        ends = [
            pc.min_max(pq.read_table(path, columns=["time"])["time"]).as_py()
            for month in {months[0], months[-1]}
            for path in month.glob("*.parquet")
        ]
        low, high = min(e["min"] for e in ends), max(e["max"] for e in ends)
        return pd.Timestamp(low), pd.Timestamp(high)

    def files(
        self, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None
    ) -> list[Path]:
        """The files with rows from ``start`` to ``end``, for tools that read Parquet themselves."""
        first = f"{start:%Y-%m}" if start is not None else ""
        last = f"{end:%Y-%m}" if end is not None else "~"
        return [p for p in sorted(self.folder.glob("????-??/*.parquet"))
                if first <= p.parent.name <= last]  # fmt: skip

    def _schema(self, files: list[Path] | None = None) -> pa.Schema:
        """A feed may have gained fields since the first file."""
        files = self.files() if files is None else files
        schemas = [pq.read_schema(path).remove_metadata() for path in files]
        return pa.unify_schemas(schemas) if schemas else pa.schema([])

    def read(
        self,
        start: pd.Timestamp | None = None,
        end: pd.Timestamp | None = None,
        symbols: list[str] | None = None,
        fields: list[str] | None = None,
    ) -> pd.DataFrame:
        """Rows with a time from ``start`` to ``end``, each as it was last delivered, by symbol and
        time: time, symbol, known_at, received_at and the fields."""
        if not self.folder.exists():
            return pd.DataFrame(columns=[*KEYS, *(fields or [])])
        with self.archive._lock(shared=True):
            files = self.files(start, end)
            schema = self._schema(files)
            fields = [f for f in schema.names if f not in KEYS] if fields is None else fields
            wanted = None
            for column, compare, value in (
                ("time", pc.greater_equal, start),
                ("time", pc.less_equal, end),
                ("symbol", pc.is_in, None if symbols is None else pa.array(symbols, pa.string())),
            ):
                if value is not None:
                    test = compare(pc.field(column), value)
                    wanted = test if wanted is None else wanted & test
            if not files:
                return pd.DataFrame(columns=[*KEYS, *fields])
            have = [name for name in (*KEYS, *fields) if name in schema.names]
            table = dataset(files, schema=schema).to_table(columns=have, filter=wanted)
        rows = table.to_pandas().reindex(columns=[*KEYS, *fields])
        rows = rows.sort_values([*self.keys, "received_at"], kind="stable")
        return rows.drop_duplicates(self.keys, keep="last").reset_index(drop=True)

    def fetch(self, symbols, start, end):
        rows = self.read(start, end, None if self.per == "market" else symbols)
        return rows.drop(columns=["received_at", *(["symbol"] if self.per == "market" else [])])

    def add(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Save the rows that are new or have changed, and return those, with a column ``changed``.

        ``rows`` is like what `read` returns.
        """
        fields = [name for name in rows.columns if name not in KEYS]
        rows = rows.drop_duplicates(self.keys, keep="last").reset_index(drop=True)
        if rows.empty:
            return rows.assign(changed=False)
        old = self.read(rows["time"].min(), rows["time"].max(), fields=fields)
        both = rows[self.keys].merge(old, on=self.keys, how="left", indicator=True)
        known = (both["_merge"] == "both").to_numpy()
        new, before = (t[fields].to_numpy(dtype=float) for t in (rows, both))
        # A value that is suddenly missing is no news: the feed may have a bad moment.
        differs = ~np.isnan(new) & ~np.isclose(new, before, rtol=1e-9, atol=0)
        fresh = rows.assign(changed=known)[~known | differs.any(axis=1)]
        if len(fresh):
            self.archive.require_space()
            for month, part in fresh.drop(columns="changed").groupby(
                fresh["time"].dt.strftime("%Y-%m")
            ):
                self._write(month, part)
        return fresh

    def _write(self, month: str, rows: pd.DataFrame) -> None:
        folder = self.folder / month
        folder.mkdir(mode=0o700, exist_ok=True)
        table = pa.Table.from_pandas(rows.sort_values(self.keys), preserve_index=False)
        with self.archive._lock():
            _save(table, folder)
            small = [p for p in sorted(folder.glob("*.parquet")) if p.stat().st_size < SMALL]
            if len(small) > MANY:
                schema = self._schema(small)
                _save(dataset(small, schema=schema).to_table(), folder)
                for path in small:  # a crash before this leaves rows twice, which is harmless
                    path.unlink()


def _save(table: pa.Table, folder: Path) -> None:
    def write(draft: Path) -> None:
        pq.write_table(table, draft, compression="zstd")

    _replace(folder / f"{uuid.uuid4().hex}.parquet", write)


def _replace(path: Path, write) -> None:
    """Nobody ever sees half a file."""
    draft = path.with_name(f".{path.name}.{os.getpid()}.draft")
    try:
        write(draft)
        os.replace(draft, path)
    finally:
        draft.unlink(missing_ok=True)


def _size(folder: Path) -> int:
    return sum(path.stat().st_size for path in folder.glob("**/*.parquet"))


UNITS = {"KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12}


def read_size(text: str) -> int:
    """ "500MB" or "2.5 TB" in bytes."""
    found = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGT]B)", text.strip().upper())
    if not found or not float(found[1]):
        raise ValueError(f'{text!r} is not a size such as "500MB" or "10GB"')
    return int(float(found[1]) * UNITS[found[2]])


def show_size(size: float) -> str:
    unit = next((u for u in reversed(UNITS) if size >= UNITS[u]), "KB")
    return f"{size / UNITS[unit]:.1f} {unit}"
