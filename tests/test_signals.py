"""Signal files: trading weights whose origin the harness never sees."""

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from quant_harness import Costs, Signal, backtest
from quant_harness.config import Deployment
from quant_harness.data import StaleData
from quant_harness.signals import SignalFile
from quant_harness.store import Store
from tests.test_engine import Clock, engine, market


def write(path, rows, through, universe=("AAA", "BBB"), version=1):
    frame = pd.DataFrame(rows, columns=["session", "symbol", "weight"])
    frame["published_at"] = "2024-06-01T00:00:00+00:00"
    meta = dict(schema_version=version, name="s", through=through, universe=list(universe))
    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(table.replace_schema_metadata({"signal": json.dumps(meta)}), path)
    return str(path)


ROWS = [
    ("2024-06-03", "AAA", 0.6),
    ("2024-06-03", "BBB", -0.4),
    ("2024-06-05", "", 0.0),  # to cash
]


def test_it_trades_each_decision_once_at_the_next_open(tmp_path):
    path = write(tmp_path / "s.parquet", ROWS, "2024-06-10")
    model = Signal(path)
    store = Store()
    e = engine(model, store, Clock("2024-06-03 21:00Z"))
    for day in ("04", "05", "06", "07"):
        e.run_due(Clock(f"2024-06-{day} 13:01Z"))
        e.run_due(Clock(f"2024-06-{day} 20:30Z"))
    fills = [(f["at"][:16], f["symbol"]) for f in reversed(store.rows("fills", "t@paper"))]
    assert sorted(fills) == [
        ("2024-06-04T13:30", "AAA"),
        ("2024-06-04T13:30", "BBB"),
        ("2024-06-06T13:30", "AAA"),
        ("2024-06-06T13:30", "BBB"),
    ]
    assert e.broker.account().positions == {}


def test_it_waits_for_a_late_file_and_never_trades_an_old_one(tmp_path):
    path = tmp_path / "s.parquet"
    early = [("2024-05-31", "AAA", 0.5)]
    write(path, early, "2024-05-31")
    store = Store()
    e = engine(Signal(str(path)), store, Clock("2024-06-03 21:00Z"))
    assert e.run_due(Clock("2024-06-04 13:01Z")) is False
    assert store.rows("events", "t@paper") == []
    write(path, early + ROWS[:2], "2024-06-03")
    assert e.run_due(Clock("2024-06-04 13:05Z"))
    assert store.rows("events", "t@paper")[0]["status"] == "done"
    e.run_due(Clock("2024-06-05 13:20Z"))  # nothing new arrived within the grace period
    assert store.rows("events", "t@paper")[0]["status"] in ("missed", "failed")


def test_a_backtest_past_the_end_of_the_file_says_so(tmp_path):
    model = Signal(write(tmp_path / "s.parquet", ROWS, "2024-06-05"))
    assert backtest(model, market(model), "2024-06-03", "2024-06-05", costs=Costs()).fills
    with pytest.raises(StaleData, match="ends 2024-06-05"):
        backtest(model, market(model), "2024-06-03", "2024-06-14")


def test_the_universe_and_path_come_from_the_workspace(tmp_path):
    (tmp_path / "signals").mkdir()
    (tmp_path / "deployments").mkdir()
    write(tmp_path / "signals" / "s.parquet", ROWS, "2024-06-05")
    (tmp_path / "deployments" / "s.toml").write_text(
        'model = "quant_harness:Signal"\nsymbols = "signals/s.parquet"\n'
        '[params]\npath = "signals/s.parquet"\n'
    )
    d = Deployment.read(tmp_path / "deployments" / "s.toml")
    assert d.symbols == ["AAA", "BBB"]
    assert d.build_model().signal.targets["2024-06-05"] == {}


@pytest.mark.parametrize(
    ("rows", "through", "version", "message"),
    [
        (ROWS, "2024-06-05", 2, "version 1"),
        (ROWS + ROWS[:1], "2024-06-05", 1, "repeats"),
        (ROWS, "2024-06-04", 1, "after 2024-06-04"),
        ([("2024-06-03", "AAA", float("nan"))], "2024-06-05", 1, "finite"),
    ],
)
def test_bad_files_are_refused(tmp_path, rows, through, version, message):
    path = write(tmp_path / "s.parquet", rows, through, version=version)
    with pytest.raises(ValueError, match=message):
        SignalFile.read(path)


def test_a_missing_price_is_tolerated_only_when_small(tmp_path):
    rows = [("2024-06-03", "AAA", 0.9), ("2024-06-03", "GONE", 0.01)]
    for weight, status in ((0.01, "done"), (0.10, "failed")):
        rows[1] = ("2024-06-03", "GONE", weight)
        path = write(tmp_path / "s.parquet", rows, "2024-06-03", ("AAA", "GONE"))
        store = Store()
        e = engine(Signal(path), store, Clock("2024-06-03 21:00Z"))
        e.run_due(Clock("2024-06-04 13:01Z"))
        assert store.rows("events", "t@paper")[0]["status"] == status
