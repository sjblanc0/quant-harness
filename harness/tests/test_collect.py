"""Collecting data: everything a feed delivered, at its own pace, within the space allowed."""

import json
import os
import tomllib

import numpy as np
import pandas as pd
import pytest

from strata_harness import archive, collector, places
from strata_harness.archive import Archive, NoRoom, read_size, show_size
from strata_harness.collector import Collector, Wanted, collect
from strata_harness.config import Workspace
from strata_harness.schedule import calendar

strata = pytest.importorskip("strata")

from tests.test_places import run, write  # noqa: E402

CAL = calendar("XNYS")
SYMBOLS = ["A", "B"]


def at(text):
    return pd.Timestamp(text, tz="UTC")


class Bars:
    """Prices that can be split, by minute or by day."""

    fields, per = ("close", "volume"), "symbol"

    def __init__(self, freq="1D"):
        self.freq, self.scale, self.asked, self.short = freq, {}, [], set()

    def fetch(self, symbols, start, end):
        self.asked.append((tuple(symbols), start, end))
        if self.freq == "1D":
            time = CAL.between(start, end).index
        else:
            hours = CAL.between(start, end).itertuples(index=False)
            spans = [pd.date_range(o, c, freq=self.freq, inclusive="left") for o, c in hours]
            time = spans[0].append(spans[1:])
        parts = [
            pd.DataFrame({
                "time": time, "symbol": s, "volume": 5.0,
                "close": (time.as_unit("s").asi8 / 1e6 + ord(s)) * self.scale.get(s, 1),
            }) for s in symbols if s not in self.short
        ]  # fmt: skip
        return pd.concat(parts)


def store(tmp_path, feed, limit=10**9, cal=CAL):
    about = {"use": "tests:Feed", "options": {}, "freq": feed.freq, "calendar": cal.name}
    about["per"] = getattr(feed, "per", "symbol")
    data = Archive(tmp_path, limit).dataset(about)
    return Wanted(about, feed, cal, SYMBOLS), data


@pytest.mark.parametrize("freq, bars", [("1D", 1), ("30min", 13)])
def test_every_bar_is_kept_once_and_none_before_it_ends(tmp_path, freq, bars):
    w, data = store(tmp_path, Bars(freq))
    middle = at("2024-06-05 15:45")  # a quarter into a bar
    collect(w, data, middle)
    done = data.read(at("2024-06-05"))
    assert len(done) == (0 if freq == "1D" else 2 * 4)
    assert (done["known_at"] <= middle).all()
    assert collect(w, data, middle) == 0
    collect(w, data, at("2024-06-11 21:00"))  # days without a daemon are made up for
    kept = data.read(at("2024-06-05"), at("2024-06-12"))
    assert len(kept) == 2 * 5 * bars and not kept.duplicated(["time", "symbol"]).any()
    assert list(kept["symbol"].unique()) == SYMBOLS
    assert (kept["known_at"] > kept["time"]).all()
    span = CAL.between(at("2024-06-05 12:00"), at("2024-06-11 21:00"))
    fed = w.feed.fetch(SYMBOLS, span["open"].iloc[0], span["close"].iloc[-1])
    assert np.array_equal(kept["close"], fed["close"])


def test_it_can_be_used_as_a_feed(tmp_path):
    from strata_harness.feeds import Connection, Pipes

    w, data = store(tmp_path, Bars("30min"))
    collect(w, data, at("2024-06-11 21:00"), since=at("2024-05-01"))
    pipe = {"fields": ["close"], "per": "symbol", "every": "30m"}
    plan = {"pipes": {"p": {"bars": 20, "sessions": 2, "feeds": ["x"]}}}
    about = {"recipe": {"pipes": {"p": pipe}}, "plan": plan, "universe": SYMBOLS}
    views = []
    for feed in (w.feed, data):
        pipes = Pipes(about, {"p": Connection(feed)}, CAL)
        pipes.load(at("2024-06-10 15:00"), at("2024-06-11 15:00"))
        views.append(pipes.view(at("2024-06-11 14:40"))["p"]["close"])
    assert np.array_equal(*views)


def test_after_a_split_the_whole_history_is_fetched_again(tmp_path):
    w, data = store(tmp_path, Bars())
    collect(w, data, at("2024-06-11 21:00"), since=at("2024-01-02"))
    before = data.read(symbols=["A"])
    w.feed.scale, w.feed.asked = {"A": 0.5}, []
    fresh = collect(w, data, at("2024-06-12 21:00"))
    assert [a[0] for a in w.feed.asked] == [("A", "B"), ("A",)]  # B's history is still right
    now = data.read(symbols=["A"])
    assert fresh == len(before) + 2 and len(now) == len(before) + 1
    assert np.allclose(now["close"][:-1], before["close"] / 2)
    raw = pd.concat(pd.read_parquet(p) for p in data.files())
    assert len(raw) == 3 * len(before) + 2  # what was delivered at first is still there


def test_a_small_correction_does_not_fetch_the_history_again(tmp_path):
    feed = Bars()
    w, data = store(tmp_path, feed)
    collect(w, data, at("2024-06-11 21:00"), since=at("2024-01-02"))
    real, feed.asked = feed.fetch, []

    def corrected(symbols, start, end):
        rows = real(symbols, start, end)
        rows.loc[rows["time"] == pd.Timestamp("2024-06-11"), "volume"] = 6.0
        rows.loc[rows["time"] == pd.Timestamp("2024-06-10"), "volume"] = np.nan  # a bad moment
        return rows

    feed.fetch = corrected
    assert collect(w, data, at("2024-06-12 21:00")) == 2 + 2 and len(feed.asked) == 1
    assert list(data.read(symbols=["A"])["volume"].iloc[-3:]) == [5, 6, 5]


def test_bars_that_arrive_late_are_collected_the_next_time(tmp_path):
    w, data = store(tmp_path, Bars())
    w.feed.short = {"B"}
    collect(w, data, at("2024-06-11 21:00"))
    assert set(data.read()["symbol"]) == {"A"}
    w.feed.short = set()
    collect(w, data, at("2024-06-12 21:00"))
    assert pd.Timestamp("2024-06-11 13:30Z") in set(data.read(symbols=["B"])["time"])


class Reports:
    freq, fields, per = "irregular", ("eps",), "market"

    def __init__(self):
        self.rows = [("2024-03-31", "2024-05-02 20:00Z", 1.0)]

    def fetch(self, symbols, start, end):
        rows = pd.DataFrame(self.rows, columns=["time", "known_at", "eps"])
        return rows.assign(**{c: pd.to_datetime(rows[c], utc=True) for c in ("time", "known_at")})


def test_irregular_values_keep_their_corrections(tmp_path):
    w, data = store(tmp_path, Reports())
    w.back = pd.Timedelta("400D")
    collect(w, data, at("2024-05-03"))
    w.feed.rows += [
        ("2024-03-31", "2024-05-20 20:00Z", 1.5),
        ("2024-06-30", "2024-08-01 20:00Z", 2.0),
    ]
    collect(w, data, at("2024-06-03"))
    rows = data.read()
    assert list(rows["eps"]) == [1.0, 1.5]  # and nothing that is not known yet
    assert "symbol" not in data.fetch([], at("2024-01-01"), at("2024-12-31"))


def test_the_oldest_months_of_the_largest_feed_make_room(tmp_path):
    days, daily = store(tmp_path, Bars())
    collect(days, daily, at("2024-06-11 21:00"), since=at("2024-01-02"))
    minutes, large = store(tmp_path, Bars("1min"), limit=700_000)
    collect(minutes, large, at("2024-06-11 21:00"), since=at("2024-01-02"))
    assert large.archive.size <= 700_000
    assert daily.span[0] == at("2024-01-02 14:30")
    first, last = large.span
    assert first > at("2024-02-01") and last == at("2024-06-11 19:59")
    # The newest months were fetched first, so that nothing was fetched only to be deleted.
    assert first.day <= 4
    small = Archive(tmp_path, 1000)
    with pytest.raises(NoRoom, match="too small for one month"):
        small.make_room()
    before = small.size
    with pytest.raises(NoRoom):
        collect(minutes, small.dataset(minutes.about), at("2024-06-12 21:00"))
    assert small.size == before  # and nothing more is written


def test_a_nearly_full_disk_is_left_alone(tmp_path, monkeypatch):
    w, data = store(tmp_path, Bars())
    monkeypatch.setattr(archive, "SPARE", 10**18)
    with pytest.raises(NoRoom, match="disk"):
        collect(w, data, at("2024-06-11 21:00"))


def test_many_small_files_are_joined(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "MANY", 3)
    w, data = store(tmp_path, Bars("30min"))
    for hour in range(14, 21):
        collect(w, data, at(f"2024-06-11 {hour}:00"))
    assert len(data.files()) < 5
    assert len(data.read()) == 2 * 13 * 6  # with the sessions before it


def test_a_feed_can_gain_fields(tmp_path):
    w, data = store(tmp_path, Bars())
    collect(w, data, at("2024-06-11 21:00"))
    plain = w.feed.fetch
    w.feed.fields = ("close", "volume", "vwap")
    w.feed.fetch = lambda *a: plain(*a).assign(vwap=3.0)
    collect(w, data, at("2024-06-12 21:00"))
    assert data.fields == ("close", "volume", "vwap") and data.read()["vwap"].notna().all()


RECIPE = """
name = "m"
decide = "daily at close+5m"
output.weights = "book"
pipes.bars = { fields = ["close"], per = "symbol", every = "1D" }
[layers]
r = { type = "return", of = "bars.close", bars = 2 }
book = { type = "long_short", of = "r", fraction = 0.5 }
"""


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setattr(places, "SYSTEM", tmp_path / "etc")
    monkeypatch.setenv("STRATA_HOME", str(tmp_path / "user"))
    root = tmp_path / "desk"
    for name, symbols in (("one", ["A", "B"]), ("two", ["B", "C"])):
        strata.build(tomllib.loads(RECIPE), universe=symbols, through="2024-05-31").save(
            write(root / f"{name}.sco", "")
        )
        write(root / "deployments" / f"{name}.toml", f'model = "{name}.sco"\n')
    return Workspace(root)


def test_deployments_share_what_they_have_in_common(desk):
    c = Collector(desk, desk.deployments())
    now = at("2024-06-11 21:00")
    c.run_due(now)
    (data,) = desk.archive().datasets()
    assert set(data.read()["symbol"]) == {"A", "B", "C"}
    assert set(data.fields) >= {"open", "close", "volume", "bid"}  # not just what is used today
    assert c.wanted[data.id].users == ["one", "two"]
    assert os.stat(data.folder).st_mode & 0o077 == 0


def test_it_is_done_once_after_each_close(desk, monkeypatch):
    done = []
    monkeypatch.setattr(collector, "collect", lambda w, data, now: (
        done.append(f"{now:%d %H:%M}"), data.note(until=now.isoformat())
    ))  # fmt: skip
    c = Collector(desk, desk.deployments())
    for now in pd.date_range("2024-06-07 13:00Z", "2024-06-11 21:00Z", freq="10min"):
        c.run_due(now)
    assert done == ["07 13:00", "07 20:30", "10 20:30", "11 20:30"]
    done.clear()
    c.every = "1h"
    for now in pd.date_range("2024-06-12 13:00Z", "2024-06-12 15:00Z", freq="10min"):
        c.run_due(now)
    assert done == ["12 13:00", "12 14:00", "12 15:00"]


def test_trouble_with_one_feed_does_not_keep_another(desk):
    write(desk.root / "broken.py", 'class Feed:\n    freq, fields = "1D", ("close",)\n'
          "    def fetch(self, *a):\n        raise OSError('no connection')\n")  # fmt: skip
    with open(desk.root / "deployments" / "one.toml", "a") as more:
        more.write('[feeds.bars]\nuse = "broken:Feed"\n')
    write(desk.root / "deployments" / "zero.toml", 'model = "gone.sco"\n')
    c = Collector(desk, desk.deployments())
    c.run_due(at("2024-06-11 21:00"))
    problems = {d.about["use"]: d.about.get("problem") for d in desk.archive().datasets()}
    assert problems == {"broken:Feed": "OSError: no connection", "synthetic": None}
    said = run("data", "-w", desk.root).output
    assert "no connection" in said and "two" in said and "of 10GB" in said


def test_the_commands(desk):
    said = run("collect", "one", "--since", "2024-01-02", "-w", desk.root).output
    assert "synthetic-1d" in said and "new rows" in said
    (data,) = desk.archive().datasets()
    assert data.span[0] == at("2024-01-02 14:30") and set(data.read()["symbol"]) == {"A", "B"}
    assert "2024-01-02" in run("data", "-w", desk.root).output
    with pytest.raises(Exception, match="use a day such as"):
        run("collect", "--since", "yesteryear", "-w", desk.root)
    write(desk.root / "config.toml", '[storage]\ncollect = false\npath = "disk"\nlimit = "1 MB"\n')
    assert "does not collect" in run("data", "-w", desk.root).output
    assert desk.archive().folder == desk.root / "disk" / "collected"


def test_one_round_of_the_daemon_collects_too(desk):
    run("tick", "-w", desk.root)
    (data,) = desk.archive().datasets()
    assert data.about["until"] and json.loads((data.folder / "about.json").read_text())


def test_sizes():
    assert read_size("2.5 gb") == 2_500_000_000 and show_size(2_500_000_000) == "2.5 GB"
    for wrong in ("0GB", "10", "GB"):
        with pytest.raises(ValueError):
            read_size(wrong)
