"""Feeds connected to the pipes of a real Strata model."""

import json
import re
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import strata

from strata_harness import Calendar, Connection, FeedError, Parquet, Pipes, Synthetic
from strata_harness.config import ConfigError, Deployment

CAL = Calendar()
SYMBOLS = ["AAA", "BBB", "CCC"]
RECIPE = """
name = "mix"
decide = "every 30m"
[pipes.bars]
fields = ["close", "volume"]
per = "symbol"
every = "5m"
[pipes.quotes]
fields = ["bid", "ask"]
per = "symbol"
every = "5m"
[pipes.filings]
fields = ["book"]
per = "symbol"
every = "irregular"
max_age = "200D"
[layers]
r3 = { type = "return", of = "bars.close", bars = 3 }
usual = { type = "past_sessions_mean", of = "bars.volume", sessions = 2 }
spread = { type = "spread_bps", of = "quotes" }
value = { type = "ratio", of = ["filings.book", "bars.close"] }
one = { type = "ratio", of = ["r3", "usual"] }
two = { type = "ratio", of = ["one", "spread"] }
all = { type = "difference", of = ["two", "value"] }
book = { type = "long_short", of = "all", fraction = 0.34 }
[output]
weights = "book"
"""
MODEL = strata.build(tomllib.loads(RECIPE), universe=SYMBOLS, through="2024-01-31")
NOW = pd.Timestamp("2024-06-03 15:00", tz="UTC")  # 11:00 in New York, a Monday


class Table:
    """A feed that answers from a frame, and remembers what it was asked."""

    def __init__(self, rows, freq="5m", per="symbol"):
        self.rows, self.freq, self.per, self.asked = rows, freq, per, []

    @property
    def fields(self):
        return tuple(self.rows.columns.drop(["time", "symbol", "known_at"], errors="ignore"))

    def fetch(self, symbols, start, end):
        self.asked.append((start, end))
        time = pd.to_datetime(self.rows["time"], utc=True)
        return self.rows[(time >= start) & (time <= end)]


def filings(**more):
    rows = {
        "time": pd.to_datetime(["2023-12-31", "2024-03-31", "2023-12-31", "2023-12-31"]),
        "symbol": ["AAA", "AAA", "BBB", "CCC"],
        "known_at": pd.to_datetime(
            ["2024-02-01 00:00", "2024-06-03 15:30", "2024-02-01 00:00", "2024-02-01 00:00"]
        ),
        "book": [10.0, 11.0, 20.0, 30.0],
    }
    rows["known_at"] = rows["known_at"].tz_localize("UTC")
    return Table(pd.DataFrame({**rows, **more}), "irregular")


def connect(**changes):
    feeds = {"bars": Synthetic("5m"), "quotes": Synthetic("5m"), "filings": filings(), **changes}
    feeds = {k: v if isinstance(v, Connection) else Connection(v) for k, v in feeds.items() if v}
    return Pipes(json.loads(MODEL.describe()), feeds, CAL)


def bars(end=NOW):
    return Synthetic("5m").fetch(SYMBOLS, end - pd.Timedelta("20D"), end)


def same(a, b):
    assert a.keys() == b.keys()
    for pipe in a:
        for name in a[pipe]:
            np.testing.assert_array_equal(a[pipe][name], b[pipe][name], err_msg=f"{pipe}.{name}")


def test_a_model_runs_on_what_the_feeds_deliver():
    pipes = connect()
    pipes.load(NOW, NOW)
    layers = MODEL.layers(pipes.view(NOW))
    wide = bars().pivot(index="time", columns="symbol")
    wide = wide[wide.index < NOW]  # the bar that starts now has not ended
    close, volume = wide["close"], wide["volume"]
    np.testing.assert_allclose(layers["r3"], close.iloc[-1] / close.iloc[-4] - 1)
    days = volume.groupby(volume.index.date).mean()
    np.testing.assert_allclose(layers["usual"], days.iloc[-3:-1].mean())
    bid, ask = wide["bid"].iloc[-1], wide["ask"].iloc[-1]
    np.testing.assert_allclose(layers["spread"], (ask - bid) / (ask + bid) * 2e4)
    np.testing.assert_allclose(layers["value"], [10, 20, 30] / close.iloc[-1])
    assert sorted(MODEL.run(pipes.view(NOW)).values()) == [-0.5, 0.0, 0.5]


def test_loading_a_long_period_shows_each_moment_the_same_as_loading_it_alone():
    period = connect()
    end = pd.Timestamp("2024-06-04 20:00", tz="UTC")
    period.load(NOW, end)
    step = connect()
    for now in pd.date_range(NOW, end, freq="95min"):
        step.refresh(now)
        alone = connect()
        alone.load(now, now)
        same(period.view(now), alone.view(now))
        same(step.view(now), alone.view(now))


def test_a_value_is_hidden_until_it_was_known():
    pipes = connect()
    pipes.load(NOW, NOW + pd.Timedelta("1h"))
    book = [pipes.view(NOW + pd.Timedelta(m, "min"))["filings"]["book"][0, 0] for m in (0, 29, 30)]
    assert book == [10, 10, 11]
    # Old by what it describes, however recently it came in.
    july = pd.Timestamp("2024-08-01 15:00", tz="UTC")
    pipes.load(july, july)
    np.testing.assert_array_equal(pipes.view(july)["filings"]["book"], [[11, np.nan, np.nan]])


def test_the_last_correction_wins_but_not_over_a_newer_value():
    day = pd.Timestamp("2024-05-01", tz="UTC")
    rows = pd.DataFrame(
        {
            "time": pd.to_datetime(["2024-03-31", "2023-12-31", "2024-03-31"]),
            "symbol": "AAA",
            "known_at": [day, day + pd.Timedelta("1D"), day + pd.Timedelta("2D")],
            "book": [1.0, 2.0, 3.0],
        }
    )
    pipes = connect(filings=Table(rows, "irregular"))
    pipes.load(day, day + pd.Timedelta("3D"))
    seen = [pipes.view(day + pd.Timedelta(d, "D"))["filings"]["book"][0, 0] for d in (0, 1, 2)]
    assert seen == [1, 1, 3]


def test_reports_are_the_bars_of_an_irregular_pipe():
    model = strata.build(
        tomllib.loads("""
name = "m"
decide = "daily at close+5m"
[pipes.reports]
fields = ["sales", "time"]
per = "symbol"
every = "irregular"
max_age = "200D"
if_missing = "blank"
[pipes.now]
fields = ["days"]
per = "market"
every = "irregular"
from = "clock"
[layers]
year = { type = "rolling_sum", of = "reports.sales", window = 4 }
growth = { type = "return", of = "reports.sales", bars = 4 }
all = { type = "formula", of = ["year", "growth", "age"], value = "year + growth + age" }
book = { type = "weights", of = "all" }
[layers.age]
type = "formula"
of = ["now.days", "reports.time"]
value = "now.days - reports.time"
[output]
weights = "book"
"""),
        universe=SYMBOLS,
        through="2024-01-31",
    )
    ends = pd.date_range("2022-12-31", periods=6, freq="QE")  # the last one is 2024-03-31
    rows = pd.concat(
        pd.DataFrame(
            {
                "time": ends,
                "known_at": (ends + pd.Timedelta("45D")).tz_localize("UTC"),
                "symbol": symbol,
                "sales": np.arange(1.0, 7.0) * scale,
            }
        )
        for symbol, scale in (("AAA", 1), ("BBB", 10), ("CCC", 1))
    )
    third = rows["time"] == ends[3]
    corrected = rows[third & (rows["symbol"] == "BBB")].assign(sales=400.0)
    corrected["known_at"] = pd.Timestamp("2024-06-10", tz="UTC")
    rows = rows[(rows["symbol"] != "CCC") | (rows["time"] < "2023-10-01")]  # it stopped reporting
    feed = Table(pd.concat([corrected, rows.sample(frac=1, random_state=1)]), "irregular")
    pipes = Pipes(json.loads(model.describe()), {"reports": Connection(feed)}, CAL)
    start, end = pd.Timestamp("2024-05-10 20:05", tz="UTC"), pd.Timestamp("2024-06-12", tz="UTC")
    pipes.load(start, end)
    assert feed.asked[0][0] == start - pd.Timedelta("730D")

    def at(now):
        found = model.layers(pipes.view(now))
        return [found[name] for name in ("year", "growth", "age")]

    year, growth, age = at(start)  # before the last report was known
    np.testing.assert_allclose(year, [2 + 3 + 4 + 5, 140, np.nan])
    np.testing.assert_allclose(growth, [4, 4, np.nan])
    np.testing.assert_allclose(
        age[:2], (start - pd.Timestamp("2023-12-31", tz="UTC")).total_seconds() / 86400
    )
    year, growth, age = at(pd.Timestamp("2024-06-03 20:05", tz="UTC"))
    np.testing.assert_allclose(year, [3 + 4 + 5 + 6, 180, np.nan])
    np.testing.assert_allclose(growth, [2, 2, np.nan])
    year = at(end)[0]  # BBB corrected an earlier report, and still has just one per quarter
    np.testing.assert_allclose(year, [18, 30 + 400 + 50 + 60, np.nan])


def test_a_late_bar_is_missing_and_never_replaced_by_an_older_one():
    rows = bars()
    last = NOW - pd.Timedelta("5min")
    gone = rows[(rows["time"] < last) | (rows["symbol"] == "AAA")]
    pipes = connect(quotes=Table(gone))
    pipes.load(NOW, NOW)
    assert np.isnan(pipes.view(NOW)["quotes"]["bid"]).tolist() == [[False, True, True]]
    assert MODEL.run(pipes.view(NOW)).keys() == {"AAA"}

    late = rows.assign(known_at=rows["time"] + pd.Timedelta("5min"))
    late.loc[(late["time"] == last) & (late["symbol"] == "BBB"), "known_at"] += pd.Timedelta("9min")
    pipes = connect(bars=Table(late))
    pipes.load(NOW, NOW + pd.Timedelta("10min"))
    assert np.isnan(pipes.view(NOW)["bars"]["close"][-1]).tolist() == [False, True, False]
    later = pipes.view(NOW + pd.Timedelta("9min"))["bars"]["close"]
    assert not np.isnan(later[-2]).any()


def test_only_as_much_as_needed_is_fetched():
    feed, quotes = Table(bars(NOW + pd.Timedelta("1D"))), Table(bars(NOW + pd.Timedelta("1D")))
    pipes = connect(bars=feed, quotes=quotes)
    pipes.refresh(NOW)
    pipes.refresh(NOW + pd.Timedelta("30min"))
    opened = pd.Timestamp("2024-06-03 13:30", tz="UTC")
    assert feed.asked[0][0] < NOW - pd.Timedelta("7D") and feed.asked[1][0] == opened
    assert quotes.asked[0][0] == NOW - pd.Timedelta("5min")
    pipes.refresh(NOW + pd.Timedelta("1D"))  # a new session: a split may have changed history
    assert feed.asked[2][0] < opened


def test_bars_outside_the_session_and_unknown_symbols_are_dropped():
    rows = bars()
    early = rows.iloc[[0]].assign(time=pd.Timestamp("2024-06-03 12:00", tz="UTC"))
    other = rows.iloc[[0]].assign(symbol="ZZZ")
    pipes, plain = connect(bars=Table(pd.concat([rows, early, other]))), connect()
    pipes.load(NOW, NOW)
    plain.load(NOW, NOW)
    same(pipes.view(NOW), plain.view(NOW))


def test_half_days_and_daily_bars():
    recipe = RECIPE.replace('"5m"', '"1D"').replace("sessions = 2", "sessions = 1")
    model = strata.build(tomllib.loads(recipe), universe=SYMBOLS, through="2024-01-31")
    feeds = {k: Connection(Synthetic("1D")) for k in ("bars", "quotes")}
    pipes = Pipes(json.loads(model.describe()), {**feeds, "filings": Connection(filings())}, CAL)
    early = pd.Timestamp("2024-07-03 17:00", tz="UTC")  # closes at 13:00
    pipes.load(early - pd.Timedelta("1min"), early)
    rows = Synthetic("1D").fetch(["AAA"], early - pd.Timedelta("9D"), early)["close"].to_numpy()
    for now, last in ((early - pd.Timedelta("1min"), -2), (early, -1)):
        assert pipes.view(now)["bars"]["close"][-1, 0] == rows[last]


def test_fields_can_have_other_names_and_a_market_has_no_symbols(tmp_path):
    recipe = """
name = "m"
decide = "every 30m"
pipes.bars = { fields = ["close"], per = "symbol", every = "5m" }
pipes.index = { fields = ["level"], per = "market", every = "5m" }
layers.gap = { type = "ratio", of = ["bars.close", "index.level"] }
layers.book = { type = "long_short", of = "gap", fraction = 0.34 }
output.weights = "book"
"""
    model = strata.build(tomllib.loads(recipe), universe=SYMBOLS, through="2024-01-31")
    rows = bars()
    index = rows[rows["symbol"] == "AAA"].drop(columns="symbol")
    index.to_parquet(tmp_path / "index.parquet")
    feeds = {
        "bars": Connection(Synthetic("5m"), {"close": "open"}),
        "index": Connection(Parquet(tmp_path / "index.parquet", "5m"), {"level": "close"}),
    }
    pipes = Pipes(json.loads(model.describe()), feeds, CAL)
    pipes.load(NOW, NOW)
    view, last = pipes.view(NOW), rows[rows["time"] == NOW - pd.Timedelta("5min")]
    assert view["bars"]["close"][-1].tolist() == last["open"].tolist()
    assert view["index"]["level"].tolist() == [[last["close"].iloc[0]]]
    assert len(model.run(view)) == 3


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"quotes": None}, "pipe 'quotes' has no feed; it is needed by spread, two, all, book"),
        ({"extra": Synthetic("5m")}, r"\[feeds.extra\]: the model has no such pipe"),
        ({"bars": Synthetic("1m")}, "needs data every 5m, but its feed has 1m"),
        ({"filings": Table(bars(), "irregular")}, r"no \['book'\]"),
        ({"bars": Connection(Synthetic("5m"), {"shut": "close"})}, r"no fields \['shut'\]"),
        ({"bars": Table(bars(), per="market")}, "is per symbol, but its feed is per market"),
    ],
)
def test_a_feed_that_does_not_fit_is_refused(changes, message):
    with pytest.raises(FeedError, match=message):
        connect(**changes)


def test_every_misfit_is_reported_at_once():
    with pytest.raises(FeedError) as problem:
        connect(bars=Synthetic("1m"), quotes=None)
    assert len(str(problem.value).splitlines()) == 2


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"bars": Table(pd.concat([bars(), bars().iloc[[-2]]]))}, "two rows for the same bar"),
        (
            {"bars": Table(bars().assign(time=lambda r: r["time"] + pd.Timedelta("1min")))},
            "where no 5m bar",
        ),
        ({"bars": Table(bars()[lambda r: r["time"] > NOW.normalize()])}, "2 finished sessions"),
        ({"filings": filings(known_at=pd.Timestamp("2024-02-01"))}, "timezone"),
        ({"filings": filings(known_at=pd.NaT)}, "timezone"),
    ],
)
def test_rows_that_cannot_be_right_are_refused(changes, message):
    pipes = connect(**changes)
    with pytest.raises(FeedError, match=message):
        pipes.load(NOW, NOW)


def test_an_irregular_feed_has_to_say_when_values_became_known():
    feed = filings()
    feed.rows = feed.rows.drop(columns="known_at")
    with pytest.raises(FeedError, match="known_at"):
        connect(filings=feed).load(NOW, NOW)


def test_feeds_from_a_deployment(tmp_path):
    filings().rows.rename(columns={"book": "bvps"}).to_parquet(tmp_path / "filings.parquet")
    feeds = {
        "bars": {"use": "synthetic"},  # the bar length comes from the pipe
        "quotes": {"use": "synthetic"},
        "filings": {"use": "parquet", "path": "filings.parquet", "fields": {"book": "bvps"}},
    }
    deployment = Deployment("d", "x:Y", SYMBOLS, feeds=feeds, root=tmp_path)
    description = json.loads(MODEL.describe())
    pipes, plain = deployment.build_pipes(description), connect()
    pipes.load(NOW, NOW)
    plain.load(NOW, NOW)
    same(pipes.view(NOW), plain.view(NOW))
    for name, options, message in (
        ("bars", {"use": "synthetic", "freq": "1m"}, "every 5m"),
        ("bars", {"use": "synthetic", "speed": 1}, r"\[feeds.bars\]"),
        ("bars", {"use": "synthetic", "fields": ["close"]}, "pipe_field"),
        ("bars", {}, "module:Name"),
        ("wrong", {"use": "synthetic"}, "no such pipe"),
    ):
        broken = Deployment("d", "x:Y", SYMBOLS, feeds={**feeds, name: options}, root=tmp_path)
        with pytest.raises(ConfigError, match=message):
            broken.build_pipes(description)


def test_feeds_are_for_strata_models(tmp_path):
    path = tmp_path / "d.toml"
    path.write_text('model = "m:M"\nsymbols = ["A"]\n[feeds.bars]\nuse = "synthetic"\n')
    with pytest.raises(ConfigError, match="others use"):
        Deployment.read(path)


def changed(**attributes):
    feed = Synthetic("5m")
    vars(feed).update(attributes)
    return feed


@pytest.mark.parametrize(
    ("feed", "message"),
    [
        (object(), "its feed object has no freq, fields, fetch"),
        (changed(fields="close"), "not 'close'"),
        (changed(freq="often"), "its feed's freq is 'often'"),
    ],
)
def test_a_class_that_is_not_a_feed_is_refused(feed, message):
    with pytest.raises(FeedError, match=f"pipe 'bars': .*{message}"):
        connect(bars=feed)


def test_a_feed_has_to_return_a_table():
    with pytest.raises(FeedError, match="returned list, not a DataFrame"):
        connect(bars=changed(fetch=lambda *_: [])).load(NOW, NOW)


def test_the_guide_to_writing_a_feed_works(tmp_path, monkeypatch, capsys):
    guide = (Path(__file__).parents[2] / "docs" / "custom-feeds.md").read_text()
    code, trial = re.findall(r"```python\n(.*?)```", guide, re.S)
    settings = tomllib.loads(re.search(r"```toml\n(.*?)```", guide, re.S)[1])
    monkeypatch.setattr("sys.path", list(sys.path))
    monkeypatch.chdir(tmp_path)
    Path("my_feeds.py").write_text(code)
    filings().rows.rename(columns={"book": "bvps"}).to_csv("filings.csv", index=False)
    model = strata.build(
        tomllib.loads("""
name = "m"
decide = "daily at close+5m"
pipes.bars = { fields = ["close"], per = "symbol", every = "1D" }
pipes.fundamentals = { fields = ["book_value"], per = "symbol", every = "irregular" }
layers.value = { type = "ratio", of = ["fundamentals.book_value", "bars.close"] }
layers.book = { type = "long_short", of = "value", fraction = 0.34 }
output.weights = "book"
"""),
        universe=SYMBOLS,
        through="2024-01-31",
    )
    model.save("model.sco")

    feeds = {"bars": {"use": "synthetic"}, **settings["feeds"]}
    deployment = Deployment("d", "x:Y", SYMBOLS, feeds=feeds, root=tmp_path)
    pipes = deployment.build_pipes(json.loads(model.describe()))  # finds it in the workspace
    pipes.load(NOW, NOW)
    assert pipes.view(NOW)["fundamentals"]["book_value"].tolist() == [[10, 20, 30]]

    exec(trial, {})
    assert "[[11., 20., 30.]]" in capsys.readouterr().out
