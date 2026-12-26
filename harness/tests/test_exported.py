"""Exported models in a deployment: same books as the backtest, and nothing rash without data."""

import json
import pickle
import re
import shutil
import tomllib
from pathlib import Path

import pandas as pd
import pytest
import strata
from typer.testing import CliRunner

from strata_harness import Calendar, Costs, Synthetic, backtest, installed
from strata_harness.cli import app
from strata_harness.config import ConfigError, Deployment, Workspace
from strata_harness.exported import read_schedule
from strata_harness.installed import install
from strata_harness.replay import replay
from strata_harness.store import Store
from tests.test_engine import Clock

CAL = Calendar()
SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]
RECIPE = """
name = "m"
decide = "every 30m from open+30m"
flat_from = "close-30m"
[pipes.bars]
fields = ["close"]
per = "symbol"
every = "5m"
RULE
[layers]
r = { type = "return", of = "bars.close", bars = 3 }
book = { type = "long_short", of = "r", fraction = 0.25 }
[output]
weights = "book"
"""
FEEDS = f'[feeds.bars]\nuse = "{__name__}:Bars"\nfreq = "5m"'
START = "2024-06-03 13:00Z"  # before the open


class Bars(Synthetic):
    """Made-up bars, some of which never arrive."""

    fields = ("close",)
    lost = {}  # symbol: the first bar that is lost

    def fetch(self, symbols, start, end):
        rows = super().fetch(symbols, start, end)
        since = rows["symbol"].map(self.lost)
        since = pd.to_datetime(since, utc=True).fillna(pd.Timestamp("2100-01-01", tz="UTC"))
        return rows[rows["time"] < since]


@pytest.fixture(autouse=True)
def nothing_lost(monkeypatch):
    monkeypatch.setattr(Bars, "lost", {})


def publish(root, through="2024-05-31", rule="", universe=SYMBOLS, **changes):
    recipe = RECIPE.replace("RULE", rule and f'if_missing = "{rule}"')
    for old, new in changes.values():
        assert old in recipe
        recipe = recipe.replace(old, new)
    (root / "models" / "m").mkdir(parents=True, exist_ok=True)
    model = strata.build(tomllib.loads(recipe), universe=universe, through=through)
    model.save(root / "models" / "m" / f"{through}.sco")


def deployment(root, text="", feeds=FEEDS):
    path = root / "deployments" / "m.toml"
    path.parent.mkdir(exist_ok=True)
    data = '[data]\nuse = "synthetic"\nfreq = "5m"\n'
    path.write_text(f'model = "models/m"\n{text}\n{data}{feeds}\n')
    return Deployment.read(path)


def start(d, store=None, at=START):
    return d.build_engine(store or Store(), pd.Timestamp(at))


def last(engine, kind="decide"):
    found = [r for r in engine.store.rows("events", engine.key) if r["kind"] == kind]
    return (found[0]["at"][11:16], found[0]["status"], found[0]["detail"]) if found else None


def untouched(engine, before, orders):
    """No new orders. Shares may move in the last digit when a fetch rounds prices differently."""
    same = engine.broker.account().positions == pytest.approx(before, rel=1e-9)
    return same and len(engine.store.rows("orders", engine.key)) == orders


def held(engine):
    return {s for s, q in engine.broker.account().positions.items() if q}


def test_paper_trading_equals_the_backtest_across_restarts(tmp_path):
    publish(tmp_path)
    d = deployment(tmp_path)
    model = d.build_model()
    r = backtest(model, d.build_market(model.window), "2024-06-03", "2024-06-04", stress=(2.0,))
    assert r.fills > 40
    clock = Clock("2024-06-03 04:00Z")
    while clock.time < r.equity.index[-1] + pd.Timedelta("5min"):
        engine = start(d, Store(tmp_path / "h.db"), clock.time)
        engine.run_due(clock)
        clock.time += pd.Timedelta("5min")
    actual = engine.store.equity("m@paper")
    actual = actual[actual.index <= r.equity.index[-1]]
    pd.testing.assert_series_equal(actual, r.equity, check_names=False)
    assert r.stressed[2.0].sum() < r.returns.sum()


def test_it_holds_nothing_from_the_moment_the_recipe_names(tmp_path):
    publish(tmp_path)
    engine = start(deployment(tmp_path))
    engine.run_due(Clock("2024-06-03 19:01Z"))
    engine.run_due(Clock("2024-06-03 19:06Z"))
    assert len(held(engine)) == 2
    engine.run_due(Clock("2024-06-03 19:31Z"))
    engine.run_due(Clock("2024-06-03 19:36Z"))
    assert held(engine) == set() and "flat from close-30m" in last(engine)[2]


def test_a_decision_waits_for_data_and_then_leaves_the_portfolio_alone(tmp_path):
    publish(tmp_path)
    engine = start(deployment(tmp_path))
    engine.run_due(Clock("2024-06-03 14:01Z"))
    engine.run_due(Clock("2024-06-03 14:06Z"))
    before = held(engine)
    assert len(before) == 2

    Bars.lost = dict.fromkeys(SYMBOLS, "2024-06-03 14:25Z")
    assert engine.run_due(Clock("2024-06-03 14:30:10Z")) is False
    assert last(engine)[0] == "14:00"
    Bars.lost = {}
    assert engine.run_due(Clock("2024-06-03 14:31Z")) and last(engine)[:2] == ("14:30", "done")

    engine.run_due(Clock("2024-06-03 14:36Z"))
    before = engine.broker.account().positions
    orders = len(engine.store.rows("orders", engine.key))
    Bars.lost = dict.fromkeys(SYMBOLS, "2024-06-03 14:55Z")
    assert engine.run_due(Clock("2024-06-03 15:01Z")) is False
    engine.run_due(Clock("2024-06-03 15:12Z"))
    assert last(engine)[:2] == ("15:00", "missed") and untouched(engine, before, orders)


@pytest.mark.parametrize("rule", ["skip_symbol", "skip_decision"])
def test_without_any_data_the_portfolio_is_left_alone(tmp_path, rule):
    publish(tmp_path, rule=rule)
    engine = start(deployment(tmp_path))
    engine.run_due(Clock("2024-06-03 14:01Z"))
    engine.run_due(Clock("2024-06-03 14:06Z"))
    before = engine.broker.account().positions
    Bars.lost = dict.fromkeys(SYMBOLS, "2024-06-03 14:25Z")
    assert engine.run_due(Clock("2024-06-03 14:31Z"))
    engine.run_due(Clock("2024-06-03 14:36Z"))
    assert last(engine) == ("14:30", "held", "bars: no data for every symbol")
    assert len(before) == 2 and untouched(engine, before, orders=2)


@pytest.mark.parametrize("rule", ["", "skip_symbol", "skip_decision"])
def test_one_symbol_without_data(tmp_path, rule):
    publish(tmp_path, rule=rule)
    engine = start(deployment(tmp_path))
    engine.run_due(Clock("2024-06-03 14:01Z"))
    engine.run_due(Clock("2024-06-03 14:06Z"))
    gone = sorted(held(engine))[0]
    Bars.lost = {gone: "2024-06-03 14:25Z"}
    engine.run_due(Clock("2024-06-03 14:31Z"))
    engine.run_due(Clock("2024-06-03 14:36Z"))
    if rule == "skip_decision":
        assert last(engine) == ("14:30", "held", "bars: no data for some symbols")
        assert gone in held(engine)
    else:
        assert last(engine)[1] == "done" and "1 symbols skipped" in last(engine)[2]
        assert gone not in held(engine)


def test_a_new_version_takes_over_with_its_own_schedule_and_can_be_rolled_back(tmp_path):
    publish(tmp_path)
    engine = start(deployment(tmp_path))
    engine.run_due(Clock("2024-06-03 20:01Z"))
    assert engine.fitted.model.through == "2024-05-31"
    publish(tmp_path, "2024-06-03", when=("every 30m from open+30m", "every 1h from open+1h"))
    engine.run_due(Clock("2024-06-04 12:46Z"))
    engine.run_due(Clock("2024-06-04 15:01Z"))
    assert engine.fitted.model.through == "2024-06-03" and last(engine)[0] == "14:30"
    old = engine.store.fits(engine.key)[1][0]
    engine.store.set(engine.key, "active", old)
    engine.run_due(Clock("2024-06-04 15:31Z"))
    engine.run_due(Clock("2024-06-04 16:01Z"))
    assert engine.fitted.model.through == "2024-05-31" and last(engine)[0] == "16:00"
    engine.run_due(Clock("2024-06-05 12:46Z"))  # finds nothing new, so the rollback stands
    assert last(engine, "fit")[1:] == ("done", "no new model")
    assert engine.fitted.model.through == "2024-05-31"


def test_a_version_that_cannot_be_used_leaves_the_current_one_in_charge(tmp_path):
    publish(tmp_path)
    engine = start(deployment(tmp_path))
    engine.run_due(Clock("2024-06-03 14:01Z"))
    path = tmp_path / "models" / "m" / "2024-06-03.sco"
    good = (path.parent / "2024-05-31.sco").read_bytes()
    path.write_bytes(good[:-5])
    engine.run_due(Clock("2024-06-04 12:46Z"))
    assert last(engine, "fit")[1] == "failed" and "damaged" in last(engine, "fit")[2]
    publish(tmp_path, "2024-06-04", universe=[*SYMBOLS, "EEE"])
    engine.run_due(Clock("2024-06-05 12:46Z"))
    assert last(engine, "fit")[1] == "failed" and "restart" in last(engine, "fit")[2]
    engine.run_due(Clock("2024-06-05 14:01Z"))
    assert last(engine)[1] == "done" and engine.fitted.model.through == "2024-05-31"


def test_a_kept_version_that_no_longer_loads_is_replaced_at_the_start(tmp_path):
    publish(tmp_path)
    d, store = deployment(tmp_path), Store()
    start(d, store).run_due(Clock("2024-06-03 14:01Z"))
    store.db.execute("UPDATE fits SET fitted = ?", (pickle.dumps(b"old format"),))
    engine = start(d, store, "2024-06-03 14:10Z")
    assert engine.fitted is None and last(engine, "load")[1] == "failed"
    engine.run_due(Clock("2024-06-03 14:31Z"))
    assert engine.fitted.model.through == "2024-05-31" and last(engine)[1] == "done"


def test_a_backtest_never_uses_a_version_from_its_future(tmp_path):
    publish(tmp_path, "2024-05-31")
    publish(tmp_path, "2024-06-04", when=("every 30m from open+30m", "every 1h from open+1h"))
    model = deployment(tmp_path).build_model()
    used, decide = {}, model.decide

    def spy(ctx):
        used.setdefault(str(ctx.now.date()), []).append(ctx.fitted.model.through)
        return decide(ctx)

    model.decide = spy
    market = deployment(tmp_path).build_market(model.window)
    backtest(model, market, "2024-06-04", "2024-06-05", stress=(), costs=Costs())
    assert used == {"2024-06-04": ["2024-05-31"] * 13, "2024-06-05": ["2024-06-04"] * 6}
    with pytest.raises(FileNotFoundError, match="ready by now"):
        backtest(model, market, "2024-05-30", "2024-05-31", stress=())


def test_settings(tmp_path):
    with pytest.raises(ConfigError, match="no .sco model"):
        start(deployment(tmp_path))
    publish(tmp_path)
    d = deployment(tmp_path, feeds='[refit]\nat = "open-1h"\nkeep = 2')
    engine = start(d)  # without a feed, the pipe reads from [data]
    assert d.symbols == SYMBOLS and engine.keep == 2
    assert engine.model.refit.label == "daily at open-1h"
    assert engine.when.label == "every 30m from open+30m to close"
    for feeds, message in (
        ('[refit]\nuse = "x:Y"', "give a command"),
        ("[params]\nn = 1", "Python models"),
        ('[feeds.bars]\nuse = "synthetic"\nfreq = "1m"', "it is needed by r, book"),
        ('[feeds.quotes]\nuse = "synthetic"', "no such pipe"),
    ):
        with pytest.raises(ConfigError, match=message):
            start(deployment(tmp_path, feeds=feeds))
    publish(tmp_path, "2024-06-01", field=('["close"]', '["vwap"]'), of=("bars.close", "bars.vwap"))
    with pytest.raises(ConfigError, match="'bars' has no feed"):
        start(deployment(tmp_path, feeds=""))


def test_one_file_can_be_deployed_too(tmp_path):
    publish(tmp_path)
    path = tmp_path / "m.toml"
    path.write_text('model = "models/m/2024-05-31.sco"\n[data]\nuse = "synthetic"\nfreq = "5m"\n')
    engine = start(Deployment.read(path))
    engine.run_due(Clock("2024-06-03 14:01Z"))
    assert last(engine)[1] == "done"
    market = Deployment.read(path).build_market("10D")
    with pytest.raises(FileNotFoundError, match="trained on data up to"):
        backtest(engine.model, market, "2024-05-30", "2024-05-31", stress=())


def test_a_wrongly_named_file_is_refused(tmp_path):
    publish(tmp_path)
    folder = tmp_path / "models" / "m"
    (folder / "2024-05-31.sco").rename(folder / "2024-06-07.sco")
    with pytest.raises(ConfigError, match="call it 2024-05-31.sco"):
        start(deployment(tmp_path))


def test_a_file_from_before_the_new_ending_or_a_script_is_explained(tmp_path):
    publish(tmp_path)
    folder = tmp_path / "models" / "m"
    old = (folder / "2024-05-31.sco").rename(folder / "2024-05-31.strata")
    path = tmp_path / "m.toml"
    path.write_text(
        'model = "models/m/2024-05-31.strata"\n[data]\nuse = "synthetic"\nfreq = "5m"\n'
    )
    shutil.copy(old, tmp_path / "models" / "day.strata")
    for attempt, name in (
        (lambda: start(deployment(tmp_path)), "2024-05-31"),
        (lambda: start(Deployment.read(path)), "2024-05-31"),
        (lambda: installed.find("day", tmp_path), "day"),
    ):
        with pytest.raises(ConfigError, match=f"rename it to {name}.sco"):
            attempt()
    old.write_text('model(name="m")')
    with pytest.raises(ConfigError, match="run `strata compile` on it"):
        start(deployment(tmp_path))
    with pytest.raises(ConfigError, match="this is text"):
        install(old, tmp_path)


def damaged(root):
    (root / "models" / "m" / "2024-06-07.sco").write_bytes(b"not a model")


def test_a_restart_goes_on_with_the_current_model_when_the_newest_is_unusable(tmp_path):
    publish(tmp_path)
    store = Store()
    start(deployment(tmp_path), store).run_due(Clock("2024-06-03 14:01Z"))
    field = {"field": ('["close"]', '["vwap"]'), "of": ("bars.close", "bars.vwap")}
    for spoil in (damaged, lambda root: publish(root, "2024-06-08", **field)):
        spoil(tmp_path)
        engine = start(deployment(tmp_path), store, "2024-06-03 14:10Z")
        assert engine.fitted.model.through == "2024-05-31"
        with pytest.raises(ConfigError):  # nothing is in charge yet, so say so at once
            start(deployment(tmp_path))
    engine.run_due(Clock("2024-06-03 14:31Z"))
    assert last(engine)[:2] == ("14:30", "done")


@pytest.mark.parametrize("others", [True, False])
def test_every_deployment_can_be_seen_and_halted_whatever_is_broken(tmp_path, others):
    if others:
        publish(tmp_path)
    (tmp_path / "models" / "m").mkdir(parents=True, exist_ok=True)
    damaged(tmp_path)
    deployment(tmp_path)
    place, run = ["-w", str(tmp_path)], CliRunner().invoke
    for command in ("log", "versions", "halt", "resume"):
        assert run(app, [command, "m", *place]).exit_code == 0
    shown = run(app, ["status", *place])
    assert shown.exit_code == 0 and ("ConfigError" in shown.output) != others
    (tmp_path / "deployments" / "z.toml").write_text("not a deployment")
    assert run(app, ["halt", "m", *place]).exit_code == 0
    assert Workspace(tmp_path).store().get("m@paper", "halted")


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("daily at close+5m", "daily at close+5m"),
        ("every 30m", "every 30m from open to close"),
        ("every 5m to close-10m", "every 5m from open to close-10m"),
        ("every 1h from open+6m to close-10m", "every 1h from open+6m to close-10m"),
    ],
)
def test_schedules_are_read_as_written(text, label):
    schedule = read_schedule(text)
    assert schedule.label == label and schedule.next(CAL, pd.Timestamp(START)) is not None


def test_a_model_compiled_as_in_the_guide_trades(tmp_path, monkeypatch):
    guide = (Path(__file__).parents[2] / "docs" / "compiling-models.md").read_text()
    monkeypatch.chdir(tmp_path)
    for text in re.findall(r"```python\n(.*?)```", guide, re.S)[:2]:
        Path(text.split()[1]).write_text(text)
    strata.build(Path("day-1.strata")).save("day-1.sco")
    install(Path("day-1.sco"), tmp_path)
    Path("m.toml").write_text('model = "day-1"\n[data]\nuse = "synthetic"\nfreq = "5m"\n')
    engine = start(Deployment.read(tmp_path / "m.toml"))
    engine.run_due(Clock("2024-06-03 14:01Z"))
    assert last(engine)[:2] == ("14:00", "done") and len(held(engine)) == 0
    engine.run_due(Clock("2024-06-03 14:31Z"))
    assert len(held(engine)) == 2


DAILY = """
name = "m"
decide = "every 2 sessions at close+5m"
[pipes.bars]
fields = ["close"]
per = "symbol"
every = "1D"
gaps = "keep"
[pipes.held]
fields = ["weight"]
per = "symbol"
every = "irregular"
from = "portfolio"
[layers]
r = { type = "return", of = "bars.close", bars = 3 }
enter = { type = "formula", of = "count", value = "1 / count" }
stay = { type = "formula", of = "count", value = "2 / count" }
count = { type = "market_sum", of = "one" }
one = { type = "formula", of = "r", value = "if(missing(r), 0, 1)" }
top = { type = "keep_top", of = ["r", "held.weight", "enter", "stay"] }
raw = { type = "formula", of = "top", value = "if(top > 0, 1, nan)" }
new = { type = "capped", of = "raw", cap = 0.5 }
book = { type = "rebalance", of = ["new", "held.weight"], least = 0.02 }
[output]
weights = "book"
"""


def test_a_daily_model_knows_what_it_holds(tmp_path):
    folder = tmp_path / "models" / "m"
    folder.mkdir(parents=True)
    model = strata.build(tomllib.loads(DAILY), universe=SYMBOLS, through="2024-05-31")
    model.save(folder / "2024-05-31.sco")
    path = tmp_path / "m.toml"
    path.write_text('model = "models/m"\n[data]\nuse = "synthetic"\nfreq = "1D"\n')
    d = Deployment.read(path)
    d.check_feeds(d.build_model())

    # By hand: hold the best one, and one held already while it is among the best two.
    whole = d.build_engine(Store(), pd.Timestamp("2024-06-03 13:00Z"))
    end = pd.Timestamp("2024-07-12 21:00Z")
    moments = read_schedule(model.decide).between(CAL, pd.Timestamp("2024-06-03 13:00Z"), end)
    prices = Synthetic("1D").fetch(SYMBOLS, pd.Timestamp("2024-05-01", tz="UTC"), end)
    close = prices.pivot(index="time", columns="symbol", values="close")
    wanted, holding = [], set()
    for at in moments:
        known = close[close.index < at.tz_localize(None)]
        best = (known.iloc[-1] / known.iloc[-4] - 1).sort_values(ascending=False).index
        holding = {best[0]} | (holding & set(best[:2]))
        wanted.append(holding)
    assert any(len(names) == 2 for names in wanted)  # or this would show nothing

    # The same with a restart after every step: nothing is remembered but the portfolio.
    parts, store = [], Store()
    for at in moments:
        clock = Clock(at + pd.Timedelta("1m"))
        whole.run_due(clock)
        start(d, store, at - pd.Timedelta("1m")).run_due(clock)
        latest = store.recordings(d.key)[0]
        weights = [json.loads(s.recording(d.key, latest)[1]) for s in (store, whole.store)]
        assert weights[0] == pytest.approx(weights[1])
        parts.append({s for s, w in weights[0].items() if w})
    assert parts == wanted
    again = replay(store, d.key, store.recordings(d.key)[0])
    assert again.same and again.recorded


REMEMBERS = """
name = "m"
decide = "daily at close+5m"
[pipes.bars]
fields = ["close"]
per = "symbol"
every = "1D"
[pipes.now]
fields = ["sessions", "minutes", "weekday", "day", "month", "year"]
per = "market"
every = "irregular"
from = "clock"
[pipes.account]
fields = ["equity", "cash"]
per = "market"
every = "irregular"
from = "portfolio"
[memory]
count = { layer = "count", per = "market", start = 0 }
peak = { layer = "peak", per = "market" }
last = { layer = "last", per = "symbol" }
[layers]
count = { type = "formula", of = "memory.count", value = "memory.count + 1" }
r = { type = "return", of = "bars.close", bars = 3 }
new = { type = "long_short", of = "r", fraction = 0.25 }
last = { type = "formula", of = ["due", "new", "memory.last"], value = "if(due, new, memory.last)" }
sized = { type = "formula", of = ["last", "seen"], value = "last + seen" }
book = { type = "weights", of = "sized" }
[layers.peak]
type = "formula"
of = ["account.equity", "memory.peak"]
value = "max(account.equity, first(memory.peak, 0))"
[layers.date]
type = "formula"
of = ["now.year", "now.month", "now.day"]
value = "now.year * 10000 + now.month * 100 + now.day"
[layers.due]
type = "formula"
of = ["now.sessions", "count"]
value = "count == 1 or now.sessions % 3 == 0"
[layers.seen]
type = "formula"
of = ["date", "now.minutes", "now.weekday", "account.cash", "peak"]
value = "0 * (date + now.minutes + now.weekday + account.cash + peak)"
[output]
weights = "book"
"""


def test_a_model_remembers_across_restarts_and_new_versions(tmp_path):
    folder = tmp_path / "models" / "m"
    folder.mkdir(parents=True)

    def save(through):
        strata.build(tomllib.loads(REMEMBERS), universe=SYMBOLS, through=through).save(
            folder / f"{through}.sco"
        )

    save("2024-05-31")
    path = tmp_path / "m.toml"
    path.write_text('model = "models/m"\n[data]\nuse = "synthetic"\nfreq = "1D"\n')
    d, whole, store = Deployment.read(path), Store(), Store()
    straight = d.build_engine(whole, pd.Timestamp("2024-06-03 13:00Z"))
    days = CAL.between(pd.Timestamp("2024-06-03 13:00Z"), pd.Timestamp("2024-06-20 21:00Z"))
    books, seen = [], []
    for i, closed in enumerate(days["close"], 1):
        if i == 6:
            save("2024-06-07")  # it takes over the memory
        clock = Clock(closed + pd.Timedelta("6min"))
        straight.run_due(clock)
        start(d, store, closed).run_due(clock)  # as if the computer had restarted
        engine = start(d, store, closed)
        assert last(engine)[1] == "done", last(engine)
        now = replay(store, d.key, store.recordings(d.key)[0])
        assert now.same and now.recorded
        values = now.layers.iloc[0]
        local = closed.tz_convert(CAL.tz)
        assert values["count"] == i
        assert values["date"] == int(f"{local:%Y%m%d}")
        books.append(tuple(now.layers["last"]))
        seen.append(values["due"])
        other = replay(whole, d.key, whole.recordings(d.key)[0])
        pd.testing.assert_frame_equal(now.layers, other.layers)
    assert now.through == "2024-06-07"
    changed = [a != b for a, b in zip(books, books[1:], strict=False)]
    numbers = [CAL.number(s) for s in days.index]
    assert seen == [i == 0 or n % 3 == 0 for i, n in enumerate(numbers)]
    assert any(changed) and all(due for due, new in zip(seen[1:], changed, strict=True) if new)


def test_a_decision_that_is_not_carried_out_is_not_remembered(tmp_path):
    folder = tmp_path / "models" / "m"
    folder.mkdir(parents=True)
    model = strata.build(tomllib.loads(REMEMBERS), universe=SYMBOLS, through="2024-05-31")
    model.save(folder / "2024-05-31.sco")
    path = tmp_path / "m.toml"
    limits = "[limits]\nmax_gross = 0.5\n"
    path.write_text(f'model = "models/m"\n{limits}[data]\nuse = "synthetic"\nfreq = "1D"\n')
    engine = start(Deployment.read(path))
    engine.run_due(Clock("2024-06-03 20:06Z"))
    assert last(engine)[1] == "rejected"
    assert engine.store.get(engine.key, "model") is None
