"""How orders are placed: at the planned times, never twice, and the same in a backtest."""

import sqlite3
from time import sleep as real_sleep
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from strata_harness import (
    Calendar,
    Costs,
    Engine,
    Limits,
    Market,
    Model,
    SimBroker,
    Synthetic,
    backtest,
    daily,
)
from strata_harness.broker import Account, Activity, Order, OrderRejected, OrderState
from strata_harness.cli import app
from strata_harness.config import Workspace
from strata_harness.errors import ConfigError
from strata_harness.execution import Execution
from strata_harness.report import shortfall
from strata_harness.store import Store
from tests.test_places import run, write

CAL = Calendar()
FREE = Costs(bps=0, borrow=0)
DAY = pd.Timestamp("2024-06-03 13:30", tz="UTC")  # a Monday's open in New York


def at(clock, day="2024-06-03"):
    return pd.Timestamp(f"{day} {clock}", tz="America/New_York").tz_convert("UTC")


class Wants(Model):
    """Targets by time of day."""

    window = "5D"

    def __init__(self, targets, when="10:00"):
        self.targets, self.when = targets, daily(at=when)

    def decide(self, ctx):
        found = self.targets
        return found(ctx) if callable(found) else found


class Tape:
    """5-minute bars at 100, unless said otherwise by (symbol, New York time)."""

    freq = "5m"

    def __init__(self, bars=None, volume=1000.0, freq="5m"):
        self.bars, self.volume, self.freq = bars or {}, volume, freq

    def fetch(self, symbols, start, end):
        rows = []
        for session, (opened, closed) in CAL.between(start, end).iterrows():
            starts = [session] if self.freq == "1D" else pd.date_range(
                opened, closed, freq=pd.Timedelta(self.freq), inclusive="left"
            )  # fmt: skip
            for t in starts:
                clock = "day" if self.freq == "1D" else f"{t.tz_convert(CAL.tz):%d %H:%M}"
                for s in symbols:
                    bar = self.bars.get((s, clock), (100.0, 100.0, 100.0, 100.0))
                    if bar:
                        rows.append((t, s, *bar, self.volume))
        columns = ["time", "symbol", "open", "high", "low", "close", "volume"]
        return pd.DataFrame(rows, columns=columns)


def trial(options, tape=None, targets=None, days=("2024-06-03", "2024-06-03"), when="10:00"):
    model = Wants(targets or {"AAA": 1.0}, when)
    market = Market(tape or Tape(), ["AAA", "BBB"], CAL, model.window)
    found = backtest(
        model, market, *days, 100_000, FREE, stress=(), execution=Execution.read(options)
    )
    clock = found.trades["time"].dt.tz_convert(CAL.tz).dt.strftime("%d %H:%M")
    return list(zip(clock, found.trades["symbol"], found.trades["qty"], found.trades["price"],
                    strict=True)), found.events["detail"].tolist()  # fmt: skip


# in a simulation --------------------------------------------------------------------------
def test_market_orders_fill_at_the_next_open():
    assert trial({}) == ([("03 10:00", "AAA", 1000.0, 100.0)], ["1 orders"])


def test_a_limit_order_fills_at_its_price_or_better():
    options = {"use": "limit", "offset": -50, "wait": "15m"}  # half a percent below
    tape = Tape(
        {("AAA", "03 10:05"): (100, 100, 99.5, 100), ("AAA", "03 10:10"): (100, 100, 99, 99)}
    )
    # At 10:05 the price only touched the limit.
    assert trial(options, tape)[0] == [("03 10:10", "AAA", 1000.0, 99.5)]
    gap = Tape({("AAA", "03 10:05"): (98, 100, 98, 100)})
    assert trial(options, gap)[0] == [("03 10:05", "AAA", 1000.0, 98.0)]


def test_a_limit_order_gives_up_or_ends_at_market():
    late = Tape({("AAA", "03 10:15"): (90, 90, 90, 90)})
    options = {"use": "limit", "offset": -50, "wait": "15m"}
    assert trial(options, late) == ([], ["1 orders; 1 not completely filled: AAA"])
    market = trial(options | {"then": "market"}, late)
    assert market == ([("03 10:15", "AAA", 1000.0, 90.0)], ["1 orders"])


def test_the_wait_of_a_limit_order_starts_with_the_session():
    options = {"use": "limit", "offset": -50, "wait": "10m"}
    low = (100, 100, 99, 100)
    for clock, count in (("04 09:35", 1), ("04 09:40", 0)):
        days = ("2024-06-03", "2024-06-04")
        found, _ = trial(options, Tape({("AAA", clock): low}), days=days, when="close+5m")
        assert len(found) == count


def test_auctions():
    days = ("2024-06-03", "2024-06-04")
    tape = Tape({("AAA", "03 15:55"): (100, 100, 100, 101), ("AAA", "04 09:30"): (102,) * 4})
    assert trial({"use": "close"}, tape)[0] == [("03 16:00", "AAA", 1000.0, 101.0)]
    targets = lambda ctx: {"AAA": 1.0} if ctx.now.day == 3 else None  # noqa: E731
    assert trial({"use": "open"}, tape, targets, days)[0] == [("04 09:30", "AAA", 1000.0, 102.0)]
    # A symbol without a trade at the open has no auction.
    said = trial({"use": "open"}, Tape({("AAA", "04 09:30"): None}), targets, days)
    assert said[0] == [] and said[1][0] == "1 orders; 1 not completely filled: AAA"
    # Daily bars have both prices.
    day = Tape({("AAA", "day"): (100, 105, 95, 101)}, freq="1D")
    for use, price in (("open", 100.0), ("close", 101.0)):
        found, _ = trial({"use": use}, day, targets, days, when="close+5m")
        assert [t[1:] for t in found] == [("AAA", pytest.approx(100_000 / 101), price)]


def test_slices():
    options = {"use": "slices", "over": "20m", "every": "5m"}
    found, _ = trial(options, targets={"AAA": 0.4, "BBB": -0.4})
    assert [t[0] for t in found[::2]] == ["03 10:00", "03 10:05", "03 10:10", "03 10:15"]
    assert {t[1:3] for t in found} == {("AAA", 100.0), ("BBB", -100.0)}
    # A bar without a trade delays its slice, and the next one makes up for it.
    gap, _ = trial(options, Tape({("AAA", "03 10:05"): None}), {"AAA": 0.4})
    assert [(t[0], t[2]) for t in gap] == [("03 10:00", 100), ("03 10:10", 100), ("03 10:15", 200)]
    # They end with the session.
    late, _ = trial(options, targets={"AAA": 0.4}, when="15:50")
    assert [(t[0], t[2]) for t in late] == [("03 15:50", 200), ("03 15:55", 200)]


def test_slices_can_be_kept_small_next_to_the_volume():
    options = {"use": "slices", "over": "20m", "every": "10m", "max_share": 0.1}
    found, said = trial(options, targets={"AAA": 1.0})
    assert [t[2] for t in found] == [200.0, 200.0]  # a tenth of 2,000 shares in ten minutes
    assert said == ["1 orders; 1 not completely filled: AAA"]


@pytest.mark.parametrize(
    "options",
    [
        {"use": "limit", "offset": -5, "wait": "30m", "then": "market"},
        {"use": "limit", "offset": -5, "wait": "session"},
        {"use": "open"},
        {"use": "close"},
        {"use": "slices", "over": "30m", "every": "10m", "max_share": 0.001},
    ],
    ids=lambda o: f"{o['use']}-{o.get('wait', '')}",
)
def test_paper_trading_equals_the_backtest_across_restarts(options, tmp_path):
    def wish(ctx):
        n = CAL.index_of(ctx.now)
        return {"AAA": 0.5 if n % 2 else -0.3, "BBB": 0.2 * (n % 3)}

    model, days = Wants(wish, "11:00"), ("2024-06-03", "2024-06-07")

    def market():
        return Market(Synthetic("5m"), ["AAA", "BBB"], CAL, model.window)

    style = Execution.read(options)
    want = backtest(model, market(), *days, 100_000, stress=(), execution=style)
    assert len(want.trades) >= 4
    store, now = Store(tmp_path / "s.db"), at("00:00")
    clock = lambda: now  # noqa: E731
    while now < at("20:00", "2024-06-07"):
        broker = SimBroker(["AAA", "BBB"], 100_000, at("00:00"), cal=CAL)
        e = Engine("t@paper", model, market(), broker, store, execution=style)
        e.resume(at("00:00"))
        for _ in range(7):
            e.run_due(clock)
            now += pd.Timedelta("7min")
    got = store.equity("t@paper")
    pd.testing.assert_series_equal(got, want.equity.iloc[1:], check_names=False, check_freq=False)
    orders = store.rows("orders", "t@paper")
    waiting = {o["at"][:10] for o in orders if o["status"] == "submitted"}
    assert waiting <= ({"2024-06-07"} if options["use"] == "open" else set())  # for Monday
    assert any(o["status"] == "filled" for o in orders)


# at a broker ------------------------------------------------------------------------------
class Street:
    """A broker that fills only when told to, and does not turn a position around in one order."""

    id, live, can_flip, fractional = None, False, False, True
    fractional_shorts = False
    kinds = ("market", "limit", "open", "close")

    def __init__(self, positions=None):
        self.positions, self.sent, self.states = positions or {}, {}, {}
        self.down = self.stuck = False
        self.crash = None

    def account(self):
        return Account(0.0, 100_000.0, {s: q for s, q in self.positions.items() if q})

    def sync(self, bars, now):
        return Activity([], [], self.account().positions)

    def submit(self, order):
        if self.down:
            raise ConnectionError("no route")
        if order.symbol == "POOR":
            raise OrderRejected("too poor")
        if order.id in self.sent:
            return
        self.sent[order.id] = order
        self.states[order.id] = OrderState(True, 0.0)
        if self.crash == len(self.sent):
            raise KeyboardInterrupt

    def fill(self, id, share=1.0, price=100.0, open=False):
        order = self.sent[id]
        qty = order.qty * share
        self.positions[order.symbol] = self.positions.get(order.symbol, 0) + qty
        self.states[id] = OrderState(open, qty, price)

    def orders(self, ids, since):
        return {id: self.states[id] for id in ids if id in self.states}

    def cancel(self):
        if not self.stuck:
            self.states = {
                id: OrderState(False, s.filled, s.price, "canceled" if s.open else s.detail)
                for id, s in self.states.items()
            }

    def save(self):
        return {}

    def restore(self, state):
        pass


class Desk:
    """An engine at a Street, with a clock to turn."""

    def __init__(self, targets, options=None, positions=None, limits=None, when="10:00"):
        self.broker, self.store = Street(positions), Store()
        self.make = lambda: Engine(
            "t@paper", Wants(targets, when), Market(Tape(), ["AAA", "BBB", "POOR"], CAL, "5D"),
            self.broker, self.store, limits, execution=Execution.read(options or {}),
        )  # fmt: skip
        self.restart(at("09:00"))

    def restart(self, now):
        self.engine = self.make()
        self.engine.resume(now)

    def go(self, clock, day="2024-06-03"):
        self.engine.run_due(lambda: at(clock, day))
        return {i.removeprefix("t-paper-2024060"): (o.kind, o.qty)
                for i, o in self.broker.sent.items()}  # fmt: skip

    def detail(self, kind="decide"):
        events = self.store.rows("events", "t@paper")
        return next(e["detail"] for e in events if e["kind"] == kind)


FIRST = "t-paper-20240603T140000-AAA"


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    clock = iter(range(0, 10**9, 5))
    fake = SimpleNamespace(sleep=lambda s: None, monotonic=lambda: next(clock))
    monkeypatch.setattr("strata_harness.execution.time", fake)


def test_the_other_side_opens_once_the_first_is_closed():
    desk = Desk({"AAA": -0.105}, positions={"AAA": 50.5})
    assert desk.go("10:00") == {"3T140000-AAA": ("market", -50.5)}
    desk.broker.fill(FIRST, 0.5, open=True)
    assert len(desk.go("10:01")) == 1  # not before all of it is
    desk.broker.fill(FIRST, 0.5)
    desk.broker.states[FIRST] = OrderState(False, -50.5, 99.0)
    sent = desk.go("10:02")
    assert sent["3T140000-AAA.2"] == ("market", -105.0)  # shorts are whole shares
    desk.broker.fill(FIRST + ".2")
    desk.go("10:03")
    assert desk.broker.positions["AAA"] == -105 and desk.engine.executor.work is None
    assert desk.detail() == "1 orders"
    rows = desk.store.rows("orders", "t@paper")
    assert [(o["status"], o["filled"]) for o in rows] == [("filled", -105.0), ("filled", -50.5)]
    assert shortfall(rows[1:]) == pytest.approx(100)  # sold 1% below the price at the decision


def test_a_close_that_does_not_fill_opens_nothing():
    desk = Desk({"AAA": -0.1}, positions={"AAA": 50})
    desk.go("10:00")
    desk.broker.states[FIRST] = OrderState(False, -20.0, 100.0, "expired")
    assert len(desk.go("10:01")) == 1
    assert desk.detail() == "1 orders; 1 not completely filled: AAA"
    assert desk.store.rows("orders", "t@paper")[0]["status"] == "partly filled"


def test_a_limit_order_ends_at_market_only_when_its_cancel_is_confirmed():
    options = {"use": "limit", "wait": "5m", "then": "market", "offset": 10}
    desk = Desk({"AAA": 0.1}, options)
    desk.go("10:00")
    assert desk.broker.sent[FIRST].limit == pytest.approx(100.1)
    desk.broker.fill(FIRST, 0.3, open=True)
    desk.broker.stuck = True
    assert len(desk.go("10:05")) == 1
    assert len(desk.go("10:06")) == 1
    desk.broker.fill(FIRST, 0.4)  # some more filled while it was being cancelled
    desk.broker.states[FIRST] = OrderState(False, 70.0, 100.0, "canceled")
    assert desk.go("10:07")["3T140000-AAA.2"] == ("market", pytest.approx(30))
    assert desk.engine.executor.watching(at("10:07"))


def test_new_targets_leave_out_what_may_still_fill():
    desk = Desk({"AAA": 0.1, "BBB": 0.1})
    desk.go("10:00")
    desk.broker.stuck = True
    desk.broker.fill("t-paper-20240603T140000-BBB")
    sent = desk.go("10:00", "2024-06-04")
    assert len(sent) == 2 and "still being cancelled: AAA" in desk.detail()
    desk.broker.stuck = False
    assert "5T140000-AAA" in desk.go("10:00", "2024-06-05")


def test_a_crash_while_sending_loses_and_doubles_nothing():
    desk = Desk({"AAA": 0.1, "BBB": 0.1})
    desk.broker.crash = 1  # the first order has just arrived
    with pytest.raises(KeyboardInterrupt):
        desk.go("10:00")
    assert len(desk.broker.sent) == 1
    desk.restart(at("10:01"))
    assert len(desk.go("10:01")) == 2 and len(desk.go("10:02")) == 2

    late = Desk({"AAA": 0.1, "BBB": 0.1})
    late.broker.crash = 1
    with pytest.raises(KeyboardInterrupt):
        late.go("10:00")
    late.restart(at("11:00"))  # these targets are old by now
    assert len(late.go("11:00")) == 1


def test_simulated_orders_survive_a_crash_too(monkeypatch):
    model, store = Wants({"AAA": 0.1, "BBB": 0.1}), Store()

    def start():
        broker = SimBroker(["AAA", "BBB"], 100_000, at("09:00"), FREE, cal=CAL)
        e = Engine("t@paper", model, Market(Tape(), ["AAA", "BBB"], CAL, "5D"), broker, store)
        e.resume(at("09:00"))
        return e

    def crash(self, order):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(SimBroker, "submit", crash)
        start().run_due(lambda: at("10:00"))
    start().run_due(lambda: at("10:06"))
    assert store.get("t@paper", "positions") == {"AAA": 100.0, "BBB": 100.0}


def test_a_broker_that_is_down_gets_the_orders_later():
    desk = Desk({"AAA": 0.1})
    desk.broker.down = True
    assert desk.go("10:00") == {}
    desk.broker.down = False
    assert len(desk.go("10:01")) == 1 and len(desk.go("10:02")) == 1
    refused = Desk({"POOR": 0.1})
    refused.go("10:00")
    assert refused.detail() == "1 orders, 1 rejected"


def test_a_halt_cancels_what_is_left():
    desk = Desk({"AAA": 0.1}, {"use": "slices", "over": "20m", "every": "5m"})
    desk.go("10:00")
    desk.broker.fill(FIRST)
    desk.engine.halt("enough")
    assert len(desk.go("10:05")) == 1 and len(desk.go("10:10")) == 1
    assert "1 not completely filled" in desk.detail()


def test_cancel_and_flatten():
    desk = Desk({"AAA": 0.1}, positions={"BBB": -7, "AAA": 2.5, "OLD": 1})
    key = "t@paper"
    desk.store.set(key, "halted", "by hand")
    desk.store.set(key, "command", "flatten")
    sent = desk.go("09:40")
    assert {o.symbol: o.qty for o in desk.broker.sent.values()} == {
        "BBB": 7,
        "AAA": -2.5,
        "OLD": -1,
    }
    assert len(desk.go("10:00")) == len(sent) and desk.store.get(key, "command") is None
    assert all(s.open for s in desk.broker.states.values())  # halted, but these stay open
    for id in list(desk.broker.sent):
        desk.broker.fill(id)
    desk.go("10:01")
    assert not desk.broker.account().positions and desk.detail("flatten") == "3 orders"

    desk = Desk({"AAA": 0.1}, {"use": "limit", "wait": "session"})
    desk.go("10:00")
    desk.store.set(key, "command", "cancel")
    desk.go("10:01")
    assert not desk.broker.states[FIRST].open and desk.engine.executor.work is None
    assert len(desk.go("10:00", "2024-06-04")) == 2


@pytest.mark.parametrize("detached", [False, True])
def test_the_commands(tmp_path, monkeypatch, detached):
    """By hand, with the daemon and without it."""
    monkeypatch.setenv("STRATA_HOME", str(tmp_path / "user"))
    desk = tmp_path / "desk"
    run("new", desk)
    write(desk / "config.toml", "[ui]\nenabled = false\n[storage]\ncollect = false\n")
    store, key = Workspace(desk).store(), "example@paper"
    with pytest.raises(ConfigError, match="has not started"):
        run("cancel", "example", "-w", desk)
    engine = Workspace(desk).deployment("example").build_engine(store, at("09:00"))
    engine.run_due(lambda: at("16:06"))
    engine.run_due(lambda: at("16:06", "2024-06-04"))
    held = store.get(key, "positions")
    assert held and "filled" in run("orders", "example", "-w", desk).output
    if detached:
        run("up", "example", "-d", "-w", desk)
    try:
        refused = CliRunner().invoke(app, ["flatten", "example", "-w", str(desk)], input="n\n")
        assert refused.exit_code == 1 and store.get(key, "halted") is None
        said = run("flatten", "example", "--yes", "-w", desk).output
        assert "on paper" in said and all(symbol in said for symbol in held)
        for _ in range(100):
            if store.get(key, "command") is None:
                break
            real_sleep(0.1)
    finally:
        run("down", "-w", desk)
    newest = [o for o in store.rows("orders", key) if "flatten" in o["id"]]
    assert {o["symbol"] for o in newest} == set(store.get(key, "positions"))
    for o in newest:
        assert o["qty"] == pytest.approx(-store.get(key, "positions")[o["symbol"]])
    assert store.get(key, "halted") == "flattened by hand"


# settings ---------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "options, said",
    [
        ({"use": "vwap"}, "one of market, limit"),
        ({"use": "market", "wait": "5m"}, "takes no settings"),
        ({"use": "limit", "over": "5m"}, "takes offset, wait, then"),
        ({"use": "limit", "wait": "soon"}, "wait must be a time"),
        ({"use": "limit", "then": "pray"}, "then must be"),
        ({"use": "limit", "offset": "5"}, "offset must be a number"),
        ({"use": "slices", "max_share": 5}, "max_share must be"),
        ({"use": "slices", "over": "5m", "every": "10m"}, "longer than over"),
    ],
)
def test_wrong_settings(options, said):
    with pytest.raises(ConfigError, match=said):
        Execution.read(options)


def test_what_cannot_be_done_is_refused_at_the_start():
    sim = SimBroker(["AAA"], 1, DAY)
    for options in ({"use": "slices"}, {"use": "limit"}):
        with pytest.raises(ConfigError, match="shorter bars"):
            Execution.read(options).check(sim, "1D")
        Execution.read(options).check(sim, "5m")
    Execution.read({"use": "limit", "wait": "session"}).check(sim, "1D")
    Execution.read({"use": "slices"}).check(Street(), "1D")
    with pytest.raises(ConfigError, match="shorter bars"):
        Execution.read({"use": "slices", "max_share": 0.1}).check(Street(), "1D")

    class Plain:
        pass

    Execution().check(Plain(), "1D")
    with pytest.raises(ConfigError, match="does not report"):
        Execution.read({"use": "close"}).check(Plain(), "1D")
    simple = Street()
    simple.kinds = ("market",)
    with pytest.raises(ConfigError, match="does not take limit"):
        Execution.read({"use": "limit"}).check(simple, "5m")


def test_a_database_from_before_gets_the_new_columns(tmp_path):
    path = tmp_path / "s.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE orders (id TEXT PRIMARY KEY, deployment TEXT, at TEXT,"
                   " symbol TEXT, qty REAL, price REAL, status TEXT, detail TEXT)")  # fmt: skip
        db.execute("INSERT INTO orders VALUES ('a','t','2024','AAA',1,2,'submitted','')")
    store = Store(path)
    store.add_order("t", Order("b", DAY, "AAA", 1, 2, "limit", 3.0), "submitted")
    store.update_order("b", "filled", 1, 2.5)
    new, old = Store(path).rows("orders", "t")
    assert new["limit_price"] == 3 and new["filled_price"] == 2.5 and old["filled"] is None
    assert Limits() and shortfall([new, old]) == pytest.approx(2500)
