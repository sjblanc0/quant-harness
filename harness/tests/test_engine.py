"""The promises: no lookahead, paper equals backtest, nothing trades twice, limits hold."""

import numpy as np
import pandas as pd
import pytest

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
from strata_harness.engine import LimitBreached, MidBar
from strata_harness.store import Store
from tests.models import Broken, Fast, Greedy, Hold, Tilt

CAL = Calendar()
AB = ["AAA", "BBB"]


def market(model, symbols=AB, freq="1D", source=None, tables=None):
    return Market(source or Synthetic(freq), symbols, CAL, model.window, tables)


class Clock:
    def __init__(self, time):
        self.time = pd.Timestamp(time)

    def __call__(self):
        return self.time


def engine(model, store, clock, limits=None, **kw):
    m = market(model, **kw)
    broker = SimBroker(m.symbols, 100_000, clock(), Costs())
    e = Engine("t@paper", model, m, broker, store, limits)
    e.resume(clock())
    return e


class Corrupted(Synthetic):
    """The same prices, except that everything after ``cut`` is garbage."""

    cut = pd.Timestamp("2024-03-15")

    def fetch(self, symbols, start, end):
        rows = super().fetch(symbols, start, end)
        late = rows["time"].dt.tz_localize(None) >= self.cut
        rows.loc[late, ["open", "high", "low", "close"]] *= 7
        return rows


@pytest.mark.parametrize("model", [Tilt(), Fast()])
def test_the_future_cannot_change_the_past(model):
    freq, symbols = ("5m", ["AAA"]) if isinstance(model, Fast) else ("1D", AB)
    runs = [
        backtest(model, market(model, symbols, source=s), "2024-03-01", "2024-03-28", stress=())
        for s in (Synthetic(freq), Corrupted(freq))
    ]
    before = [r.equity[r.equity.index < "2024-03-15"] for r in runs]
    assert len(before[0]) > 5
    pd.testing.assert_series_equal(*before)
    assert runs[0].equity.iloc[-1] != runs[1].equity.iloc[-1]


@pytest.mark.parametrize("model", [Tilt(), Fast()])
def test_paper_trading_equals_the_backtest_even_across_restarts(model, tmp_path):
    fast = isinstance(model, Fast)
    freq, symbols, step = ("5m", ["AAA"], "5min") if fast else ("1D", AB, "6h")
    start, end = "2024-06-03", "2024-06-05" if fast else "2024-07-31"
    expected = backtest(model, market(model, symbols, freq), start, end, stress=())

    begin = pd.Timestamp(start, tz=CAL.tz).tz_convert("UTC")
    finish = expected.equity.index[-1]
    clock = Clock(begin)
    # A new process at every wake-up, a few seconds late each time.
    while clock.time < finish + pd.Timedelta(step):
        e = engine(model, Store(tmp_path / "h.db"), clock, symbols=symbols, freq=freq)
        e.grace = pd.Timedelta("7h")
        e.run_due(clock)
        clock.time += pd.Timedelta(step) + pd.Timedelta("3s")
    actual = Store(tmp_path / "h.db").equity("t@paper")
    pd.testing.assert_series_equal(
        actual[actual.index <= finish], expected.equity.iloc[1:], check_names=False
    )


def test_a_decision_sees_its_own_bar_and_trades_at_the_next_open():
    seen = {}

    class Look(Model):
        when = daily(at="close")
        window = "30D"

        def decide(self, ctx):
            seen[ctx.now] = ctx.history("close").index[-1]
            return {"AAA": 1.0}

    m = market(Look(), ["AAA"])
    r = backtest(Look(), m, "2024-06-03", "2024-06-05", costs=Costs(0, 0), stress=())
    assert len(seen) == 3 and all(now == last for now, last in seen.items())
    opens, closes = m.bars.open["AAA"].iloc[-3:], m.bars.close["AAA"].iloc[-3:]
    shares = 100_000 / closes.iloc[0]
    assert r.returns.iloc[0] == 0
    assert r.returns.iloc[1] == pytest.approx(shares * (closes.iloc[1] - opens.iloc[1]) / 100_000)


def test_deciding_inside_a_bar_is_refused_rather_than_never_filled():
    class Late(Model):
        when = daily(at="close-10m")
        window = "30D"

        def decide(self, ctx):
            return {"AAA": 1.0}

    with pytest.raises(MidBar, match="15:50:00 falls inside a 1D bar"):
        backtest(Late(), market(Late()), "2024-06-03", "2024-06-05")
    with pytest.raises(MidBar):  # a daemon refuses to start, too
        engine(Late(), Store(), Clock("2024-06-03 12:00Z"))
    assert backtest(Late(), market(Late(), freq="5m"), "2024-06-03", "2024-06-05").fills


def test_cash_and_shares_always_add_up():
    m = market(Tilt())
    m.load(pd.Timestamp("2024-01-02", tz="UTC"), pd.Timestamp("2024-06-28", tz="UTC"))
    broker = SimBroker(AB, 50_000, pd.Timestamp("2024-01-02", tz="UTC"), Costs(bps=0, borrow=0))
    rng, store = np.random.default_rng(0), Store()

    class Random(Model):
        window = "30D"

        def decide(self, ctx):
            return dict(zip(AB, rng.uniform(-0.5, 0.5, 2), strict=True))

    e = Engine("x", Random(), m, broker, store, strict=True)
    pnl, held, last = 0.0, np.zeros(2), None
    for end in m.bars.end[m.bars.end > broker.time]:
        e.sync(end)
        bar = m.bars.between(end - pd.Timedelta("1ns"), end)
        opened, closed = bar.open.to_numpy()[0], bar.close.to_numpy()[0]
        if last is not None:
            pnl += held @ (opened - last)
        held, last = broker.qty.copy(), closed
        pnl += held @ (closed - opened)
        assert broker.equity == pytest.approx(50_000 + pnl)
        e.step("decide", end)


def test_costs_come_out_of_equity_and_stress_doubles_them():
    m = market(Hold(), ["AAA"])
    r = backtest(Hold(), m, "2024-01-02", "2024-12-31", costs=Costs(bps=10, borrow=0))
    assert r.stressed[2.0].sum() < r.returns.sum()


def test_nothing_runs_twice(tmp_path):
    clock = Clock("2024-06-03 20:06Z")
    e = engine(Hold(), Store(tmp_path / "h.db"), Clock("2024-06-03 19:00Z"))
    for _ in range(3):
        e.run_due(clock)
    again = engine(Hold(), Store(tmp_path / "h.db"), clock)
    again.run_due(clock)
    assert len(again.store.rows("orders", "t@paper")) == 1
    again.step("decide", pd.Timestamp("2024-06-03 20:05Z"))
    assert len(again.store.rows("orders", "t@paper")) == 1


def test_an_event_cut_off_by_a_crash_is_not_retried(tmp_path):
    store, at = Store(tmp_path / "h.db"), pd.Timestamp("2024-06-03 20:05Z")
    engine(Hold(), store, Clock("2024-06-03 19:00Z"))
    store.record("t@paper", "decide", at, "started")
    clock = Clock("2024-06-03 20:06Z")
    engine(Hold(), store, clock).run_due(clock)
    assert store.status("t@paper", "decide", at) == "interrupted"
    assert store.rows("orders", "t@paper") == []


def test_a_late_decision_is_missed_but_a_late_fit_still_runs():
    store = Store()
    e = engine(Tilt(), store, Clock("2024-06-03 19:00Z"))
    e.run_due(Clock("2024-06-03 19:01Z"))  # the first fit
    e.run_due(Clock("2024-06-14 21:30Z"))
    by_status = {(r["kind"], r["status"]) for r in store.rows("events", "t@paper")}
    assert by_status == {("fit", "done"), ("fit", "skipped"), ("decide", "missed")}
    assert store.get("t@paper", "active").startswith("2024-06-14")


def test_a_decision_waits_for_its_bar():
    class Slow(Synthetic):
        ready = False

        def fetch(self, symbols, start, end):
            rows = super().fetch(symbols, start, end)
            return rows if self.ready else rows[rows["time"] < "2024-06-03"]

    source, store = Slow(), Store()
    e = engine(Hold(), store, Clock("2024-06-03 19:00Z"), source=source)
    e.run_due(Clock("2024-06-03 20:06Z"))
    assert store.rows("events", "t@paper") == []
    source.ready = True
    e.run_due(Clock("2024-06-03 20:07Z"))
    assert store.rows("events", "t@paper")[0]["status"] == "done"


@pytest.mark.parametrize(("model", "status"), [(Broken(), "failed"), (Greedy(), "rejected")])
def test_a_bad_decision_is_recorded_and_trades_nothing(model, status):
    store = Store()
    e = engine(model, store, Clock("2024-06-03 19:00Z"))
    e.run_due(Clock("2024-06-03 20:06Z"))
    assert store.rows("events", "t@paper")[0]["status"] == status
    assert store.rows("orders", "t@paper") == []


def test_a_backtest_raises_model_errors():
    with pytest.raises(RuntimeError, match="model bug"):
        backtest(Broken(), market(Broken()), "2024-06-03", "2024-06-05")
    with pytest.raises(LimitBreached, match="max_gross"):
        backtest(Greedy(), market(Greedy()), "2024-06-03", "2024-06-05")


def test_drawdown_limit_halts_and_halting_stops_trades():
    r = backtest(
        Fast(), market(Fast(), ["AAA"], "5m"), "2024-06-03", "2024-06-28",
        costs=Costs(bps=50), limits=Limits(max_drawdown=0.1), stress=(),
    )  # fmt: skip
    assert "drawdown" in r.halted
    assert r.metrics["max_drawdown"] > -0.2

    store = Store()
    e = engine(Hold(), store, Clock("2024-06-03 19:00Z"))
    e.halt("by hand")
    e.run_due(Clock("2024-06-03 20:06Z"))
    assert store.rows("events", "t@paper")[0]["status"] == "halted"
    assert store.rows("orders", "t@paper") == []


def test_tables_show_only_what_was_known():
    news = pd.DataFrame(
        {"score": [1, 2]}, index=pd.to_datetime(["2024-06-03 12:00Z", "2024-06-04 23:00Z"])
    )
    seen = []

    class Reader(Model):
        window = "30D"

        def decide(self, ctx):
            seen.append(ctx.table("news")["score"].tolist())

    m = market(Reader(), tables={"news": lambda: news})
    backtest(Reader(), m, "2024-06-03", "2024-06-06", stress=())
    assert seen == [[1], [1], [1, 2]]


def test_a_split_in_adjusted_history_does_not_change_equity(tmp_path):
    class Split(Synthetic):
        factor = 1.0

        def fetch(self, symbols, start, end):
            rows = super().fetch(symbols, start, end)
            rows[["open", "high", "low", "close"]] *= self.factor
            return rows

    curves = []
    for factor in (1.0, 0.25):
        source, store = Split(), Store()
        e = engine(Hold(), store, Clock("2024-06-03 19:00Z"), source=source)
        for day in pd.bdate_range("2024-06-03", "2024-06-14"):
            source.factor = factor if day >= pd.Timestamp("2024-06-07") else 1.0
            e.run_due(Clock(f"{day.date()} 20:06Z"))
        curves.append(store.equity("t@paper"))
    pd.testing.assert_series_equal(*curves)
