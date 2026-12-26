"""The numbers that people compare models with, against values worked out by hand."""

import numpy as np
import pandas as pd
import pytest

from strata_harness import Calendar
from strata_harness.report import breakdown, daily_returns, metrics, shortfall

CAL = Calendar()


def series(values, days):
    return pd.Series(values, index=pd.to_datetime(days), dtype=float)


def readings(values):
    index = pd.to_datetime(list(values), utc=True)
    return pd.Series(list(values.values()), index=index, dtype=float)


def test_metrics():
    m = metrics(series([0.1, -0.2, 0.0, 0.05], ["2024-01-02"] * 4))
    growth = 1.1 * 0.8 * 1.05
    returns = np.array([0.1, -0.2, 0.0, 0.05])
    assert m["days"] == 4
    assert m["total_return"] == pytest.approx(growth - 1)
    assert m["cagr"] == pytest.approx(growth ** (252 / 4) - 1)
    assert m["sharpe"] == pytest.approx(returns.mean() / returns.std(ddof=1) * 252**0.5)
    assert m["volatility"] == pytest.approx(returns.std(ddof=1) * 252**0.5)
    assert m["max_drawdown"] == pytest.approx(-0.2)
    assert m["hit_rate"] == pytest.approx(2 / 3)  # a day without a position does not count
    assert m["worst_day"] == -0.2


def test_a_loss_on_the_first_day_is_a_drawdown():
    assert metrics(series([-0.1, 0.05], ["2024-01-02"] * 2))["max_drawdown"] == pytest.approx(-0.1)


def test_there_can_be_too_little_to_say():
    empty = metrics(pd.Series(dtype=float))
    assert empty.pop("days") == 0 and set(empty.values()) == {None}
    one = metrics(series([0.01], ["2024-01-02"]))
    assert one["sharpe"] is None and one["volatility"] is None and one["hit_rate"] == 1
    still = metrics(series([0.0, 0.0], ["2024-01-02"] * 2))
    assert still["sharpe"] is None and still["hit_rate"] is None
    assert metrics(series([-1.0, 0.0], ["2024-01-02"] * 2))["cagr"] == -1


def test_sessions_are_those_of_the_exchange():
    equity = readings(
        {
            "2024-06-03 13:30Z": 100,
            "2024-06-03 20:00Z": 101,
            "2024-06-04 00:30Z": 102,  # still the evening of the 3rd in New York
            "2024-06-04 20:00Z": 51,
        }
    )
    found = daily_returns(equity, CAL)
    assert list(found.index) == [pd.Timestamp("2024-06-03"), pd.Timestamp("2024-06-04")]
    assert found.tolist() == pytest.approx([0.02, -0.5])


def test_the_money_at_the_start_is_not_a_session():
    equity = readings({"2024-05-31 21:00Z": 100, "2024-06-03 20:00Z": 110})
    assert daily_returns(equity, CAL).to_dict() == {pd.Timestamp("2024-06-03"): pytest.approx(0.1)}
    assert daily_returns(equity.iloc[:0], CAL).empty


def test_a_session_can_end_at_midnight():
    always = Calendar("24/7")
    equity = readings({"2024-06-02 00:00Z": 100, "2024-06-03 00:00Z": 110})
    assert list(daily_returns(equity, always).index) == [pd.Timestamp("2024-06-02")]


@pytest.mark.parametrize(
    "by, periods",
    [
        ("year", ["2024", "2025"]),
        ("quarter", ["2024Q4", "2025Q1"]),
        ("month", ["2024-12", "2025-01"]),
        ("week", ["2024-W52", "2025-W01"]),  # December 30 belongs to the first week of 2025
    ],
)
def test_breakdowns(by, periods):
    returns = series([0.1, 0.2, -0.5], ["2024-12-27", "2024-12-30", "2025-01-02"])
    found = breakdown(returns, by)
    assert [p["period"] for p in found] == periods
    assert sum(p["days"] for p in found) == 3
    whole = np.prod([1 + p["total_return"] for p in found])
    assert whole == pytest.approx(1.1 * 1.2 * 0.5)
    assert breakdown(returns.iloc[:0], by) == []


def test_shortfall_is_what_was_lost_against_the_price_of_the_decision():
    orders = [
        {"filled": 10, "filled_price": 101.0, "price": 100.0},  # bought 1% too dear
        {"filled": -30, "filled_price": 101.0, "price": 100.0},  # and sold 1% better
        {"filled": 0, "filled_price": None, "price": 100.0},
        {"filled": None, "filled_price": None, "price": 100.0},
    ]
    assert shortfall(orders) == pytest.approx((100 - 300) / 4)
    assert [o["shortfall"] for o in orders] == [pytest.approx(100), pytest.approx(-100), None, None]
    assert shortfall([]) is None
