"""From target weights to orders: what is allowed, what is traded, and in which order."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from strata_harness import Limits
from strata_harness.broker import Account
from strata_harness.engine import LimitBreached, clean_targets, plan_orders

PRICES = pd.Series({"AAA": 10.0, "BBB": 50.0, "CCC": np.nan})


def orders(weights, positions=None, limits=None, equity=1000.0, **broker):
    """What is traded, as (symbol, shares now, shares once those are done)."""
    able = {"fractional": True, "can_flip": True, **broker}
    prices = PRICES.dropna()
    trades = plan_orders(
        pd.Series(weights, dtype=float).reindex(prices.index).fillna(0.0),
        prices,
        Account(cash=0.0, equity=equity, positions=positions or {}),
        SimpleNamespace(**able),
        limits or Limits(),
    )
    return [(t.symbol, t.first, t.then) for t in trades]


def test_weights_become_shares():
    assert orders({"AAA": 0.5, "BBB": -0.25}) == [("BBB", -5.0, 0.0), ("AAA", 50.0, 0.0)]
    assert orders({}) == []


def test_only_the_difference_from_what_is_held_is_traded():
    assert orders({"AAA": 0.5}, {"AAA": 30.0}) == [("AAA", 20.0, 0.0)]
    assert orders({"AAA": 0.5}, {"AAA": 50.0}) == []
    assert orders({}, {"AAA": 30.0, "BBB": -2.0}) == [("AAA", -30.0, 0.0), ("BBB", 2.0, 0.0)]


def test_sales_go_before_purchases():
    found = orders({"AAA": 0.5, "BBB": 0.1}, {"BBB": 10.0})
    assert [symbol for symbol, *_ in found] == ["BBB", "AAA"]


def test_whole_shares_are_rounded_towards_nothing():
    assert orders({"AAA": 0.555, "BBB": -0.48}, fractional=False) == [
        ("BBB", -9.0, 0.0),
        ("AAA", 55.0, 0.0),
    ]
    # Some brokers only take whole shares short.
    assert orders({"AAA": 0.555, "BBB": -0.48}, fractional_shorts=False) == [
        ("BBB", -9.0, 0.0),
        ("AAA", 55.5, 0.0),
    ]


def test_small_changes_are_left_out_but_positions_are_always_closed():
    limits = Limits(min_order=20.0)
    assert orders({"AAA": 0.51}, {"AAA": 50.0}, limits) == []
    assert orders({"AAA": 0.53}, {"AAA": 50.0}, limits) == [("AAA", 3.0, 0.0)]
    assert orders({}, {"AAA": 0.5}, limits) == [("AAA", -0.5, 0.0)]


def test_changing_sides_takes_two_orders_where_it_has_to():
    assert orders({"AAA": -0.1}, {"AAA": 20.0}) == [("AAA", -30.0, 0.0)]
    assert orders({"AAA": -0.1}, {"AAA": 20.0}, can_flip=False) == [("AAA", -20.0, -10.0)]
    assert orders({"AAA": 0.1}, {"AAA": -20.0}, can_flip=False) == [("AAA", 20.0, 10.0)]


def test_targets_are_completed_with_zeros():
    found = clean_targets({"BBB": 0.5}, PRICES)
    assert found.to_dict() == {"AAA": 0.0, "BBB": 0.5, "CCC": 0.0}
    assert clean_targets(pd.Series({"AAA": 1.0}), PRICES)["AAA"] == 1.0
    assert clean_targets({"CCC": 0.0}, PRICES)["CCC"] == 0.0  # nothing to trade, so no price


@pytest.mark.parametrize(
    "targets, message",
    [
        ({"ZZZ": 0.5}, "does not trade.*ZZZ"),
        ({"AAA": np.nan}, "not finite.*AAA"),
        ({"AAA": np.inf}, "not finite.*AAA"),
        ({"CCC": 0.1}, "no price.*CCC"),
    ],
)
def test_targets_that_cannot_be_traded(targets, message):
    with pytest.raises(ValueError, match=message):
        clean_targets(targets, PRICES)


def test_limits():
    weights = pd.Series({"AAA": 0.6, "BBB": -0.4})
    Limits(max_gross=1.0, max_weight=0.6).check(weights)  # exactly at both
    with pytest.raises(LimitBreached, match="1.00 is over max_gross 0.9"):
        Limits(max_gross=0.9).check(weights)
    with pytest.raises(LimitBreached, match="AAA"):
        Limits(max_weight=0.5).check(weights)
    with pytest.raises(LimitBreached, match="BBB"):  # a short position counts by its size
        Limits(max_weight=0.3).check(weights * [0.1, 1.0])
