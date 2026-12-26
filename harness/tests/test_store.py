"""The database: what is kept, what is replaced, and what stays apart."""

import pandas as pd
import pytest

from strata_harness.broker import Fill, Order
from strata_harness.store import Store, stamp


def at(text):
    return pd.Timestamp(text, tz="UTC")


def test_the_order_of_times_is_the_order_of_their_text():
    times = [at("2024-06-03 09:30"), at("2024-06-03 09:30:00.000001"), at("2024-06-03 10:00")]
    assert [stamp(t) for t in times] == sorted(stamp(t) for t in reversed(times))
    assert stamp(pd.Timestamp("2024-06-03 09:30", tz="America/New_York")) == stamp(
        at("2024-06-03 13:30")
    )


def test_an_event_has_one_status():
    store, when = Store(), at("2024-06-03")
    assert store.status("a", "decide", when) is None
    store.record("a", "decide", when, "started")
    store.record("a", "decide", when, "done", "3 orders")
    store.amend("a", "decide", when, "1 cancelled")
    assert store.status("a", "decide", when) == "done"
    (row,) = store.rows("events", "a")
    assert row["detail"] == "3 orders; 1 cancelled"
    store.record("a", "fit", when, "done")
    store.amend("a", "fit", when, "first words")
    assert store.rows("events", "a")[0]["detail"] == "first words"


def test_only_what_was_cut_off_is_marked_as_interrupted():
    store = Store()
    store.record("a", "decide", at("2024-06-03"), "done")
    store.record("a", "decide", at("2024-06-04"), "started")
    store.record("b", "decide", at("2024-06-04"), "started")
    assert store.mark_interrupted("a") == ["decide"] and store.mark_interrupted("a") == []
    assert store.status("a", "decide", at("2024-06-03")) == "done"
    assert store.status("a", "decide", at("2024-06-04")) == "interrupted"
    assert store.status("b", "decide", at("2024-06-04")) == "started"


def test_a_fill_counts_once_and_orders_are_updated():
    store = Store()
    fill = Fill("f1", at("2024-06-03"), "AAA", 5, 10.0, 0.1)
    store.add_fills("a", [fill, fill])
    store.add_fills("a", [fill])
    assert len(store.rows("fills", "a")) == 1
    store.add_order("a", Order("o1", at("2024-06-03"), "AAA", 5, 10.0, "limit", 10.5), "sent")
    store.update_order("o1", "filled", 5, 10.2, "all of it")
    (order,) = store.rows("orders", "a")
    wanted = {"status": "filled", "filled": 5, "filled_price": 10.2, "limit_price": 10.5}
    assert wanted.items() <= order.items() and order["detail"] == "all of it"


def test_rows_come_newest_first_and_only_from_known_tables():
    store = Store()
    for day in (3, 5, 4):
        store.record("a", "decide", at(f"2024-06-0{day}"), "done")
    assert [r["at"][8:10] for r in store.rows("events", "a", 2)] == ["05", "04"]
    with pytest.raises(ValueError):
        store.rows("state; DROP TABLE events", "a")


def test_equity_is_a_series_and_a_moment_has_one_value():
    store = Store()
    assert store.equity("a").empty
    store.add_equity("a", [(at("2024-06-04"), 2.0), (at("2024-06-03"), 1.0)])
    store.add_equity("a", [(at("2024-06-04"), 3.0)])
    assert store.equity("a").tolist() == [1.0, 3.0]
    assert store.equity("a").index[0] == at("2024-06-03") and store.equity("b").empty


def test_state_can_be_anything_that_json_has(tmp_path):
    store = Store(tmp_path / "s.db")
    for value in ({"a": [1, None]}, "text", 0, False, None):
        store.set("a", "key", value)
        assert Store(tmp_path / "s.db").get("a", "key") == value
    assert store.get("a", "other") is None and store.get("a", "other", 5) == 5
    assert store.get("b", "key", "none") == "none"


def test_the_newest_fits_are_kept_and_the_last_one_is_in_charge():
    store = Store()
    for day in range(1, 6):
        assert store.save_fit("a", at(f"2024-06-0{day}"), {"day": day}, keep=3)
    versions = [version for version, _ in store.fits("a")]
    assert [v[8:10] for v in versions] == ["05", "04", "03"]
    assert store.get("a", "active") == versions[0]
    assert store.load_fit("a", versions[2]) == {"day": 3}


def test_the_same_model_again_does_not_undo_a_rollback():
    store = Store()
    store.save_fit("a", at("2024-06-01"), "old")
    store.save_fit("a", at("2024-06-02"), "new")
    older = store.fits("a")[1][0]
    store.set("a", "active", older)
    assert not store.save_fit("a", at("2024-06-03"), "new")
    assert store.get("a", "active") == older and len(store.fits("a")) == 2
    assert store.save_fit("a", at("2024-06-04"), "newer")
    assert store.get("a", "active") == stamp(at("2024-06-04"))
