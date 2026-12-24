import pandas as pd
import pytest

from strata_harness import Calendar, daily, intraday, monthly, weekly

CAL = Calendar()


def local(schedule, start, end, cal=CAL):
    times = schedule.between(cal, *(pd.Timestamp(t, tz=cal.tz) for t in (start, end)))
    return [t.tz_convert(cal.tz).strftime("%m-%d %H:%M") for t in times]


def test_daily_follows_holidays_and_early_closes():
    # Thanksgiving is closed and the next day shuts at 13:00.
    assert local(daily(at="close-10m"), "2024-11-27", "2024-11-30") == [
        "11-27 15:50",
        "11-29 12:50",
    ]


def test_clock_times_follow_daylight_saving():
    utc = daily(at="09:45").between(
        CAL, pd.Timestamp("2024-03-08", tz="UTC"), pd.Timestamp("2024-03-12", tz="UTC")
    )
    assert [t.hour for t in utc] == [14, 13]


def test_every_n_sessions_does_not_depend_on_where_you_start():
    whole = local(daily(every=5), "2024-01-01", "2024-06-30")
    assert whole[-10:] == local(daily(every=5), "2024-01-01", "2024-06-30")[-10:]
    assert set(local(daily(every=5), "2024-03-06", "2024-06-30")) <= set(whole)


def test_weekly_and_monthly_pick_real_sessions():
    # Good Friday 2024 was March 29, so both the week and the month ended on the 28th.
    assert local(weekly(at="close"), "2024-03-25", "2024-03-31") == ["03-28 16:00"]
    assert local(monthly(at="close"), "2024-03-01", "2024-03-31") == ["03-28 16:00"]
    assert local(monthly(at="open", on="first"), "2024-06-01", "2024-06-30") == ["06-03 09:30"]


def test_intraday_stops_early_on_a_half_day():
    times = local(intraday("30m", start="open+1h", end="close-30m"), "2024-11-29", "2024-11-30")
    assert (times[0], times[-1], len(times)) == ("11-29 10:30", "11-29 12:30", 5)


def test_schedules_combine_and_know_what_is_next():
    both = daily(at="open") | daily(at="close")
    assert len(local(both, "2024-06-03", "2024-06-04")) == 2
    after = pd.Timestamp("2024-07-03 18:00", tz="UTC")  # the July 3 half day has ended
    assert daily(at="open").next(CAL, after) == pd.Timestamp("2024-07-05 13:30", tz="UTC")


def test_unreadable_times_say_what_would_work():
    with pytest.raises(ValueError, match="close-10m"):
        local(daily(at="noonish"), "2024-06-03", "2024-06-04")
