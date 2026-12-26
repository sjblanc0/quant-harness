import pandas as pd
import pytest

from strata_harness import Calendar, daily, intraday, monthly, weekly
from strata_harness.schedule import Schedule, refit_schedule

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


@pytest.mark.parametrize(
    "at, wanted",
    [
        ("open", "09:30"),
        ("open-30m", "09:00"),
        ("close", "16:00"),
        ("close + 1h", "17:00"),
        (" 9:45 ", "09:45"),
    ],
)
def test_times_of_a_session(at, wanted):
    found = CAL.resolve(at, pd.Timestamp("2024-06-03"))
    assert found.tz_convert(CAL.tz).strftime("%H:%M") == wanted


@pytest.mark.parametrize("at", ["", "noon", "close*2", "9", "25:99", "close-soon"])
def test_what_is_no_time(at):
    with pytest.raises(ValueError):
        CAL.resolve(at, pd.Timestamp("2024-06-03"))


def test_the_session_at_a_time():
    open_, close = CAL.hours(pd.Timestamp("2024-06-03"))
    second = pd.Timedelta("1s")
    assert CAL.closes_at(open_) == CAL.closes_at(close + second) == close
    assert CAL.closes_at(open_ - second) == CAL.hours(pd.Timestamp("2024-05-31"))[1]
    assert CAL.closes_before(close) == close and CAL.closes_before(close - second) < open_
    assert CAL.hours_at(close) == (open_, close)
    assert CAL.index_of(open_) == CAL.index_of(open_ - second) + 1
    assert CAL.index_of(open_) == CAL.number(pd.Timestamp("2024-06-03"))


def test_a_year_has_as_many_sessions_as_the_market():
    assert CAL.per_year == 252 and Calendar("24/7").per_year == 365


def test_the_start_is_left_out_and_the_end_is_not():
    close = pd.Timestamp("2024-06-03 20:00", tz="UTC")
    rule = daily(at="close")
    assert rule.between(CAL, close, close) == []
    assert rule.between(CAL, close - pd.Timedelta("1ns"), close) == [close]
    assert rule.next(CAL, close) == close + pd.Timedelta("1D")


def test_a_rare_schedule_is_found_and_an_empty_one_ends():
    after = pd.Timestamp("2024-01-31 23:00", tz="UTC")
    assert monthly(at="close").next(CAL, after).strftime("%m-%d") == "02-29"
    never = Schedule(lambda cal, session: [])
    assert never.next(CAL, after) is None and never.label == "custom"


def test_schedules_that_make_no_sense():
    for wrong in (lambda: weekly(on="middle"), lambda: intraday("0m"), lambda: intraday("-5m")):
        with pytest.raises(ValueError):
            wrong()


def test_labels_say_what_a_schedule_does():
    assert daily(every=5).label == "every 5 sessions at close+5m"
    assert (weekly() | monthly(on="first")).label == (
        "weekly on the last session at close+5m | monthly on the first session at close+5m"
    )


@pytest.mark.parametrize(
    "text", ["", "hourly at close", "every 0 sessions at close", "daily", "daily at noonish"]
)
def test_refit_schedules_that_cannot_be_read(text):
    with pytest.raises(ValueError):
        refit_schedule(text, CAL)
