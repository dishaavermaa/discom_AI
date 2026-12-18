"""
test_features.py: tests for forecast_features.py and baseline.py.

All tests use a tiny FAKE table, not the real data. Why?
    - We know the right answer in advance, so we can check it exactly.
    - It is fast, and it works on a machine without the dataset (like CI).

The fake load is just the hour number: 0, 1, 2, 3 ...
So at hour 600, the load "1 week ago" must be 600 - 168 = 432.
"""

from __future__ import annotations

import pandas as pd
import pytest

from discom_ai.config import load_settings
from discom_ai.features.forecast_features import (
    TARGET,
    add_calendar_features,
    build_features,
    feature_columns,
)
from discom_ai.models.forecast.baseline import predict_baseline, time_split, wape

N_HOURS = 800  # must be more than 504 (the longest lag)
F02_START = 100_000  # F02's load is huge, so any mix-up with F01 is obvious


@pytest.fixture
def settings():
    return load_settings()


@pytest.fixture
def holidays() -> pd.DataFrame:
    return pd.DataFrame({"holiday_date": pd.to_datetime(["2013-08-26"])})


@pytest.fixture
def feeder() -> pd.DataFrame:
    """Two feeders. F01 load = 0, 1, 2 ... and F02 load = 100000, 100001 ..."""
    hours = pd.date_range("2013-01-01", periods=N_HOURS, freq="h")
    tables = [
        pd.DataFrame(
            {
                "feeder_id": feeder_id,
                "hour_ts": hours,
                TARGET: [float(start + i) for i in range(N_HOURS)],
                "temperature_c": 10.0,
            }
        )
        for feeder_id, start in [("F01", 0), ("F02", F02_START)]
    ]
    return pd.concat(tables, ignore_index=True)


def row_at(df: pd.DataFrame, feeder_id: str, hour_number: int) -> pd.Series:
    """Get the single row of one feeder at one hour number."""
    hour_ts = pd.Timestamp("2013-01-01") + pd.Timedelta(hours=hour_number)
    rows = df[(df["feeder_id"] == feeder_id) & (df["hour_ts"] == hour_ts)]
    assert len(rows) == 1
    return rows.iloc[0]


# --- 1. Leakage --------------------------------------------------------------
def test_features_never_use_the_last_week(feeder, holidays, settings):
    # NOTE: how do you PROVE there is no leakage? Change the load of the
    # last 168 hours to nonsense. At forecast time we can't know those hours,
    # so no feature may change. If one does, it was looking at the future.
    horizon = pd.Timedelta(hours=settings.forecast.horizon_hours)
    changed = feeder.copy()
    changed.loc[changed["hour_ts"] > changed["hour_ts"].max() - horizon, TARGET] = 9999.0

    columns = feature_columns(settings.forecast)
    before = build_features(feeder, holidays, settings)[columns]
    after = build_features(changed, holidays, settings)[columns]

    pd.testing.assert_frame_equal(before, after)


def test_target_is_not_a_feature(settings):
    # Giving the model the answer as a clue = a perfect, useless score.
    assert TARGET not in feature_columns(settings.forecast)


# --- 2. Correct values -------------------------------------------------------
def test_lags_are_the_right_hours(feeder, holidays, settings):
    row = row_at(build_features(feeder, holidays, settings), "F01", 600)
    assert row["lag_168"] == 600 - 168
    assert row["lag_336"] == 600 - 336
    assert row["lag_504"] == 600 - 504


def test_rolling_mean_ends_one_week_ago(feeder, holidays, settings):
    row = row_at(build_features(feeder, holidays, settings), "F01", 600)
    # The 24 hours ending one week ago are 409, 410 ... 432. Average = 420.5
    assert row["roll_mean_24"] == pytest.approx(420.5)


def test_feeders_do_not_mix(feeder, holidays, settings):
    df = build_features(feeder, holidays, settings)
    columns = ["lag_168", "lag_336", "lag_504", "roll_mean_24", "roll_mean_168"]
    f01 = df.loc[df["feeder_id"] == "F01", columns]
    f02 = df.loc[df["feeder_id"] == "F02", columns]
    assert f01.max().max() < F02_START
    assert f02.min().min() >= F02_START


def test_row_order_does_not_matter(feeder, holidays, settings):
    # shift() counts rows, so it is only right if the code sorts by time first.
    shuffled = feeder.sample(frac=1, random_state=42)
    pd.testing.assert_frame_equal(
        build_features(feeder, holidays, settings),
        build_features(shuffled, holidays, settings),
    )


def test_rows_without_full_history_are_dropped(feeder, holidays, settings):
    df = build_features(feeder, holidays, settings)
    assert len(df) == 2 * (N_HOURS - 504)
    assert df[feature_columns(settings.forecast)].notna().all().all()


# --- 3. Calendar -------------------------------------------------------------
def test_hour_is_local_time(holidays):
    # 06:00 UTC is 06:00 in London in winter, but 07:00 in summer.
    df = pd.DataFrame({"hour_ts": pd.to_datetime(["2013-01-15 06:00", "2013-07-15 06:00"])})
    result = add_calendar_features(df, holidays, "Europe/London")
    assert result["hour"].tolist() == [6, 7]


def test_holiday_uses_the_local_date(holidays):
    # 25 Aug 23:00 UTC is already 26 Aug 00:00 in London, and that is a holiday.
    df = pd.DataFrame({"hour_ts": pd.to_datetime(["2013-08-25 22:00", "2013-08-25 23:00"])})
    result = add_calendar_features(df, holidays, "Europe/London")
    assert result["is_holiday"].tolist() == [0, 1]


# --- 4. Split, WAPE and baseline ---------------------------------------------
def test_time_split_puts_the_newest_weeks_in_test(feeder):
    train, test = time_split(feeder, test_weeks=1)
    assert train["hour_ts"].max() < test["hour_ts"].min()  # no overlap in time
    assert len(test) == 2 * 7 * 24  # 2 feeders x 7 days x 24 hours
    assert len(train) + len(test) == len(feeder)  # no row lost


def test_wape_matches_hand_calculation():
    actual = pd.Series([100.0, 50.0, 50.0])
    predicted = pd.Series([90.0, 60.0, 50.0])
    # Errors are 10 + 10 + 0 = 20, total load is 200. +10 and -10 must not cancel.
    assert wape(actual, predicted) == pytest.approx(0.10)


def test_wape_rejects_zero_total():
    with pytest.raises(ValueError, match="total load is zero"):
        wape(pd.Series([0.0, 0.0]), pd.Series([1.0, 1.0]))


def test_baseline_is_last_week(feeder, holidays, settings):
    df = build_features(feeder, holidays, settings)
    # Our fake load grows by 1 per hour, so last week is always exactly 168 lower.
    assert (df[TARGET] - predict_baseline(df) == 168).all()
