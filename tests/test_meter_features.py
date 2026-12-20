"""
test_meter_features.py: do the 5 clues mean what we say they mean?

A tiny fake feeder: 20 homes, 12 weeks, everybody uses 50 kWh a week. Each test
changes one thing and checks how the clues react.
"""

from __future__ import annotations

import pandas as pd
import pytest

from discom_ai.config import load_settings
from discom_ai.features.meter_features import FEATURES, build_features

WEEKS = pd.date_range("2013-01-07", periods=12, freq="7D")
THIEF = "M00"


@pytest.fixture(scope="module")
def cfg():
    return load_settings().theft


@pytest.fixture
def weekly() -> pd.DataFrame:
    """One row per home per week. Every home is steady."""
    homes = pd.DataFrame({"meter_id": [f"M{i:02d}" for i in range(20)], "feeder_id": "F01"})
    df = homes.merge(pd.DataFrame({"week_start": WEEKS}), how="cross")
    return df.assign(kwh_total=50.0, kwh_std=0.1, night_ratio=0.2, n_hours=168)


def last_week(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["week_start"] == WEEKS[-1]].set_index("meter_id")


def test_steady_home_shows_no_change(weekly, cfg):
    clues = last_week(build_features(weekly, cfg))
    for name in ["usage_change", "night_change", "variation_change", "usage_vs_feeder"]:
        assert clues[name].to_numpy() == pytest.approx(1.0)


def test_sudden_drop_shows_up_only_for_that_home(weekly, cfg):
    stealing = (weekly["meter_id"] == THIEF) & (weekly["week_start"] >= WEEKS[-4])
    weekly.loc[stealing, "kwh_total"] = 10.0

    clues = last_week(build_features(weekly, cfg))
    # 10 / 50 = 0.2. The neighbours' average moves a little too, so allow 0.02.
    # This also proves "before" and "now" don't overlap: if they did, we'd see 0.27.
    assert clues.loc[THIEF, "usage_change"] == pytest.approx(0.2, abs=0.02)
    assert clues.drop(THIEF)["usage_change"].min() > 0.95


def test_silent_nights_show_up(weekly, cfg):
    stealing = (weekly["meter_id"] == THIEF) & (weekly["week_start"] >= WEEKS[-4])
    weekly.loc[stealing, "night_ratio"] = 0.02

    clues = last_week(build_features(weekly, cfg))
    assert clues.loc[THIEF, "night_change"] == pytest.approx(0.1)


def test_summer_is_not_theft(weekly, cfg):
    # EVERY home uses 40% less at the same time = the season, not a thief.
    weekly.loc[weekly["week_start"] >= WEEKS[-4], "kwh_total"] = 30.0
    clues = last_week(build_features(weekly, cfg))
    assert clues["usage_change"].to_numpy() == pytest.approx(1.0)


def test_no_leakage_from_the_future(weekly, cfg):
    before = build_features(weekly, cfg)
    weekly.loc[weekly["week_start"] == WEEKS[-1], ["kwh_total", "kwh_std", "night_ratio"]] = 999.0
    after = build_features(weekly, cfg)

    def older_weeks(df):
        return df[df["week_start"] < WEEKS[-1]].reset_index(drop=True)

    pd.testing.assert_frame_equal(older_weeks(before), older_weeks(after))


def test_homes_do_not_mix(weekly, cfg):
    # Each home needs 4 "before" weeks + 4 "now" weeks, so its first clue is in week 8.
    # If one home borrowed weeks from the home above it, its clues would start earlier.
    first = build_features(weekly, cfg).groupby("meter_id")["week_start"].min()
    assert len(first) == 20
    assert (first == WEEKS[7]).all()


def test_weeks_with_big_gaps_are_skipped(weekly, cfg):
    weekly.loc[weekly["week_start"] == WEEKS[-1], "n_hours"] = cfg.min_hours_per_week - 1
    assert build_features(weekly, cfg)["week_start"].max() == WEEKS[-2]


def test_empty_home_is_dropped_not_crashed(weekly, cfg):
    weekly.loc[weekly["meter_id"] == THIEF, "kwh_total"] = 0.0  # gives 0 / 0
    clues = build_features(weekly, cfg)
    assert THIEF not in set(clues["meter_id"])
    assert clues[FEATURES].notna().all().all()
