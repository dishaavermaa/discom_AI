"""
test_forecast_model.py: tests for train.py and predict.py, on a small fake feeder.

The fake load has a clear daily pattern and depends on temperature. The baseline
can't see temperature, so a model that really learns must beat it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from discom_ai.config import load_settings
from discom_ai.features.forecast_features import TARGET, build_features, feature_columns
from discom_ai.models.forecast.baseline import predict_baseline, time_split, wape
from discom_ai.models.forecast.predict import add_future_hours
from discom_ai.models.forecast.train import train_model

HORIZON = 168
NO_HOLIDAYS = pd.DataFrame({"holiday_date": pd.to_datetime([])})


@pytest.fixture(scope="module")
def settings():
    return load_settings()


@pytest.fixture(scope="module")
def feeder() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    hours = pd.date_range("2013-01-01", periods=24 * 7 * 20, freq="h")  # 20 weeks
    tables = []
    for feeder_id in ["F01", "F02"]:
        # One random temperature per day, repeated for its 24 hours.
        temperature = np.repeat(rng.uniform(0, 20, len(hours) // 24), 24)
        load = 30 + 10 * np.sin(2 * np.pi * hours.hour / 24) - 0.8 * temperature
        tables.append(
            pd.DataFrame(
                {
                    "feeder_id": feeder_id,
                    "hour_ts": hours,
                    TARGET: load,
                    "temperature_c": temperature,
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


# --- train.py ----------------------------------------------------------------
def test_model_beats_the_baseline(feeder, settings):
    df = build_features(feeder, NO_HOLIDAYS, settings)
    train, test = time_split(df, settings.forecast.test_weeks)
    model = train_model(train, settings)

    predicted = model.predict(test[feature_columns(settings.forecast)])
    assert wape(test[TARGET], predicted) < 0.5 * wape(test[TARGET], predict_baseline(test))


def test_model_is_given_only_the_allowed_features(feeder, settings):
    model = train_model(build_features(feeder, NO_HOLIDAYS, settings), settings)
    assert model.feature_name_ == feature_columns(settings.forecast)


# --- predict.py --------------------------------------------------------------
def test_future_is_exactly_the_next_week(feeder):
    last = feeder["hour_ts"].max()
    future = add_future_hours(feeder, HORIZON).query("hour_ts > @last")

    assert len(future) == 2 * HORIZON  # 2 feeders x 168 hours
    assert not future.duplicated(["feeder_id", "hour_ts"]).any()
    assert future["hour_ts"].min() == last + pd.Timedelta(hours=1)  # no gap after the real data
    assert future["hour_ts"].max() == last + pd.Timedelta(hours=HORIZON)
    assert future[TARGET].isna().all()  # we must not invent an answer


def test_future_temperature_comes_from_one_week_earlier(feeder):
    full = add_future_hours(feeder, HORIZON).set_index(["feeder_id", "hour_ts"])["temperature_c"]
    week = pd.Timedelta(hours=HORIZON)
    last = feeder["hour_ts"].max()
    for feeder_id in ["F01", "F02"]:
        assert full[feeder_id, last + week] == full[feeder_id, last]


def test_every_future_hour_has_all_its_clues(feeder, settings):
    last = feeder["hour_ts"].max()
    df = build_features(add_future_hours(feeder, HORIZON), NO_HOLIDAYS, settings)
    # build_features drops rows with a missing clue, so a full count = nothing missing.
    assert (df["hour_ts"] > last).sum() == 2 * HORIZON
