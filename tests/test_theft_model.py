"""
test_theft_model.py: tests for anomaly/train.py and anomaly/score.py.

Fake homes: 100 homes, 5 of them thieves with clues that are easy to spot.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from discom_ai.config import load_settings
from discom_ai.features.meter_features import FEATURES
from discom_ai.models.anomaly import train as train_module
from discom_ai.models.anomaly.score import rank_homes
from discom_ai.models.anomaly.train import (
    precision_at_top,
    rupees_per_10k_meters,
    score_unseen_homes,
    train_xgboost,
)

WEEKS = pd.date_range("2013-01-07", periods=10, freq="7D")


@pytest.fixture(scope="module")
def settings():
    return load_settings()


@pytest.fixture(scope="module")
def homes() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n_homes = 100
    df = pd.DataFrame(
        {
            "meter_id": np.repeat([f"M{i:03d}" for i in range(n_homes)], len(WEEKS)),
            "feeder_id": "F01",
            "week_start": np.tile(WEEKS, n_homes),
            "is_theft": np.repeat([1] * 5 + [0] * (n_homes - 5), len(WEEKS)),
        }
    )
    for clue in FEATURES:
        df[clue] = rng.normal(1.0, 0.1, len(df))
    df.loc[df["is_theft"] == 1, "usage_change"] -= 0.7
    return df


# --- train.py ----------------------------------------------------------------
def test_precision_looks_only_at_the_latest_week():
    # Last week's thief must not count: the inspectors go out this week.
    df = pd.DataFrame({"week_start": [WEEKS[0], WEEKS[1]], "is_theft": [1, 0]})
    assert precision_at_top(df, pd.Series([0.9, 0.1]), fraction=1.0) == 0.0


def test_always_visits_at_least_one_home():
    # 1% of 10 homes = 0.1, which rounds to 0 visits. We still want 1.
    df = pd.DataFrame({"week_start": WEEKS[0], "is_theft": [1] + [0] * 9})
    scores = pd.Series([0.9] + [0.1] * 9)
    assert precision_at_top(df, scores, fraction=0.01) == 1.0


def test_money_estimate(settings):
    cfg = settings.theft.model_copy(
        update={"top_k_fraction": 0.01, "stolen_kwh_per_month": 100, "tariff_inr_per_kwh": 7.0}
    )
    # 10,000 homes -> 100 visits -> half are thieves -> 50 x 100 kWh x Rs 7
    assert rupees_per_10k_meters(0.5, cfg) == pytest.approx(35_000)


def test_finds_thieves_it_has_never_seen(homes, settings):
    scores = score_unseen_homes(homes, settings)
    assert precision_at_top(homes, scores, fraction=0.05) == 1.0


def test_a_home_is_never_in_its_own_lessons(homes, settings, monkeypatch):
    # We swap the real training for a fake one that writes down which homes it saw.
    lessons, exams = [], []

    class FakeModel:
        def predict_proba(self, clues):
            exams.append(set(homes.loc[clues.index, "meter_id"]))
            return np.zeros((len(clues), 2))

    def fake_train(df, settings):
        lessons.append(set(df["meter_id"]))
        return FakeModel()

    monkeypatch.setattr(train_module, "train_xgboost", fake_train)
    score_unseen_homes(homes, settings)

    assert len(exams) == settings.theft.cv_folds
    for lesson, exam in zip(lessons, exams, strict=True):
        assert not lesson & exam  # & = homes that are in both
    assert set.union(*exams) == set(homes["meter_id"])  # nobody skipped the exam


def test_model_never_sees_the_answer_or_the_home_id(homes, settings):
    model = train_xgboost(homes, settings)
    assert list(model.feature_names_in_) == FEATURES


# --- score.py ----------------------------------------------------------------
def test_visit_list(homes, settings):
    model = train_xgboost(homes, settings)
    # Real life has no answer column, so the list must work without it.
    risk = rank_homes(homes.drop(columns="is_theft"), model, fraction=0.05)

    assert len(risk) == 100  # one row per home
    assert (risk["week_start"] == WEEKS[-1]).all()
    assert risk["risk_rank"].tolist() == list(range(1, 101))
    assert risk["risk_score"].is_monotonic_decreasing
    assert set(risk.loc[risk["inspect"], "meter_id"]) == {f"M{i:03d}" for i in range(5)}


def test_visit_list_is_the_same_every_time(homes, settings):
    model = train_xgboost(homes, settings)
    shuffled = homes.sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(rank_homes(homes, model, 0.05), rank_homes(shuffled, model, 0.05))
