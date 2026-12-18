from __future__ import annotations

import logging

import pandas as pd

from discom_ai.config import get_settings
from discom_ai.features.forecast_features import TARGET, build_features, load_tables

logger = logging.getLogger(__name__)


def time_split(df: pd.DataFrame, test_weeks: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = df["hour_ts"].max() - pd.Timedelta(weeks=test_weeks)
    train = df[df["hour_ts"] <= cutoff]
    test = df[df["hour_ts"] > cutoff]
    return train, test


def wape(actual: pd.Series, predicted: pd.Series) -> float:
    """Total error / total load. 0.10 = we are wrong by 10% of the energy."""
    # NOTE: why not MAPE? MAPE divides by each hour's load, so quiet
    # hours (tiny load) blow up the score. WAPE divides once, by the total.
    total = actual.abs().sum()
    if total == 0:
        raise ValueError("WAPE is undefined when the total load is zero")
    return float((actual - predicted).abs().sum() / total)


def predict_baseline(df: pd.DataFrame) -> pd.Series:
    """The forecast is simply the load at the same hour, one week ago."""
    return df["lag_168"]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    feeder, holidays = load_tables(settings)
    df = build_features(feeder, holidays, settings)

    train, test = time_split(df, settings.forecast.test_weeks)
    logger.info("train: %s rows, ends %s", f"{len(train):,}", train["hour_ts"].max())
    logger.info("test:  %s rows, starts %s", f"{len(test):,}", test["hour_ts"].min())

    score = wape(test[TARGET], predict_baseline(test))
    logger.info("baseline WAPE: %.2f%%", score * 100)


if __name__ == "__main__":
    main()
