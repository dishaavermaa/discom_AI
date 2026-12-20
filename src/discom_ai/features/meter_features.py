"""
meter_features.py: 5 clues that help us spot a thief.

Run it:
    uv run python -m discom_ai.features.meter_features

The big idea: compare every home with ITSELF. "Uses 10 kWh a week" proves nothing,
it may be a small flat. "Used to take 50 and now takes 10" is suspicious.

    usage_change      usage now / usage before     0.4 = fell by 60%
    night_ratio_now   share of usage at night      near 0 = silent nights
    night_change      night share now / before     0.1 = nights went quiet
    variation_change  ups and downs now / before   far from 1 = habits changed
    usage_vs_feeder   usage now / neighbours       0.2 = far below the neighbours
"""

from __future__ import annotations

import logging

import duckdb
import pandas as pd

from discom_ai.config import Settings, TheftConfig, get_settings

logger = logging.getLogger(__name__)

FEATURES = [
    "usage_change",
    "night_ratio_now",
    "night_change",
    "variation_change",
    "usage_vs_feeder",
]


def load_tables(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the weekly table and the answer key (who the thieves are)."""
    with duckdb.connect(str(settings.paths.duckdb_file), read_only=True) as con:
        weekly = con.execute("SELECT * FROM meter_weekly").df()
        labels = con.execute("SELECT meter_id, theft_start_ts FROM theft_labels").df()
    return weekly, labels


def average_now(df: pd.DataFrame, column: str, cfg: TheftConfig) -> pd.Series:
    """Average of the last 4 weeks, for each meter. One odd week can't fool us."""
    rolling = df.groupby("meter_id")[column].rolling(cfg.recent_weeks).mean()
    return rolling.reset_index(level=0, drop=True)


def average_before(df: pd.DataFrame, column: str, cfg: TheftConfig) -> pd.Series:
    """Average of ALL the weeks before those 4, for each meter = its normal."""
    # NOTE: shift first, so "before" and "now" never share a week. If they did,
    # a sudden drop would pull the normal down too, and partly hide itself.
    older = df.groupby("meter_id")[column].shift(cfg.recent_weeks)
    # expanding = from the first week up to here (the window keeps growing).
    growing = older.groupby(df["meter_id"]).expanding(cfg.min_past_weeks).mean()
    return growing.reset_index(level=0, drop=True)


def build_features(weekly: pd.DataFrame, cfg: TheftConfig) -> pd.DataFrame:
    """Weekly table in -> the same weeks with the 5 clues added."""
    df = weekly[weekly["n_hours"] >= cfg.min_hours_per_week]
    df = df.sort_values(["meter_id", "week_start"]).reset_index(drop=True)

    # NOTE: everybody uses less in summer, and that is not theft. Dividing by the
    # neighbours' average in the SAME week removes the season.
    neighbours = df.groupby(["feeder_id", "week_start"])["kwh_total"].transform("mean")
    df["vs_feeder"] = df["kwh_total"] / neighbours
    df["variation"] = df["kwh_std"] / (df["kwh_total"] / df["n_hours"])

    df["usage_vs_feeder"] = average_now(df, "vs_feeder", cfg)
    df["night_ratio_now"] = average_now(df, "night_ratio", cfg)
    df["usage_change"] = df["usage_vs_feeder"] / average_before(df, "vs_feeder", cfg)
    df["night_change"] = df["night_ratio_now"] / average_before(df, "night_ratio", cfg)
    df["variation_change"] = average_now(df, "variation", cfg) / average_before(
        df, "variation", cfg
    )

    # 0 / 0 (an empty home) gives an empty value or infinity. We can't judge
    # those weeks, so we drop them.
    df = df.replace([float("inf")], float("nan")).dropna(subset=FEATURES)
    return df[["meter_id", "feeder_id", "week_start", *FEATURES]].reset_index(drop=True)


def add_labels(features: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Add the answer: is_theft = 1 for a thief's weeks AFTER the theft started."""
    # NOTE: a separate function on purpose. In real life there is no answer key, so
    # scoring new data must work without this step.
    df = features.merge(labels, on="meter_id", how="left")
    # For honest homes theft_start_ts is empty, and "date >= empty" is False.
    df["is_theft"] = (df["week_start"] >= df["theft_start_ts"]).astype(int)
    return df.drop(columns="theft_start_ts")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    weekly, labels = load_tables(settings)
    df = add_labels(build_features(weekly, settings.theft), labels)

    logger.info("rows: %s -> %s", f"{len(weekly):,}", f"{len(df):,}")
    logger.info("theft weeks: %.1f%%", df["is_theft"].mean() * 100)
    typical = df.groupby("is_theft")[FEATURES].median().round(2)
    logger.info("typical home, honest (0) vs thief (1):\n%s", typical.T.to_string())


if __name__ == "__main__":
    main()
