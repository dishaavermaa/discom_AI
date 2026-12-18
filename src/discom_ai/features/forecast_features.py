from __future__ import annotations

import logging

import duckdb
import pandas as pd

from discom_ai.config import ForecastConfig, Settings, get_settings

logger = logging.getLogger(__name__)

TARGET = "load_kwh"


def load_tables(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    with duckdb.connect(str(settings.paths.duckdb_file), read_only=True) as con:
        feeder = con.execute(
            "SELECT feeder_id, hour_ts, load_kwh, temperature_c FROM feeder_hourly"
        ).df()
        holidays = con.execute("SELECT holiday_date FROM bank_holidays").df()
    return feeder, holidays


def add_load_features(df: pd.DataFrame, cfg: ForecastConfig) -> pd.DataFrame:
    df = df.sort_values(["feeder_id", "hour_ts"]).reset_index(drop=True)
    load = df.groupby("feeder_id")[TARGET]
    for lag in cfg.lags_hours:
        df[f"lag_{lag}"] = load.shift(lag)
    known_load = load.shift(cfg.horizon_hours)
    for hours in cfg.rolling_hours:
        rolling = known_load.groupby(df["feeder_id"]).rolling(hours).mean()
        df[f"roll_mean_{hours}"] = rolling.reset_index(level=0, drop=True)
    return df


def add_calendar_features(df: pd.DataFrame, holidays: pd.DataFrame, timezone: str) -> pd.DataFrame:
    df = df.copy()
    local = df["hour_ts"].dt.tz_localize("UTC").dt.tz_convert(timezone)
    df["hour"] = local.dt.hour
    df["weekday"] = local.dt.dayofweek
    df["month"] = local.dt.month
    holiday_dates = set(pd.to_datetime(holidays["holiday_date"]).dt.date)
    df["is_holiday"] = local.dt.date.isin(holiday_dates).astype(int)
    return df


def feature_columns(cfg: ForecastConfig) -> list[str]:
    lags = [f"lag_{lag}" for lag in cfg.lags_hours]
    rolls = [f"roll_mean_{hours}" for hours in cfg.rolling_hours]
    return [*lags, *rolls, "hour", "weekday", "month", "is_holiday", "temperature_c"]


def build_features(
    feeder: pd.DataFrame, holidays: pd.DataFrame, settings: Settings
) -> pd.DataFrame:
    df = add_load_features(feeder, settings.forecast)
    df = add_calendar_features(df, holidays, settings.data.timezone)
    df["temperature_c"] = df.groupby("feeder_id")["temperature_c"].ffill()
    return df.dropna(subset=feature_columns(settings.forecast)).reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    feeder, holidays = load_tables(settings)
    df = build_features(feeder, holidays, settings)
    logger.info("rows: %s -> %s", f"{len(feeder):,}", f"{len(df):,}")
    logger.info("features: %s", feature_columns(settings.forecast))


if __name__ == "__main__":
    main()
