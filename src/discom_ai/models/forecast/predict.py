"""
predict.py: use the champion model to forecast the NEXT 7 days for every feeder.

Run it (MLflow must be up, and train.py must have run once):
    uv run python -m discom_ai.models.forecast.predict

    1. Add 168 empty future hours to the end of the table.
    2. Build the same clues as in training (all load clues are a week old, so we have them).
    3. Ask the champion for its forecast.
    4. Save the result in DuckDB, where the API and the agent can read it.
"""

from __future__ import annotations

import logging

import duckdb
import mlflow
import pandas as pd

from discom_ai.config import get_settings
from discom_ai.features.forecast_features import TARGET, build_features, load_tables
from discom_ai.models.registry import load_champion

logger = logging.getLogger(__name__)

FORECAST_TABLE = "load_forecast"


def add_future_hours(feeder: pd.DataFrame, horizon_hours: int) -> pd.DataFrame:
    """Add one empty row per feeder for each of the next hours."""
    last = feeder["hour_ts"].max()
    hours = pd.date_range(last + pd.Timedelta(hours=1), periods=horizon_hours, freq="h")
    feeder_ids = pd.DataFrame({"feeder_id": sorted(feeder["feeder_id"].unique())})
    future = feeder_ids.merge(pd.DataFrame({"hour_ts": hours}), how="cross")  # every pair

    # NOTE: we don't know next week's weather, so we reuse the temperature from the
    # same hour one week earlier. Tested on the 4 test weeks, this raises WAPE from
    # 10.34% to 10.62%. A real system would plug in a weather forecast here.
    last_week = feeder[["feeder_id", "hour_ts", "temperature_c"]].copy()
    last_week["hour_ts"] += pd.Timedelta(hours=horizon_hours)
    future = future.merge(last_week, on=["feeder_id", "hour_ts"], how="left")

    future[TARGET] = float("nan")  # the answer doesn't exist yet
    return pd.concat([feeder, future], ignore_index=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    cfg, alias = settings.forecast, settings.mlflow.champion_alias

    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    client = mlflow.MlflowClient()
    model = load_champion(client, cfg.registered_name, alias)
    if model is None:
        raise RuntimeError("No champion model yet. Run discom_ai.models.forecast.train first.")
    version = client.get_model_version_by_alias(cfg.registered_name, alias).version

    # NOTE: the same build_features() as in training. If prediction had its own copy
    # of this code, the two could slowly drift apart ("training-serving skew").
    feeder, holidays = load_tables(settings)
    df = build_features(add_future_hours(feeder, cfg.horizon_hours), holidays, settings)
    future = df[df["hour_ts"] > feeder["hour_ts"].max()]

    forecast = future[["feeder_id", "hour_ts"]].copy()
    forecast["forecast_kwh"] = model.predict(future[model.feature_name_]).round(3)
    forecast["model_version"] = str(version)  # so we always know which model said this

    with duckdb.connect(str(settings.paths.duckdb_file)) as con:
        con.execute(f"CREATE OR REPLACE TABLE {FORECAST_TABLE} AS SELECT * FROM forecast")

    logger.info("%s rows saved to %s (model v%s)", f"{len(forecast):,}", FORECAST_TABLE, version)
    logger.info("from %s to %s (UTC)", forecast["hour_ts"].min(), forecast["hour_ts"].max())


if __name__ == "__main__":
    main()
