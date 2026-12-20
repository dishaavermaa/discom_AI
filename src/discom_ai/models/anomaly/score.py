"""
score.py: use the champion model to make the inspectors' visit list.

Run it (MLflow must be up, and train.py must have run once):
    uv run python -m discom_ai.models.anomaly.score

    1. Build the 5 clues for every home, and keep only the latest week.
    2. Ask the champion for a risk score from 0 to 1.
    3. Rank the homes and mark the top 1% for a visit.
    4. Save the list in DuckDB, where the API and the agent can read it.
"""

from __future__ import annotations

import logging

import duckdb
import mlflow
import pandas as pd
from xgboost import XGBClassifier

from discom_ai.config import get_settings
from discom_ai.features.meter_features import FEATURES, build_features, load_tables
from discom_ai.models.registry import load_champion

logger = logging.getLogger(__name__)

RISK_TABLE = "meter_risk"


def rank_homes(features: pd.DataFrame, model: XGBClassifier, fraction: float) -> pd.DataFrame:
    """One row per home for the latest week, most suspicious first."""
    latest = features[features["week_start"] == features["week_start"].max()].copy()
    # NOTE: this score is good for RANKING, but 0.9 does not mean "90% sure". We made
    # theft rows count about 40 times more in training, and that pushes scores up.
    latest["risk_score"] = model.predict_proba(latest[FEATURES])[:, 1]
    # meter_id breaks ties, so running it twice gives exactly the same list.
    latest = latest.sort_values(["risk_score", "meter_id"], ascending=[False, True])
    latest["risk_rank"] = range(1, len(latest) + 1)
    latest["inspect"] = latest["risk_rank"] <= max(1, round(len(latest) * fraction))
    # We keep the 5 clues too, so an inspector can see WHY a home is on the list.
    columns = ["risk_rank", "meter_id", "feeder_id", "week_start", "risk_score", "inspect"]
    return latest[[*columns, *FEATURES]].reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    cfg, alias = settings.theft, settings.mlflow.champion_alias

    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    client = mlflow.MlflowClient()
    model = load_champion(client, cfg.registered_name, alias, mlflow.xgboost.load_model)
    if model is None:
        raise RuntimeError("No champion model yet. Run discom_ai.models.anomaly.train first.")
    version = client.get_model_version_by_alias(cfg.registered_name, alias).version

    # NOTE: no add_labels() here. In real life nobody hands us the answers.
    # Don't measure the model on this list: the champion trained on these homes.
    # The fair score is the one train.py prints.
    weekly, _ = load_tables(settings)
    risk = rank_homes(build_features(weekly, cfg), model, cfg.top_k_fraction)
    risk["model_version"] = str(version)

    with duckdb.connect(str(settings.paths.duckdb_file)) as con:
        con.execute(f"CREATE OR REPLACE TABLE {RISK_TABLE} AS SELECT * FROM risk")

    logger.info("%s homes saved to %s (model v%s)", f"{len(risk):,}", RISK_TABLE, version)
    columns = ["risk_rank", "meter_id", "risk_score", "usage_change", "night_change"]
    visits = risk.loc[risk["inspect"], columns]
    logger.info("homes to visit first:\n%s", visits.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
