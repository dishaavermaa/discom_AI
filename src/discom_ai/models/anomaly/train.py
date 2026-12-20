"""
train.py: two models try to catch the thieves. Which one is better?

Run it (MLflow must be running: make up):
    uv run python -m discom_ai.models.anomaly.train

    Isolation Forest   never sees the answers, looks for STRANGE homes
    XGBoost            learns from example thieves

Both give every home a suspicion score. We take the top 1% and count the real thieves.
"""

from __future__ import annotations

import logging

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from discom_ai.config import Settings, TheftConfig, get_settings
from discom_ai.features.meter_features import FEATURES, add_labels, build_features, load_tables
from discom_ai.models.registry import champion_metric, promote_if_better

logger = logging.getLogger(__name__)


def precision_at_top(df: pd.DataFrame, scores: pd.Series, fraction: float) -> float:
    """Of the most suspicious homes in the latest week, how many are real thieves?"""
    # NOTE: inspectors can only visit a few homes, so only the TOP of the list
    # matters. Accuracy is useless here: saying "honest" to everyone scores about 97%.
    latest = df["week_start"] == df["week_start"].max()
    n_visits = max(1, round(latest.sum() * fraction))
    top = scores[latest].nlargest(n_visits).index
    return float(df.loc[top, "is_theft"].mean())


def rupees_per_10k_meters(precision: float, cfg: TheftConfig) -> float:
    """Money saved per month if we inspect the top 1% of 10,000 homes."""
    thieves_caught = 10_000 * cfg.top_k_fraction * precision
    return thieves_caught * cfg.stolen_kwh_per_month * cfg.tariff_inr_per_kwh


def train_xgboost(df: pd.DataFrame, settings: Settings) -> XGBClassifier:
    """Learn from homes where we know the answer."""
    # NOTE: only about 2% of the rows are theft, so the model could ignore them.
    # This makes each theft row count about 40 times more than an honest one.
    n_theft = df["is_theft"].sum()
    weight = (len(df) - n_theft) / n_theft
    model = XGBClassifier(
        **settings.theft.xgboost.model_dump(),
        scale_pos_weight=weight,
        random_state=settings.project.random_seed,
    )
    return model.fit(df[FEATURES], df["is_theft"])


def score_unseen_homes(df: pd.DataFrame, settings: Settings) -> pd.Series:
    """Score every home with a model that has NEVER seen that home."""
    # NOTE: split by HOME, not by date. One thief has many weeks. With a date split
    # the same thieves are in train and test, so the model could just remember them.
    # stratified = every group of homes gets its fair share of thieves.
    is_thief_home = df.groupby("meter_id")["is_theft"].transform("max")
    folds = StratifiedGroupKFold(
        settings.theft.cv_folds, shuffle=True, random_state=settings.project.random_seed
    )
    scores = pd.Series(0.0, index=df.index)
    for train_rows, test_rows in folds.split(df, is_thief_home, groups=df["meter_id"]):
        model = train_xgboost(df.iloc[train_rows], settings)
        # predict_proba gives two columns: [chance honest, chance thief]. We want the 2nd.
        scores.iloc[test_rows] = model.predict_proba(df.iloc[test_rows][FEATURES])[:, 1]
    return scores


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    cfg = settings.theft

    # 1. DATA: the 5 clues + the answers.
    weekly, labels = load_tables(settings)
    df = add_labels(build_features(weekly, cfg), labels)

    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    mlflow.set_experiment(settings.mlflow.experiments["theft"])

    # 2. ISOLATION FOREST: we give it the clues only, never is_theft.
    with mlflow.start_run(run_name="isolation_forest"):
        forest = IsolationForest(
            **cfg.isolation_forest.model_dump(), random_state=settings.project.random_seed
        ).fit(df[FEATURES])
        # score_samples: LOW = strange. The minus flips it, so HIGH = suspicious.
        forest_scores = pd.Series(-forest.score_samples(df[FEATURES]), index=df.index)
        forest_precision = precision_at_top(df, forest_scores, cfg.top_k_fraction)

        mlflow.log_params(cfg.isolation_forest.model_dump())
        mlflow.log_metric("precision_at_top", forest_precision)
        mlflow.log_metric("rupees_per_10k", rupees_per_10k_meters(forest_precision, cfg))
        signature = infer_signature(df[FEATURES], forest_scores)
        mlflow.sklearn.log_model(forest, name="model", signature=signature)

    # 3. XGBOOST: test it on unseen homes, then train the final model on ALL homes.
    with mlflow.start_run(run_name="xgboost"):
        scores = score_unseen_homes(df, settings)
        precision = precision_at_top(df, scores, cfg.top_k_fraction)
        model = train_xgboost(df, settings)
        importance = pd.Series(model.feature_importances_, index=FEATURES)

        mlflow.log_params(cfg.xgboost.model_dump())
        mlflow.log_metric("precision_at_top", precision)
        mlflow.log_metric("rupees_per_10k", rupees_per_10k_meters(precision, cfg))
        mlflow.log_dict(importance.astype(float).to_dict(), "feature_importance.json")
        saved = mlflow.xgboost.log_model(
            model,
            name="model",
            signature=infer_signature(df[FEATURES], scores),
            registered_model_name=cfg.registered_name,
        )

    logger.info("isolation forest: %.0f%% of the top 1%% are thieves", forest_precision * 100)
    logger.info("xgboost:          %.0f%% of the top 1%% are thieves", precision * 100)
    logger.info(
        "saved per 10k homes: Rs %s a month", f"{rupees_per_10k_meters(precision, cfg):,.0f}"
    )
    logger.info(
        "most useful clues:\n%s", importance.sort_values(ascending=False).round(2).to_string()
    )

    # 4. CHAMPION: be better than Isolation Forest AND the model in use today.
    # NOTE: promote_if_better wants an ERROR (lower = better), so we give it the share
    # of wasted visits. On Day 5 we scored the old champion again. Here we can't: it was
    # trained on all these homes, so it knows the answers. We use its saved test score.
    client = mlflow.MlflowClient()
    alias = settings.mlflow.champion_alias
    best_so_far = forest_precision
    champion_precision = champion_metric(client, cfg.registered_name, alias, "precision_at_top")
    if champion_precision is not None:
        best_so_far = max(forest_precision, champion_precision)
    version = str(saved.registered_model_version)
    promote_if_better(client, cfg.registered_name, alias, version, 1 - precision, 1 - best_so_far)


if __name__ == "__main__":
    main()
