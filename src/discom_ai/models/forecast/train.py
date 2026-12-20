from __future__ import annotations

import logging

import lightgbm as lgb
import mlflow
import pandas as pd
from matplotlib.figure import Figure
from mlflow.models import infer_signature

from discom_ai.config import Settings, get_settings
from discom_ai.features.forecast_features import (
    TARGET,
    build_features,
    feature_columns,
    load_tables,
)
from discom_ai.models.forecast.baseline import predict_baseline, time_split, wape
from discom_ai.models.registry import load_champion, promote_if_better

logger = logging.getLogger(__name__)


def train_model(train: pd.DataFrame, settings: Settings) -> lgb.LGBMRegressor:
    cfg = settings.forecast
    features = feature_columns(cfg)
    fit, valid = time_split(train, cfg.valid_weeks)
    params = cfg.lightgbm.model_dump()
    stop_after = params.pop("early_stopping_rounds")
    model = lgb.LGBMRegressor(**params, random_state=settings.project.random_seed, verbose=-1)
    model.fit(
        fit[features],  # the clues
        fit[TARGET],  # the right answers
        eval_X=valid[features],
        eval_y=valid[TARGET],
        eval_metric="mae",  # average size of a mistake, in kWh
        callbacks=[lgb.early_stopping(stop_after, verbose=False)],
    )
    return model


def plot_forecast(test: pd.DataFrame, predicted: pd.Series, feeder_id: str) -> Figure:
    """Draw the real load and our forecast for one feeder."""
    rows = test["feeder_id"] == feeder_id
    fig = Figure(figsize=(12, 4))
    ax = fig.subplots()
    ax.plot(test.loc[rows, "hour_ts"], test.loc[rows, TARGET], label="actual")
    ax.plot(test.loc[rows, "hour_ts"], predicted[rows], label="forecast")
    ax.set(title=f"Feeder {feeder_id}: actual vs forecast", ylabel="kWh per hour")
    ax.legend()
    return fig


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    cfg = settings.forecast
    features = feature_columns(cfg)

    # 1. DATA: the same steps as baseline.py, so the comparison is fair.
    feeder, holidays = load_tables(settings)
    df = build_features(feeder, holidays, settings)
    train, test = time_split(df, cfg.test_weeks)

    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    mlflow.set_experiment(settings.mlflow.experiments["forecast"])

    # 2. BASELINE: save its score too, so both show up side by side in MLflow.
    baseline_wape = wape(test[TARGET], predict_baseline(test))
    with mlflow.start_run(run_name="baseline"):
        mlflow.log_metric("test_wape", baseline_wape)

    # 3. LIGHTGBM: train, score, and save the settings, plot and model.
    with mlflow.start_run(run_name="lightgbm"):
        model = train_model(train, settings)
        predicted = pd.Series(model.predict(test[features]), index=test.index)
        model_wape = wape(test[TARGET], predicted)

        mlflow.log_params(cfg.lightgbm.model_dump())
        mlflow.log_param("features", features)
        mlflow.log_metric("test_wape", model_wape)
        mlflow.log_metric("n_trees", model.best_iteration_)
        first_feeder = test["feeder_id"].iloc[0]
        mlflow.log_figure(plot_forecast(test, predicted, first_feeder), "forecast.png")
        saved = mlflow.lightgbm.log_model(
            model,
            name="model",
            signature=infer_signature(test[features], predicted),  # which columns go in and out
            registered_model_name=cfg.registered_name,
        )
    logger.info("baseline WAPE: %.2f%%", baseline_wape * 100)
    logger.info("lightgbm WAPE: %.2f%% (%s trees)", model_wape * 100, model.best_iteration_)

    # 4. CHAMPION: the new model must beat the baseline AND the model in use today.
    # NOTE: we score the old champion again on TODAY's test weeks. Comparing with
    # its old saved score would be unfair: those were different weeks.
    client = mlflow.MlflowClient()
    alias = settings.mlflow.champion_alias
    wape_to_beat = baseline_wape
    champion = load_champion(client, cfg.registered_name, alias)
    if champion is not None:
        old_predicted = champion.predict(test[champion.feature_name_])
        wape_to_beat = min(baseline_wape, wape(test[TARGET], old_predicted))
    promote_if_better(
        client,
        cfg.registered_name,
        alias,
        str(saved.registered_model_version),
        model_wape,
        wape_to_beat,
    )


if __name__ == "__main__":
    main()
