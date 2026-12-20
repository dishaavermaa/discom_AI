"""
registry.py: which model version is the "champion" (the one everybody uses)?

Every training run saves a NEW version: 1, 2, 3 ... The word "champion" is a
label (an ALIAS) that points to exactly one of them. The app always asks for
"the champion", so switching models means moving the label, not changing code.
"""

from __future__ import annotations

import logging

import mlflow
from lightgbm import LGBMRegressor
from mlflow import MlflowClient

logger = logging.getLogger(__name__)


def load_champion(client: MlflowClient, name: str, alias: str) -> LGBMRegressor | None:
    """The model in use today, or None if there isn't one yet (the first run)."""
    found = client.search_registered_models(filter_string=f"name = '{name}'")
    if not found or alias not in found[0].aliases:
        return None
    # "models:/name@alias" = MLflow's address for a model that has this label.
    return mlflow.lightgbm.load_model(f"models:/{name}@{alias}")


def promote_if_better(
    client: MlflowClient, name: str, alias: str, version: str, new_wape: float, wape_to_beat: float
) -> bool:
    """Move the champion label to the new version, but only if its error is lower."""
    # NOTE: strictly "<". On a tie we keep the old model: it is already proven,
    # and changing a live model always carries some risk.
    # (nan < anything is False, so a broken score can never win.)
    if not new_wape < wape_to_beat:
        logger.info("version %s NOT promoted: %.4f vs %.4f", version, new_wape, wape_to_beat)
        return False
    client.set_registered_model_alias(name, alias, version)
    logger.info("version %s is the new %s: %.4f vs %.4f", version, alias, new_wape, wape_to_beat)
    return True
