"""
test_registry.py: does the champion label move ONLY when it should?

These tests use a real MLflow registry, but a throwaway one: a small SQLite file
in a temporary folder. So they never touch the real MLflow, and need no Docker.
"""

from __future__ import annotations

import pytest
from mlflow import MlflowClient

from discom_ai.models.registry import champion_metric, load_champion, promote_if_better

NAME = "test-model"
ALIAS = "champion"


@pytest.fixture
def client(tmp_path) -> MlflowClient:
    """A registry with one model, versions 1 and 2. Version 1 is the champion."""
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/mlflow.db")
    client.create_registered_model(NAME)
    for _ in range(2):
        client.create_model_version(NAME, source=str(tmp_path))
    client.set_registered_model_alias(NAME, ALIAS, "1")
    return client


def champion_version(client: MlflowClient) -> str:
    return str(client.get_model_version_by_alias(NAME, ALIAS).version)


def test_better_model_is_promoted(client):
    assert promote_if_better(client, NAME, ALIAS, "2", new_error=0.10, error_to_beat=0.13)
    assert champion_version(client) == "2"


# Worse, exactly equal, and broken (nan = "not a number") must all be refused.
@pytest.mark.parametrize("new_error", [0.15, 0.13, float("nan")])
def test_model_that_is_not_better_is_refused(client, new_error):
    assert not promote_if_better(client, NAME, ALIAS, "2", new_error=new_error, error_to_beat=0.13)
    assert champion_version(client) == "1"


def test_no_champion_on_the_first_run(client):
    assert load_champion(client, "never-trained", ALIAS) is None


def test_no_champion_when_the_label_is_missing(client):
    client.delete_registered_model_alias(NAME, ALIAS)
    assert load_champion(client, NAME, ALIAS) is None


def test_champion_metric_reads_the_score_of_the_champion_not_the_newest(client, tmp_path):
    experiment = client.create_experiment("e")
    for score in (0.5, 0.9):  # versions 3 and 4
        run = client.create_run(experiment)
        client.log_metric(run.info.run_id, "precision", score)
        client.create_model_version(NAME, source=str(tmp_path), run_id=run.info.run_id)
    client.set_registered_model_alias(NAME, ALIAS, "3")
    assert champion_metric(client, NAME, ALIAS, "precision") == 0.5


def test_champion_metric_is_none_without_a_champion(client):
    assert champion_metric(client, "never-trained", ALIAS, "precision") is None
    client.delete_registered_model_alias(NAME, ALIAS)
    assert champion_metric(client, NAME, ALIAS, "precision") is None
