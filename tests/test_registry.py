"""
test_registry.py: does the champion label move ONLY when it should?

These tests use a real MLflow registry, but a throwaway one: a small SQLite file
in a temporary folder. So they never touch the real MLflow, and need no Docker.
"""

from __future__ import annotations

import pytest
from mlflow import MlflowClient

from discom_ai.models.registry import load_champion, promote_if_better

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
    assert promote_if_better(client, NAME, ALIAS, "2", new_wape=0.10, wape_to_beat=0.13)
    assert champion_version(client) == "2"


# Worse, exactly equal, and broken (nan = "not a number") must all be refused.
@pytest.mark.parametrize("new_wape", [0.15, 0.13, float("nan")])
def test_model_that_is_not_better_is_refused(client, new_wape):
    assert not promote_if_better(client, NAME, ALIAS, "2", new_wape=new_wape, wape_to_beat=0.13)
    assert champion_version(client) == "1"


def test_no_champion_on_the_first_run(client):
    assert load_champion(client, "never-trained", ALIAS) is None


def test_no_champion_when_the_label_is_missing(client):
    client.delete_registered_model_alias(NAME, ALIAS)
    assert load_champion(client, NAME, ALIAS) is None
