from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from discom_ai.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_settings


@pytest.fixture
def base_config() -> dict:
    with open(DEFAULT_CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_yaml(folder: Path, data: dict) -> Path:
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_real_config_loads():
    settings = load_settings()
    assert settings.project.name == "discom-ai"
    assert settings.spark.shuffle_partitions > 0


def test_paths_are_absolute_and_inside_project():
    settings = load_settings()
    assert settings.paths.bronze.is_absolute()
    # is_relative_to = "is this path inside that folder?"
    assert settings.paths.bronze.is_relative_to(PROJECT_ROOT)


def test_typo_key_is_rejected(tmp_path, base_config):
    base_config["data"]["n_houshold"] = 500  # typo on purpose
    with pytest.raises(ValidationError, match="n_houshold"):
        load_settings(write_yaml(tmp_path, base_config))


def test_cut_min_must_be_below_cut_max(tmp_path, base_config):
    base_config["theft"]["cut_min"] = 0.9  # bigger than cut_max (0.8)
    with pytest.raises(ValidationError, match="cut_min"):
        load_settings(write_yaml(tmp_path, base_config))


def test_negative_test_weeks_is_rejected(tmp_path, base_config):
    base_config["forecast"]["test_weeks"] = -4
    with pytest.raises(ValidationError):
        load_settings(write_yaml(tmp_path, base_config))


def test_env_var_overrides_mlflow_uri(monkeypatch):
    # Pretend we're on the Azure VM where MLflow has a different address.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    settings = load_settings()
    assert settings.mlflow.tracking_uri == "http://mlflow:5000"


def test_secrets_are_hidden_when_printed(monkeypatch):
    monkeypatch.setenv("POSTGRES_URL", "postgresql://user:supersecret@db:5432/discom")
    settings = load_settings()

    # NOTE: printing/logging the settings must NOT reveal the password...
    assert "supersecret" not in str(settings.secrets)
    # ...but the code can still get the real value when it needs it.
    assert "supersecret" in settings.secrets.postgres_url.get_secret_value()


def test_theft_start_window_must_be_ordered(tmp_path, base_config):
    base_config["theft"]["start_min_frac"] = 0.8  # after start_max_frac (0.7)
    with pytest.raises(ValidationError, match="start_min_frac"):
        load_settings(write_yaml(tmp_path, base_config))


def test_unknown_theft_pattern_is_rejected(tmp_path, base_config):
    base_config["theft"]["patterns"] = ["cut", "nigth_zero"]  # typo on purpose
    with pytest.raises(ValidationError, match="nigth_zero"):
        load_settings(write_yaml(tmp_path, base_config))


def test_feeder_count_is_calculated():
    settings = load_settings()
    assert settings.hierarchy.n_feeders == 20  # 5 zones x 4 feeders


def test_analysis_window_must_be_ordered(tmp_path, base_config):
    base_config["data"]["analysis_start"] = "2015-01-01"  # after analysis_end
    with pytest.raises(ValidationError, match="analysis_start"):
        load_settings(write_yaml(tmp_path, base_config))


def test_lag_shorter_than_horizon_is_rejected(tmp_path, base_config):
    # LEAKAGE GUARD: forecasting 168h ahead, a 24h lag would use the future.
    base_config["forecast"]["lags_hours"] = [24, 168]
    with pytest.raises(ValidationError, match="leakage"):
        load_settings(write_yaml(tmp_path, base_config))
