from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "settings.yaml"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectConfig(StrictModel):
    name: str
    random_seed: int


class PathsConfig(StrictModel):
    raw: Path
    raw_meters: Path
    raw_docs: Path
    bronze: Path
    silver: Path
    gold: Path
    duckdb_file: Path

    @field_validator("*")
    @classmethod
    def make_absolute(cls, value: Path) -> Path:
        return value if value.is_absolute() else PROJECT_ROOT / value


class DataConfig(StrictModel):
    n_households: int = Field(gt=0)
    timezone: str
    # YAML reads 2012-10-01 (no quotes) as a real date; pydantic checks it's valid.
    analysis_start: date
    analysis_end: date  # exclusive

    @model_validator(mode="after")
    def check_window(self) -> DataConfig:
        if self.analysis_start >= self.analysis_end:
            raise ValueError("analysis_start must be before analysis_end")
        return self


class HierarchyConfig(StrictModel):
    """Synthetic utility network: zones -> feeders -> meters."""

    n_zones: int = Field(gt=0)
    feeders_per_zone: int = Field(gt=0)

    @property
    def n_feeders(self) -> int:
        # @property = use it like a field (settings.hierarchy.n_feeders), but it's
        # CALCULATED, so it can never disagree with the two numbers above.
        return self.n_zones * self.feeders_per_zone


class SparkConfig(StrictModel):
    app_name: str
    master: str
    driver_memory: str
    shuffle_partitions: int = Field(gt=0)


class MlflowConfig(StrictModel):
    tracking_uri: str
    experiments: dict[str, str]
    champion_alias: str


class LightGBMConfig(StrictModel):
    n_estimators: int = Field(gt=0)
    learning_rate: float = Field(gt=0, le=1)
    num_leaves: int = Field(gt=1)
    min_child_samples: int = Field(gt=0)
    early_stopping_rounds: int = Field(gt=0)


class ForecastConfig(StrictModel):
    horizon_hours: int = Field(gt=0)
    lags_hours: list[int] = Field(min_length=1)
    rolling_hours: list[int] = Field(min_length=1)
    test_weeks: int = Field(gt=0)
    valid_weeks: int = Field(gt=0)
    registered_name: str
    lightgbm: LightGBMConfig

    @model_validator(mode="after")
    def check_no_leakage(self) -> ForecastConfig:
        # A lag shorter than the horizon would use load that hasn't happened yet.
        if min(self.lags_hours) < self.horizon_hours:
            raise ValueError("every lag in lags_hours must be >= horizon_hours (data leakage)")
        if min(self.rolling_hours) < 1:
            raise ValueError("rolling_hours must be positive")
        return self


# Literal = only these exact strings are allowed. A typo like "nigth_zero" in
# settings.yaml fails at startup instead of silently injecting nothing.
TheftPattern = Literal["cut", "night_zero", "flatline", "bypass"]


class IsolationForestConfig(StrictModel):
    n_estimators: int = Field(gt=0)


class XGBoostConfig(StrictModel):
    n_estimators: int = Field(gt=0)
    max_depth: int = Field(gt=0)
    learning_rate: float = Field(gt=0, le=1)
    subsample: float = Field(gt=0, le=1)
    colsample_bytree: float = Field(gt=0, le=1)
    min_child_weight: float = Field(ge=0)


class TheftConfig(StrictModel):
    inject_fraction: float = Field(gt=0, lt=1)
    patterns: list[TheftPattern] = Field(min_length=1)
    cut_min: float = Field(gt=0, lt=1)
    cut_max: float = Field(gt=0, lt=1)
    night_start_hour: int = Field(ge=0, le=23)
    night_end_hour: int = Field(ge=1, le=24)
    night_factor: float = Field(ge=0, lt=1)
    start_min_frac: float = Field(gt=0, lt=1)
    start_max_frac: float = Field(gt=0, lt=1)
    top_k_fraction: float = Field(gt=0, lt=1)
    recent_weeks: int = Field(gt=0)
    min_past_weeks: int = Field(gt=0)
    min_hours_per_week: int = Field(gt=0, le=168)
    cv_folds: int = Field(ge=2)
    registered_name: str
    tariff_inr_per_kwh: float = Field(gt=0)
    stolen_kwh_per_month: float = Field(gt=0)
    isolation_forest: IsolationForestConfig
    xgboost: XGBoostConfig

    @model_validator(mode="after")
    def check_ranges(self) -> TheftConfig:
        # mode="after" = run AFTER every single field is checked, so we can
        # compare fields with each other.
        if self.cut_min >= self.cut_max:
            raise ValueError("cut_min must be less than cut_max")
        if self.night_start_hour >= self.night_end_hour:
            raise ValueError("night_start_hour must be less than night_end_hour")
        if self.start_min_frac >= self.start_max_frac:
            raise ValueError("start_min_frac must be less than start_max_frac")
        return self


class Secrets(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    postgres_url: SecretStr | None = None
    llm_api_key: SecretStr | None = None

    mlflow_tracking_uri: str | None = None
    cost_cap_inr: float = Field(default=20.0, gt=0)


class Settings(StrictModel):
    project: ProjectConfig
    paths: PathsConfig
    data: DataConfig
    hierarchy: HierarchyConfig
    spark: SparkConfig
    mlflow: MlflowConfig
    forecast: ForecastConfig
    theft: TheftConfig
    secrets: Secrets


def load_settings(config_path: Path = DEFAULT_CONFIG_PATH) -> Settings:
    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    secrets = Secrets()
    settings = Settings(**raw, secrets=secrets)
    if secrets.mlflow_tracking_uri:
        settings.mlflow.tracking_uri = secrets.mlflow_tracking_uri
    return settings


@lru_cache
def get_settings() -> Settings:
    return load_settings()
