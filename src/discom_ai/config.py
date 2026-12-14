from __future__ import annotations

from functools import lru_cache
from pathlib import Path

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


class SparkConfig(StrictModel):
    app_name: str
    master: str
    driver_memory: str
    shuffle_partitions: int = Field(gt=0)


class MlflowConfig(StrictModel):
    tracking_uri: str
    experiments: dict[str, str]
    champion_alias: str


class ForecastConfig(StrictModel):
    lags_hours: list[int]
    test_weeks: int = Field(gt=0)
    horizon_hours: int = Field(gt=0)


class TheftConfig(StrictModel):
    inject_fraction: float = Field(gt=0, lt=1)
    cut_min: float = Field(gt=0, lt=1)
    cut_max: float = Field(gt=0, lt=1)
    top_k_fraction: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def check_cut_range(self) -> TheftConfig:
        if self.cut_min >= self.cut_max:
            raise ValueError("cut_min must be less than cut_max")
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
