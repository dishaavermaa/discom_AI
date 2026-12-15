from __future__ import annotations

import logging
import re
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from discom_ai.config import Settings, get_settings
from discom_ai.data.spark import get_spark

logger = logging.getLogger(__name__)

RAW_SOURCES: dict[str, str] = {
    "meter_readings": "halfhourly/*.csv",
    "households": "informations_households.csv",
    "weather": "weather_hourly_darksky.csv",
    "holidays": "uk_bank_holidays.csv",
}


def clean_column_name(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()


def read_raw_csv(spark: SparkSession, pattern: Path) -> DataFrame:
    df = spark.read.csv(str(pattern), header=True, inferSchema=False)
    renamed = [F.col(f"`{c}`").alias(clean_column_name(c)) for c in df.columns]
    return df.select(
        *renamed,
        F.col("_metadata.file_path").alias("_source_file"),
        F.current_timestamp().alias("_ingested_at"),
    )


def ingest_table(spark: SparkSession, settings: Settings, name: str, file_pattern: str) -> int:
    raw_pattern = settings.paths.raw_meters / file_pattern
    if not list(settings.paths.raw_meters.glob(file_pattern)):
        raise FileNotFoundError(
            f"No raw files match {raw_pattern}. Did you download the data (Day 1)?"
        )
    df = read_raw_csv(spark, raw_pattern)
    bronze_path = settings.paths.bronze / name
    (df.write.format("delta").mode("overwrite").save(str(bronze_path)))
    rows = spark.read.format("delta").load(str(bronze_path)).count()
    logger.info("bronze/%s: %s rows", name, f"{rows:,}")
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    spark = get_spark(settings)
    for name, file_pattern in RAW_SOURCES.items():
        ingest_table(spark, settings, name, file_pattern)

    logger.info("Done.  Bronze tables are in %s", settings.paths.bronze)


if __name__ == "__main__":
    main()
