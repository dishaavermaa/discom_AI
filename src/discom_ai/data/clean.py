from __future__ import annotations

import logging

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from discom_ai.config import get_settings
from discom_ai.data.spark import get_spark

logger = logging.getLogger(__name__)

BRONZE_TABLE = "meter_readings"
SILVER_TABLE = "meter_hourly"

READINGS_PER_HOUR = 2


def parse_half_hourly(bronze: DataFrame) -> DataFrame:
    energy = F.trim("energy_kwh_hh")

    df = bronze.select(
        F.trim("lclid").alias("meter_id"),
        F.to_timestamp(F.substring("tstp", 1, 19), "yyyy-MM-dd HH:mm:ss").alias("reading_ts"),
        F.when(energy == "Null", None).otherwise(energy).cast("double").alias("kwh"),
    )
    on_slot = F.minute("reading_ts").isin(0, 30) & (F.second("reading_ts") == 0)
    df = df.filter(F.col("kwh").isNotNull() & on_slot)
    return df.dropDuplicates(["meter_id", "reading_ts"])


def to_hourly(half_hourly: DataFrame) -> DataFrame:
    hour_ts = F.date_trunc("hour", "reading_ts").alias("hour_ts")
    return half_hourly.groupBy("meter_id", hour_ts).agg(
        F.sum("kwh").alias("kwh"),
        F.count("kwh").alias("n_readings"),
    )


def fill_missing_hours(hourly: DataFrame) -> DataFrame:
    bounds = hourly.groupBy("meter_id").agg(
        F.min("hour_ts").alias("first_hour"),
        F.max("hour_ts").alias("last_hour"),
    )
    one_hour = F.expr("INTERVAL 1 HOUR")
    grid = bounds.select(
        "meter_id",
        F.explode(F.sequence("first_hour", "last_hour", one_hour)).alias("hour_ts"),
    )
    df = grid.join(hourly, on=["meter_id", "hour_ts"], how="left")

    n = F.coalesce(F.col("n_readings"), F.lit(0))
    complete = n == READINGS_PER_HOUR

    return df.select(
        "meter_id",
        "hour_ts",
        F.when(complete, F.round("kwh", 3)).alias("kwh"),
        n.cast("int").alias("n_readings"),
        complete.alias("is_complete"),
    )


def build_silver(bronze: DataFrame) -> DataFrame:
    """All 3 steps in order. Pure function: table in -> table out (easy to test)."""
    return fill_missing_hours(to_hourly(parse_half_hourly(bronze)))
    # Read from the INSIDE out: parse first, then hourly, then fill gaps.


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    spark = get_spark(settings)

    bronze = spark.read.format("delta").load(str(settings.paths.bronze / BRONZE_TABLE))
    silver = build_silver(bronze)

    silver_path = settings.paths.silver / SILVER_TABLE

    silver.write.format("delta").mode("overwrite").save(str(silver_path))

    result = spark.read.format("delta").load(str(silver_path))
    total = result.count()
    complete = result.filter("is_complete").count()
    meters = result.select("meter_id").distinct().count()
    logger.info("silver/%s: %s rows, %s meters", SILVER_TABLE, f"{total:,}", meters)
    logger.info("complete hours: %.2f%%", 100 * complete / total)


if __name__ == "__main__":
    main()
