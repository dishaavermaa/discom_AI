from __future__ import annotations

import logging
import random

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from discom_ai.config import TheftConfig, get_settings
from discom_ai.data.spark import get_spark

logger = logging.getLogger(__name__)

SILVER_TRUE = "meter_hourly"
SILVER_LABELS = "theft_labels"
SILVER_OBSERVED = "meter_hourly_observed"

TheftPlan = tuple[str, str, float | None, float]


def plan_thefts(meter_ids: list[str], cfg: TheftConfig, seed: int) -> list[TheftPlan]:
    rng = random.Random(seed)
    ids = sorted(set(meter_ids))
    n_thieves = max(1, round(len(ids) * cfg.inject_fraction))
    thieves = sorted(rng.sample(ids, n_thieves))
    plans: list[TheftPlan] = []
    for i, meter_id in enumerate(thieves):
        pattern = cfg.patterns[i % len(cfg.patterns)]
        cut = round(rng.uniform(cfg.cut_min, cfg.cut_max), 3) if pattern == "cut" else None
        start_frac = round(rng.uniform(cfg.start_min_frac, cfg.start_max_frac), 3)
        plans.append((meter_id, pattern, cut, start_frac))
    return plans


# =============================================================================
# STEP 2 (Spark): turn "30% through its history" into a real START TIME
# =============================================================================
def build_labels(spark: SparkSession, hourly: DataFrame, plans: list[TheftPlan]) -> DataFrame:
    """The answer key: meter_id, pattern, cut_fraction, theft_start_ts."""
    plan_df = spark.createDataFrame(
        plans, schema="meter_id string, pattern string, cut_fraction double, start_frac double"
    )

    # First and last hour of each meter, as SECONDS since 1970 ("unix time").
    # NOTE: we do the date maths with plain numbers (seconds), inside Spark.
    # Moving timestamps into Python would silently convert them to the laptop's
    # timezone (India = +5:30) and shift every start by 30 minutes.
    bounds = hourly.groupBy("meter_id").agg(
        F.min(F.unix_seconds("hour_ts")).alias("first_s"),
        F.max(F.unix_seconds("hour_ts")).alias("last_s"),
    )

    # start = first + fraction x (last - first)
    # e.g. history of 1000 hours, fraction 0.3 -> starts 300 hours after the first reading.
    start_s = F.col("first_s") + F.col("start_frac") * (F.col("last_s") - F.col("first_s"))
    # Round DOWN to a whole hour (3600 seconds), so it matches hour_ts exactly.
    start_hour_s = F.floor(start_s / 3600) * 3600

    return plan_df.join(bounds, "meter_id").select(
        "meter_id",
        "pattern",
        "cut_fraction",
        F.timestamp_seconds(start_hour_s).alias("theft_start_ts"),  # seconds -> timestamp
    )


# =============================================================================
# STEP 3 (Spark): lower the thieves' readings AFTER their start time
# =============================================================================
def apply_theft(hourly: DataFrame, labels: DataFrame, cfg: TheftConfig) -> DataFrame:
    """What the billing system sees. Same rows and columns as meter_hourly, NO labels."""

    # LEFT join: keep EVERY meter-hour. Non-thieves get empty (null) label columns.
    # NOTE: F.broadcast(labels) = send the tiny 30-row table to every worker,
    # so Spark doesn't have to shuffle the 15M-row table around to join it.
    # The standard trick for "big table JOIN small table".
    df = hourly.join(F.broadcast(labels), "meter_id", "left")

    # This row is "stolen" if: the meter is a thief AND this hour is on/after the start.
    stolen = F.col("theft_start_ts").isNotNull() & (F.col("hour_ts") >= F.col("theft_start_ts"))

    hour = F.hour("hour_ts")  # 0..23
    is_night = (hour >= cfg.night_start_hour) & (hour < cfg.night_end_hour)

    # How much of the REAL usage the meter still records (1.0 = all of it):
    #   cut        -> 1 - cut_fraction   (cut 0.6 -> records only 40%)
    #   night_zero -> 0.05 at night, 1.0 in the day (a bypass that's on only at night)
    # A chain of .when(...).when(...).otherwise(...) = if / elif / else.
    # F.lit(x) = "a constant value x, as a Spark column".
    factor = (
        F.when(F.col("pattern") == "cut", 1 - F.col("cut_fraction"))
        .when((F.col("pattern") == "night_zero") & is_night, F.lit(cfg.night_factor))
        .otherwise(F.lit(1.0))
    )

    kwh = F.when(stolen, F.round(F.col("kwh") * factor, 3)).otherwise(F.col("kwh"))

    # Return EXACTLY the columns of meter_hourly. The label columns (pattern,
    # cut_fraction, theft_start_ts) are dropped here on purpose: NO LEAKAGE.
    return df.select("meter_id", "hour_ts", kwh.alias("kwh"), "n_readings", "is_complete")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    spark = get_spark(settings)
    silver = settings.paths.silver

    hourly = spark.read.format("delta").load(str(silver / SILVER_TRUE))
    meter_ids = [r.meter_id for r in hourly.select("meter_id").distinct().collect()]

    plans = plan_thefts(meter_ids, settings.theft, settings.project.random_seed)
    labels = build_labels(spark, hourly, plans)
    observed = apply_theft(hourly, labels, settings.theft)

    labels.write.format("delta").mode("overwrite").save(str(silver / SILVER_LABELS))
    observed.write.format("delta").mode("overwrite").save(str(silver / SILVER_OBSERVED))

    # Summary: how many thieves per pattern.
    for row in labels.groupBy("pattern").count().orderBy("pattern").collect():
        logger.info("pattern %-10s %s meters", row["pattern"], row["count"])
    logger.info("silver/%s: %s thieves", SILVER_LABELS, len(plans))
    logger.info("silver/%s written (same rows as %s)", SILVER_OBSERVED, SILVER_TRUE)


if __name__ == "__main__":
    main()
