"""
build_gold.py: turn SILVER tables into 2 ready-to-use GOLD tables.

Run it:
    uv run python -m discom_ai.data.build_gold

=============================================================================
THE WHOLE FILE IN ONE PICTURE
=============================================================================
    silver (one row per meter per hour)
        |
        |-- add up all meters on the same feeder --> feeder_hourly  (forecasting)
        |
        |-- add up all hours in the same week -----> meter_weekly   (theft detection)
        |
        +-- copy both into one DuckDB file --------> fast SQL for the API and agent

READ IT IN THIS ORDER: main() at the bottom first, then the functions it calls.

Only rows between analysis_start and analysis_end (settings.yaml) are kept.
Before Oct 2012 meters were still being installed, so the total load would
show growth that isn't real.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import duckdb
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from discom_ai.config import get_settings
from discom_ai.data.spark import get_spark

logger = logging.getLogger(__name__)

GOLD_FEEDER = "feeder_hourly"
GOLD_METER_WEEKLY = "meter_weekly"

# "Night" = 00:00 to 06:00. Set here on its own, NOT read from the theft settings:
# a real utility doesn't know how thieves behave, so our features must not
# copy the rules we used to create the fake theft.
NIGHT_START_HOUR, NIGHT_END_HOUR = 0, 6


# =============================================================================
# HELPER: keep only the dates we want
# =============================================================================


def in_window(df: DataFrame, ts_col: str, start: str, end: str) -> DataFrame:
    """Keep rows with start <= ts_col < end (end is exclusive)."""
    ts = F.col(ts_col)
    return df.filter((ts >= F.lit(start).cast("timestamp")) & (ts < F.lit(end).cast("timestamp")))


# =============================================================================
# GOLD TABLE 1: feeder_hourly (one row = one feeder, one hour)
#
# Tiny example. Two meters on feeder F01 at 10:00. Meter B is a thief:
#
#     meter   REAL kwh   RECORDED kwh
#     A         1.0          1.0
#     B         1.0          0.4        <- tampered meter
#
#   becomes ONE row:
#     F01  10:00  load_kwh=2.0  billed_kwh=1.4  loss_kwh=0.6  loss_pct=0.30
# =============================================================================
def build_feeder_hourly(
    true_hourly: DataFrame, observed: DataFrame, hierarchy: DataFrame, weather: DataFrame
) -> DataFrame:
    """Add up the meters on each feeder: real load, billed load, loss and weather."""

    # --- 1a. REAL load: what truly flowed through the feeder ------------------
    # join(hierarchy) adds feeder_id + zone_id to every meter row.
    # groupBy(...).agg(sum) then adds up all meters on the same feeder and hour.
    # F.count("kwh") skips empty values, so n_meters = meters that reported.
    load = (
        true_hourly.join(hierarchy, "meter_id")
        .groupBy("zone_id", "feeder_id", "hour_ts")
        .agg(F.round(F.sum("kwh"), 3).alias("load_kwh"), F.count("kwh").alias("n_meters"))
    )

    # --- 1b. BILLED load: what the meters recorded (too low for thieves) ------
    billed = (
        observed.join(hierarchy, "meter_id")
        .groupBy("feeder_id", "hour_ts")
        .agg(F.round(F.sum("kwh"), 3).alias("billed_kwh"))
    )

    # --- 1c. Put load, billed and weather side by side -------------------------
    # NOTE: add up FIRST, join AFTER. Joining two 15M-row tables is slow;
    # joining two small feeder tables is fast, and the answer is the same.
    # "left" = keep the load row even if that hour has no weather.
    df = load.join(billed, ["feeder_id", "hour_ts"]).join(weather, "hour_ts", "left")

    # --- 1d. LOSS = energy sent in - energy billed -----------------------------
    # NOTE: this is "energy accounting", how a real DISCOM finds losses.
    loss = F.col("load_kwh") - F.col("billed_kwh")
    return df.select(
        "zone_id",
        "feeder_id",
        "hour_ts",
        "load_kwh",
        "billed_kwh",
        F.round(loss, 3).alias("loss_kwh"),
        # try_divide = divide, but give an empty value if we would divide by 0.
        # (A plain "/" makes Spark 4 crash on a division by 0.)
        F.round(F.try_divide(loss, F.col("load_kwh")), 4).alias("loss_pct"),
        "n_meters",
        "temperature_c",
        "feels_like_c",
        "humidity",
        "wind_speed",
    )


# =============================================================================
# GOLD TABLE 2: meter_weekly (one row = one meter, one week)
#
# Tiny example for one meter:
#
#     week   kwh_total   last week   wow_change
#      1        10        (none)      (none)
#      2        12          10        +0.20     (12 - 10) / 10 = +20%
#      3         4          12        -0.67     ( 4 - 12) / 12 = -67%  <- suspicious!
# =============================================================================
def build_meter_weekly(observed: DataFrame, hierarchy: DataFrame) -> DataFrame:
    """Weekly numbers per meter, using only what the utility can SEE (observed)."""
    hour = F.hour("hour_ts")
    is_night = (hour >= NIGHT_START_HOUR) & (hour < NIGHT_END_HOUR)

    # --- 2a. SQUASH: 168 hourly rows -> 1 weekly row ---------------------------
    # date_trunc("week", time) = the Monday of that week, so all 168 hours of a
    # week get the same week_start and land in the same group.
    weekly = observed.groupBy("meter_id", F.date_trunc("week", "hour_ts").alias("week_start")).agg(
        F.sum("kwh").alias("kwh_total"),
        # Add up only night hours. Day hours become empty, and sum skips empties.
        F.sum(F.when(is_night, F.col("kwh"))).alias("kwh_night"),
        F.count("kwh").alias("n_hours"),  # 168 = a full week of data
        F.stddev("kwh").alias("kwh_std"),  # how much the usage goes up and down
    )

    # --- 2b. LOOK BACK: compare each week with earlier weeks -------------------
    # A WINDOW lets a row see its neighbours WITHOUT squashing any rows.
    #   partitionBy("meter_id") = a meter only sees its OWN weeks
    #   orderBy("week_start")   = weeks in time order, so "before" means earlier
    w = Window.partitionBy("meter_id").orderBy("week_start")

    # lag(x, 1) = the value of x ONE ROW ABOVE = last week.
    # NOTE: lag counts ROWS, not weeks. It is only right because Day 2
    # filled in the missing hours, so no week is missing.
    prev_week = F.lag("kwh_total", 1).over(w)

    # Average of the 4 weeks BEFORE this one (-4 = four rows up, -1 = one row up).
    # NOTE: this week (0) is left out on purpose. If it were inside the
    # average, a sudden drop would pull the average down and hide itself.
    avg_prev_4w = F.avg("kwh_total").over(w.rowsBetween(-4, -1))

    return weekly.join(hierarchy, "meter_id").select(
        "meter_id",
        "feeder_id",
        "zone_id",
        "week_start",
        F.round("kwh_total", 3).alias("kwh_total"),
        # Share of usage at night. Close to 0 = the meter may be bypassed at night.
        F.round(F.try_divide("kwh_night", "kwh_total"), 4).alias("night_ratio"),
        F.round("kwh_std", 4).alias("kwh_std"),
        "n_hours",
        # "wow" = week over week: (this - last) / last
        F.round(F.try_divide(F.col("kwh_total") - prev_week, prev_week), 4).alias("wow_change"),
        # Compared with its own recent normal: -0.6 = 60% below usual
        F.round(F.try_divide(F.col("kwh_total"), avg_prev_4w) - 1, 4).alias("change_vs_4w"),
    )


# =============================================================================
# COPY TO DUCKDB: one file that answers SQL in milliseconds
# =============================================================================
def export_to_duckdb(tables: dict[str, DataFrame], db_path: Path) -> None:
    """Write all tables into a NEW file, then swap it with the old one."""
    db_path.parent.mkdir(parents=True, exist_ok=True)  # create data/gold if needed

    # NOTE: write to a TEMPORARY file first, then rename it at the end.
    # A rename happens all at once ("atomic"), so nobody can ever open a
    # half-written database, even if this job crashes in the middle.
    tmp_path = db_path.with_name(db_path.stem + ".tmp.duckdb")
    tmp_path.unlink(missing_ok=True)  # remove leftovers from a crashed run

    with duckdb.connect(str(tmp_path)) as con:
        for name, df in tables.items():
            # Store times without a timezone, so they always show as UTC and
            # never shift to India time on this laptop ("ntz" = no time zone).
            for field in df.schema.fields:
                if field.dataType.typeName() == "timestamp":
                    df = df.withColumn(field.name, F.col(field.name).cast("timestamp_ntz"))

            # toArrow() hands the table from Spark to DuckDB in memory.
            # Fine for small gold tables, never for the 15M-row silver table.
            con.register("staging", df.toArrow())
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM staging")
            con.unregister("staging")

    os.replace(tmp_path, db_path)  # the swap


# =============================================================================
# main(): START READING HERE. It is just: read -> build -> save -> copy.
# =============================================================================
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    spark = get_spark(settings)
    silver, gold = settings.paths.silver, settings.paths.gold

    def read_delta(path: Path) -> DataFrame:
        return spark.read.format("delta").load(str(path))

    # 1. READ the silver tables.
    true_hourly = read_delta(silver / "meter_hourly")  # real usage
    observed = read_delta(silver / "meter_hourly_observed")  # what meters recorded
    hierarchy = read_delta(silver / "meter_hierarchy")  # meter -> feeder -> zone
    weather = read_delta(silver / "weather_hourly")

    # 2. BUILD the two gold tables, keeping only the dates we want.
    start = settings.data.analysis_start.isoformat()  # "2012-10-01"
    end = settings.data.analysis_end.isoformat()

    feeder_hourly = in_window(
        build_feeder_hourly(true_hourly, observed, hierarchy, weather), "hour_ts", start, end
    )
    # NOTE: build weekly numbers on the FULL history first, THEN cut the dates.
    # Otherwise the first week we keep would have no "last week" to look at.
    meter_weekly = in_window(build_meter_weekly(observed, hierarchy), "week_start", start, end)

    # 3. SAVE both as Delta tables (overwrite = safe to run again).
    for name, df in [(GOLD_FEEDER, feeder_hourly), (GOLD_METER_WEEKLY, meter_weekly)]:
        df.write.format("delta").mode("overwrite").save(str(gold / name))

    # 4. COPY to DuckDB, reading the saved tables instead of computing them again.
    # theft_labels is the answer key: for plots and scoring only, never a model input.
    tables = {
        GOLD_FEEDER: read_delta(gold / GOLD_FEEDER),
        GOLD_METER_WEEKLY: read_delta(gold / GOLD_METER_WEEKLY),
        "theft_labels": read_delta(silver / "theft_labels"),
        "bank_holidays": read_delta(silver / "bank_holidays"),  # for forecast features
    }
    export_to_duckdb(tables, settings.paths.duckdb_file)

    # 5. CHECK: count the rows that landed in DuckDB.
    with duckdb.connect(str(settings.paths.duckdb_file), read_only=True) as con:
        for name in tables:
            rows = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
            logger.info("duckdb %-14s %s rows", name, f"{rows:,}")


if __name__ == "__main__":
    main()
