"""
Tests for inject_theft.py: the GUARDS that make our synthetic labels trustworthy.

Run:  uv run pytest tests/test_inject_theft.py

If any of these break, the theft model's scores later would be meaningless:
wrong number of thieves, theft leaking into the "before" period, honest meters
changed, or labels leaking into the table the model trains on.
"""

from __future__ import annotations

import pytest
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from discom_ai.config import get_settings
from discom_ai.data.inject_theft import apply_theft, build_labels, plan_thefts

CFG = get_settings().theft  # the real theft settings (3%, cut 40-80%, night 0-6)
SEED = 42

# 1000 fake meter ids: "M0000" ... "M0999"
METER_IDS = [f"M{i:04d}" for i in range(1000)]


# =============================================================================
# PLAN TESTS (plain Python: no Spark, instant)
# =============================================================================
def test_three_percent_of_meters_become_thieves() -> None:
    plans = plan_thefts(METER_IDS, CFG, SEED)
    assert len(plans) == 30  # 3% of 1000
    assert len({p[0] for p in plans}) == 30  # 30 DIFFERENT meters (no repeats)


def test_patterns_are_balanced() -> None:
    patterns = [p[1] for p in plan_thefts(METER_IDS, CFG, SEED)]
    assert patterns.count("cut") == patterns.count("night_zero") == 15


def test_same_seed_gives_same_plan_whatever_the_input_order() -> None:
    # NOTE: reproducibility. Spark returns ids in random order; the plan must not care.
    forward = plan_thefts(METER_IDS, CFG, SEED)
    backward = plan_thefts(list(reversed(METER_IDS)), CFG, SEED)
    assert forward == backward


def test_different_seed_gives_different_thieves() -> None:
    assert plan_thefts(METER_IDS, CFG, 1) != plan_thefts(METER_IDS, CFG, 2)


def test_plan_values_stay_inside_configured_ranges() -> None:
    for _, pattern, cut, start_frac in plan_thefts(METER_IDS, CFG, SEED):
        assert CFG.start_min_frac <= start_frac <= CFG.start_max_frac
        if pattern == "cut":
            assert cut is not None and CFG.cut_min <= cut <= CFG.cut_max
        else:
            assert cut is None


# =============================================================================
# SPARK TESTS: a tiny hand-made hourly table with KNOWN values
# =============================================================================
def make_hourly(spark: SparkSession, meter_id: str, hours: int, kwh: float = 1.0) -> DataFrame:
    """`hours` rows for one meter, starting 2013-01-01 00:00 UTC, each with the same kWh."""
    return spark.range(hours).select(
        F.lit(meter_id).alias("meter_id"),
        # F.lit(start) + i hours. make_interval(years, months, weeks, days, HOURS, ...)
        (F.lit("2013-01-01 00:00:00").cast("timestamp") + F.make_interval(hours=F.col("id")))
        .cast("timestamp")
        .alias("hour_ts"),
        F.lit(kwh).alias("kwh"),
        F.lit(2).alias("n_readings"),
        F.lit(True).alias("is_complete"),
    )


def run_theft(spark: SparkSession, hourly: DataFrame, plans: list) -> tuple[DataFrame, DataFrame]:
    labels = build_labels(spark, hourly, plans)
    return labels, apply_theft(hourly, labels, CFG)


def test_start_is_at_the_planned_point_of_history(spark: SparkSession) -> None:
    # 101 hours (00:00 day 1 ... 04:00 day 5). start_frac 0.5 -> 50 hours in -> Jan 3, 02:00.
    hourly = make_hourly(spark, "A", 101)
    labels, _ = run_theft(spark, hourly, [("A", "cut", 0.5, 0.5)])
    start = labels.select(F.date_format("theft_start_ts", "yyyy-MM-dd HH:mm")).first()[0]
    assert start == "2013-01-03 02:00"


def test_nothing_changes_before_theft_starts(spark: SparkSession) -> None:
    # THE most important guard: a theft that leaks into the "before" period
    # would make the drop look smaller and the labels wrong.
    # 101 hours = hours 0..100 = a 100-hour span, so 50% is exactly hour 50.
    # (With 100 hours the span is 99 and 50% = 49.5 -> rounded down to 49.)
    hourly = make_hourly(spark, "A", 101)
    labels, observed = run_theft(spark, hourly, [("A", "cut", 0.5, 0.5)])
    start = labels.first()["theft_start_ts"]
    before = observed.filter(F.col("hour_ts") < F.lit(start))
    assert before.count() == 50
    assert before.filter(F.col("kwh") != 1.0).count() == 0


def test_cut_pattern_reduces_by_the_cut_fraction(spark: SparkSession) -> None:
    hourly = make_hourly(spark, "A", 100)
    labels, observed = run_theft(spark, hourly, [("A", "cut", 0.6, 0.5)])
    start = labels.first()["theft_start_ts"]
    after = observed.filter(F.col("hour_ts") >= F.lit(start))
    # cut 60% -> the meter records 40% of 1.0 kWh = 0.4, for EVERY hour after the start.
    assert {r.kwh for r in after.collect()} == {0.4}


def test_night_zero_only_changes_night_hours(spark: SparkSession) -> None:
    hourly = make_hourly(spark, "A", 48)  # two full days
    _, observed = run_theft(spark, hourly, [("A", "night_zero", None, 0.01)])  # starts ~at once
    after = observed.filter(F.col("hour_ts") >= F.lit("2013-01-02 00:00:00").cast("timestamp"))
    night = after.filter(F.hour("hour_ts") < CFG.night_end_hour)
    day = after.filter(F.hour("hour_ts") >= CFG.night_end_hour)
    assert {r.kwh for r in night.collect()} == {CFG.night_factor}  # 1.0 x 0.05
    assert {r.kwh for r in day.collect()} == {1.0}  # daytime untouched


def test_honest_meters_are_untouched(spark: SparkSession) -> None:
    hourly = make_hourly(spark, "THIEF", 100).unionByName(make_hourly(spark, "HONEST", 100))
    _, observed = run_theft(spark, hourly, [("THIEF", "cut", 0.5, 0.5)])
    honest = observed.filter("meter_id = 'HONEST'")
    assert honest.count() == 100
    assert honest.filter(F.col("kwh") != 1.0).count() == 0


def test_observed_table_has_no_label_columns(spark: SparkSession) -> None:
    # NOTE: the LEAKAGE guard. The model trains on the observed table; if a
    # label column slipped in, it could "read the answer" and score perfectly.
    hourly = make_hourly(spark, "A", 10)
    _, observed = run_theft(spark, hourly, [("A", "cut", 0.5, 0.5)])
    assert observed.columns == hourly.columns
    assert observed.count() == hourly.count()  # no rows added or lost by the join


def test_real_tables_are_consistent(spark: SparkSession) -> None:
    """Data check on the REAL output (skipped if the pipeline hasn't run)."""
    silver = get_settings().paths.silver
    if not (silver / "theft_labels").exists():
        pytest.skip("run inject_theft first")
    labels = spark.read.format("delta").load(str(silver / "theft_labels"))
    observed = spark.read.format("delta").load(str(silver / "meter_hourly_observed"))
    true = spark.read.format("delta").load(str(silver / "meter_hourly"))
    assert labels.count() == 30
    assert observed.count() == true.count()
