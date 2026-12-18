"""
Tests for build_gold.py, using the same tiny examples as the comments in that file.

Run:  uv run pytest tests/test_build_gold.py
"""

from __future__ import annotations

import duckdb
import pytest
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from discom_ai.data.build_gold import build_feeder_hourly, build_meter_weekly, export_to_duckdb


def make_hourly(spark: SparkSession, rows: list[tuple[str, str, float | None]]) -> DataFrame:
    df = spark.createDataFrame(rows, schema="meter_id string, ts string, kwh double")
    return df.select("meter_id", F.col("ts").cast("timestamp").alias("hour_ts"), "kwh")


@pytest.fixture
def hierarchy(spark: SparkSession) -> DataFrame:
    return spark.createDataFrame(
        [("A", "F01", "Z1"), ("B", "F01", "Z1")],
        schema="meter_id string, feeder_id string, zone_id string",
    )


def test_feeder_loss_is_real_minus_billed(spark: SparkSession, hierarchy: DataFrame) -> None:
    hour = "2013-01-07 10:00:00"
    true = make_hourly(spark, [("A", hour, 1.0), ("B", hour, 1.0)])
    observed = make_hourly(spark, [("A", hour, 1.0), ("B", hour, 0.4)])  # B is the thief
    # An EMPTY weather table: the load row must survive the left join.
    weather = spark.createDataFrame(
        [],
        schema="hour_ts timestamp, temperature_c double, feels_like_c double, "
        "humidity double, wind_speed double",
    )
    rows = build_feeder_hourly(true, observed, hierarchy, weather).collect()
    assert len(rows) == 1  # two meters became ONE feeder row
    row = rows[0]
    assert (row.load_kwh, row.billed_kwh, row.loss_kwh, row.loss_pct) == (2.0, 1.4, 0.6, 0.3)
    assert row.n_meters == 2
    assert row.temperature_c is None


def test_weekly_change_looks_only_at_earlier_weeks(
    spark: SparkSession, hierarchy: DataFrame
) -> None:
    # One reading per week (Mondays). Meter B has very different numbers, to prove
    # that meter A never looks at B's rows (partitionBy).
    mondays = ["2013-01-07", "2013-01-14", "2013-01-21"]
    rows = [("A", f"{d} 10:00:00", k) for d, k in zip(mondays, [10.0, 12.0, 4.0], strict=True)]
    rows += [("B", f"{d} 10:00:00", 500.0) for d in mondays]
    weekly = build_meter_weekly(make_hourly(spark, rows), hierarchy)

    a = weekly.filter("meter_id = 'A'").orderBy("week_start").collect()
    assert [r.wow_change for r in a] == [None, 0.2, -0.6667]
    # Week 3 is compared with the average of weeks 1 and 2 (= 11), NOT including itself.
    assert a[2].change_vs_4w == pytest.approx(4 / 11 - 1, abs=1e-4)


def test_night_ratio_and_zero_usage_week(spark: SparkSession, hierarchy: DataFrame) -> None:
    observed = make_hourly(
        spark,
        [
            ("A", "2013-01-07 02:00:00", 1.0),  # night
            ("A", "2013-01-07 12:00:00", 3.0),  # day
            ("B", "2013-01-07 12:00:00", 0.0),  # used nothing: must not crash on / 0
        ],
    )
    ratio = {r.meter_id: r.night_ratio for r in build_meter_weekly(observed, hierarchy).collect()}
    assert ratio == {"A": 0.25, "B": None}


def test_export_replaces_old_file_and_keeps_utc(spark: SparkSession, tmp_path) -> None:
    db = tmp_path / "gold.duckdb"
    df = make_hourly(spark, [("A", "2013-01-07 10:00:00", 1.0)])
    export_to_duckdb({"t": df}, db)
    export_to_duckdb({"t": df}, db)  # run twice: still 1 row (idempotent)
    with duckdb.connect(str(db), read_only=True) as con:
        assert con.execute("SELECT CAST(hour_ts AS VARCHAR) FROM t").fetchall() == [
            ("2013-01-07 10:00:00",)
        ]
    assert [f.name for f in tmp_path.iterdir()] == ["gold.duckdb"]  # no temp file left
