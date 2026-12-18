"""
Tests for the bronze -> silver cleaning (clean.py) and column renaming (ingest.py).

Run:  uv run pytest tests/test_clean.py

IDEA: build a TINY fake bronze table by hand (a few rows), where WE know the
right answer, run the real cleaning code on it, and check the result.
No files, no 30 million rows: fast, and each test checks ONE rule.
"""

from __future__ import annotations

import pytest
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from discom_ai.config import get_settings
from discom_ai.data.clean import build_silver, clean_holidays
from discom_ai.data.ingest import clean_column_name

# The `spark` fixture used below lives in tests/conftest.py (shared by all test files).


# -----------------------------------------------------------------------------
# HELPERS: small functions so each test stays short and readable
# -----------------------------------------------------------------------------
def make_bronze(spark: SparkSession, rows: list[tuple[str, str, str]]) -> DataFrame:
    """Make a fake bronze table: same 3 text columns as the real one."""
    # spark.createDataFrame(list_of_rows, schema) = build a table from Python data.
    # The schema string says each column's name and type (all text, like bronze).
    return spark.createDataFrame(rows, schema="lclid string, tstp string, energy_kwh_hh string")


def ts(hh_mm: str) -> str:
    """'10:30' -> '2012-10-12 10:30:00.0000000' (the exact raw format, 7 decimals)."""
    return f"2012-10-12 {hh_mm}:00.0000000"


def collect_silver(df: DataFrame) -> dict[tuple[str, str], tuple]:
    """Turn the silver table into a simple Python dict, easy to compare in a test:
    {("MAC1", "10:00"): (kwh, n_readings, is_complete), ...}
    """
    # NOTE (timezone gotcha): we turn hour_ts into TEXT inside Spark with
    # F.date_format, instead of collecting Python datetimes. Why? .collect()
    # converts timestamps to YOUR LAPTOP's timezone (India), not Spark's UTC.
    # Then the test would pass on my laptop and fail on a UTC CI server.
    # date_format runs inside Spark, which uses UTC (we pinned it in spark.py).
    rows = df.select(
        "meter_id",
        F.date_format("hour_ts", "HH:mm").alias("hour"),
        "kwh",
        "n_readings",
        "is_complete",
    ).collect()  # .collect() = bring all rows back to Python as a list. Fine for 5 rows;
    #              NEVER do it on 30M rows (it would load everything into one machine).
    return {(r.meter_id, r.hour): (r.kwh, r.n_readings, r.is_complete) for r in rows}


# =============================================================================
# TEST 1: column renaming (from ingest.py)
#
# @pytest.mark.parametrize = run the SAME test several times with different
# inputs. Here: 3 runs, one per (raw, expected) pair. If one fails, pytest
# tells you exactly which input broke.
# =============================================================================
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("energy(kWh/hh)", "energy_kwh_hh"),
        ("Bank holidays", "bank_holidays"),
        ("LCLid", "lclid"),
    ],
)
def test_clean_column_name(raw: str, expected: str) -> None:
    assert clean_column_name(raw) == expected


# =============================================================================
# TEST 2: THE "DONE WHEN" TEST: no duplicate (meter, hour) in silver
# =============================================================================
def test_no_duplicate_meter_hour(spark: SparkSession) -> None:
    # Input on purpose has a DUPLICATE reading (the first two rows are identical),
    # like a file that was delivered twice.
    bronze = make_bronze(
        spark,
        [
            ("MAC1", ts("10:00"), " 0.1 "),
            ("MAC1", ts("10:00"), " 0.1 "),  # duplicate!
            ("MAC1", ts("10:30"), " 0.2 "),
            ("MAC2", ts("10:00"), " 0.5 "),
            ("MAC2", ts("10:30"), " 0.5 "),
        ],
    )
    silver = build_silver(bronze)

    # NOTE: the standard "uniqueness" check:
    #   total rows == number of DISTINCT (meter_id, hour_ts) pairs.
    # If they differ, some pair appears more than once.
    assert silver.count() == silver.select("meter_id", "hour_ts").distinct().count()


# =============================================================================
# TEST 3: two half-hours are ADDED into one hour
# =============================================================================
def test_half_hours_are_summed(spark: SparkSession) -> None:
    bronze = make_bronze(spark, [("MAC1", ts("10:00"), " 0.1 "), ("MAC1", ts("10:30"), " 0.2 ")])
    # 0.1 + 0.2 = 0.3 kWh, 2 readings, complete.
    # (In Python 0.1 + 0.2 = 0.30000000000000004. It passes because we round to 3.)
    assert collect_silver(build_silver(bronze)) == {("MAC1", "10:00"): (0.3, 2, True)}


# =============================================================================
# TEST 4: "Null" rows at odd times are dropped, not crashed on
# =============================================================================
def test_null_and_off_slot_rows_are_dropped(spark: SparkSession) -> None:
    bronze = make_bronze(
        spark,
        [
            ("MAC1", ts("10:00"), "0.1"),
            ("MAC1", ts("10:30"), "0.2"),
            ("MAC1", "2012-10-12 10:21:48.0000000", "Null"),  # like the 998 real ones
        ],
    )
    # The Null row disappears; the hour still has exactly its 2 good readings.
    assert collect_silver(build_silver(bronze)) == {("MAC1", "10:00"): (0.3, 2, True)}


# =============================================================================
# TEST 5: a missing hour gets a row, and is flagged
# =============================================================================
def test_missing_hour_is_added_and_flagged(spark: SparkSession) -> None:
    # Data at 10:00 and 12:00, NOTHING at 11:00.
    bronze = make_bronze(
        spark,
        [
            ("MAC1", ts("10:00"), "0.1"),
            ("MAC1", ts("10:30"), "0.1"),
            ("MAC1", ts("12:00"), "0.1"),
            ("MAC1", ts("12:30"), "0.1"),
        ],
    )
    result = collect_silver(build_silver(bronze))

    assert len(result) == 3  # 10:00, 11:00 AND 12:00
    assert result[("MAC1", "11:00")] == (None, 0, False)  # no kWh, 0 readings, incomplete


# =============================================================================
# TEST 6: an hour with only ONE half-hour gets no kWh (not a fake half value)
# =============================================================================
def test_incomplete_hour_has_no_kwh(spark: SparkSession) -> None:
    bronze = make_bronze(spark, [("MAC1", ts("10:00"), "0.1")])
    assert collect_silver(build_silver(bronze)) == {("MAC1", "10:00"): (None, 1, False)}


# =============================================================================
# TEST 7: an UNEXPECTED bad value makes the job FAIL LOUDLY
#
# NOTE: we only turn the KNOWN bad value "Null" into empty. Anything else
# (like "oops") must crash, not silently become empty. This test proves it.
#
# pytest.raises(...) = "this code MUST raise an error; the test fails if it doesn't".
# match="CAST_INVALID_INPUT" = Spark's error code for "can't turn this text into a number".
# .collect() is needed because Spark is LAZY: nothing runs (or fails) until we ask
# for a result.
# =============================================================================
def test_unexpected_text_fails_loudly(spark: SparkSession) -> None:
    bronze = make_bronze(spark, [("MAC1", ts("10:00"), "oops")])
    with pytest.raises(Exception, match="CAST_INVALID_INPUT"):
        build_silver(bronze).collect()


# =============================================================================
# BANK HOLIDAYS: the source file swaps day and month when the day is <= 12
# =============================================================================
def make_holidays(spark: SparkSession, rows: list[tuple[str, str]]) -> DataFrame:
    return spark.createDataFrame(rows, schema="bank_holidays string, type string")


def holiday_dict(df: DataFrame) -> dict[str, str]:
    """{"2012-06-05": "Queen's Diamond Jubilee ...", ...} with dates as text."""
    rows = df.select(F.date_format("holiday_date", "yyyy-MM-dd").alias("d"), "holiday_name")
    return {r.d: r.holiday_name for r in rows.collect()}


def test_swapped_holiday_dates_are_fixed(spark: SparkSession) -> None:
    raw = make_holidays(
        spark,
        [
            ("2012-05-06", "Queen?s Diamond Jubilee (extra bank holiday)"),  # swapped
            ("2012-08-27", "Summer bank holiday"),  # normal (27 can't be a month)
        ],
    )
    result = holiday_dict(clean_holidays(raw))
    assert result["2012-06-05"] == "Queen's Diamond Jubilee (extra bank holiday)"
    assert result["2012-08-27"] == "Summer bank holiday"


def test_easter_is_consistent_in_real_holiday_file(spark: SparkSession) -> None:
    # A SANITY CHECK on the real data: Easter Monday is always Good Friday + 3 days.
    # If the date fix were wrong, this would break (e.g. 2012: Apr 6 -> Apr 9).
    raw = spark.read.csv(
        str(get_settings().paths.raw_meters / "uk_bank_holidays.csv"), header=True
    ).toDF("bank_holidays", "type")
    if raw.isEmpty():
        pytest.skip("raw data not downloaded")
    by_name = clean_holidays(raw).withColumn("year", F.year("holiday_date"))
    friday = by_name.filter("holiday_name = 'Good Friday'").select(
        "year", F.col("holiday_date").alias("fri")
    )
    monday = by_name.filter("holiday_name = 'Easter Monday'").select(
        "year", F.col("holiday_date").alias("mon")
    )
    pairs = friday.join(monday, "year").collect()
    assert len(pairs) == 3  # 2012, 2013, 2014
    assert all((p.mon - p.fri).days == 3 for p in pairs)


def test_missing_2011_christmas_is_added(spark: SparkSession) -> None:
    result = holiday_dict(clean_holidays(make_holidays(spark, [("2012-12-25", "Christmas Day")])))
    assert "2011-12-26" in result and "2012-12-25" in result
