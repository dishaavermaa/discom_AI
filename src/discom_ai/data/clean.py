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


# =============================================================================
# WEATHER: bronze text -> silver numbers (one row per hour)
#
# Profiling showed this file is clean: 21,165 rows, one per hour, no duplicates,
# no empty temperatures, Nov 2011 -> Mar 2014. So this is mostly renaming + casting.
# =============================================================================
WEATHER_BRONZE = "weather"
WEATHER_SILVER = "weather_hourly"

# bronze column (after clean_column_name) -> silver column name.
# We keep only the numeric columns a load forecast can use.
WEATHER_COLUMNS = {
    "temperature": "temperature_c",
    "apparenttemperature": "feels_like_c",
    "humidity": "humidity",
    "windspeed": "wind_speed",
    "dewpoint": "dew_point_c",
    "pressure": "pressure_hpa",
}


def clean_weather(bronze: DataFrame) -> DataFrame:
    """Bronze weather (text) -> hour_ts + numeric weather columns."""
    numbers = [F.trim(src).cast("double").alias(dst) for src, dst in WEATHER_COLUMNS.items()]
    df = bronze.select(
        F.to_timestamp(F.trim("time"), "yyyy-MM-dd HH:mm:ss").alias("hour_ts"),
        *numbers,
    )
    # Insurance, like the meters: never two rows for the same hour.
    return df.dropDuplicates(["hour_ts"])


# =============================================================================
# BANK HOLIDAYS: bronze text -> one row per holiday date
#
# REAL BUG FOUND WHILE PROFILING:
# the file mixes TWO date formats. Look at 2012:
#     "2012-05-06"  Queen's Diamond Jubilee  -> real date is 5 JUNE 2012
#     "2012-06-04"  Good Friday              -> real date is 6 APRIL 2012
#     "2012-08-27"  Summer bank holiday      -> real date is 27 AUGUST 2012 (normal)
# Whenever the day was 12 or less, the date was saved as yyyy-DD-MM (day and
# month swapped). This is a classic Excel bug: a UK file (day/month) opened
# with US settings (month/day). If the day is above 12, Excel can't swap it,
# which is why "2012-08-27" is correct.
#
# Rule: if the last number is <= 12, swap it with the middle one.
# Checked by hand against the official UK holiday list for every row, and
# protected by a test (Good Friday + 3 days must be Easter Monday every year).
# =============================================================================
HOLIDAYS_BRONZE = "holidays"
HOLIDAYS_SILVER = "bank_holidays"

# The file starts in 2012, but our meter data starts in Nov 2011. Without these,
# Christmas 2011 would look like a normal working day to the forecast model.
MISSING_HOLIDAYS = [
    ("2011-12-26", "Boxing Day"),
    ("2011-12-27", "Christmas Day (substitute day)"),
]


def clean_holidays(bronze: DataFrame) -> DataFrame:
    """Bronze holidays (text, mixed date formats) -> holiday_date + holiday_name."""
    # F.split("2012-05-06", "-") -> ["2012", "05", "06"]; getItem(i) picks one part.
    parts = F.split(F.trim("bank_holidays"), "-")
    year, middle, last = (parts.getItem(i).cast("int") for i in range(3))
    swapped = last <= 12  # True -> this row was saved as yyyy-DD-MM

    df = bronze.select(
        # F.make_date(year, month, day) builds a real date from 3 numbers.
        F.make_date(
            year,
            F.when(swapped, last).otherwise(middle),  # month
            F.when(swapped, middle).otherwise(last),  # day
        ).alias("holiday_date"),
        # The apostrophe in "New Year's Day" was broken into "?" (text-encoding
        # problem in the source). Put it back.
        F.regexp_replace(F.trim("type"), r"\?", "'").alias("holiday_name"),
    )

    # Add the missing 2011 holidays. bronze.sparkSession = the Spark that made
    # this table, so this pure function doesn't need Spark passed in.
    extra = bronze.sparkSession.createDataFrame(
        MISSING_HOLIDAYS, schema="holiday_date string, holiday_name string"
    ).select(F.to_date("holiday_date").alias("holiday_date"), "holiday_name")

    # unionByName = stack two tables on top of each other, matching columns BY NAME
    # (plain union matches by POSITION, which silently mixes columns if the order differs).
    return df.unionByName(extra).dropDuplicates(["holiday_date"])


def write_delta(df: DataFrame, path: str) -> None:
    """Overwrite a Delta table (idempotent: safe to rerun)."""
    df.write.format("delta").mode("overwrite").save(path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    spark = get_spark(settings)
    bronze_dir, silver_dir = settings.paths.bronze, settings.paths.silver

    def read_bronze(name: str) -> DataFrame:
        return spark.read.format("delta").load(str(bronze_dir / name))

    # Small tables first (seconds), then the big meter table (minutes).
    for name, cleaner, out in [
        (WEATHER_BRONZE, clean_weather, WEATHER_SILVER),
        (HOLIDAYS_BRONZE, clean_holidays, HOLIDAYS_SILVER),
    ]:
        write_delta(cleaner(read_bronze(name)), str(silver_dir / out))
        rows = spark.read.format("delta").load(str(silver_dir / out)).count()
        logger.info("silver/%s: %s rows", out, f"{rows:,}")

    silver = build_silver(read_bronze(BRONZE_TABLE))
    silver_path = silver_dir / SILVER_TABLE
    write_delta(silver, str(silver_path))

    result = spark.read.format("delta").load(str(silver_path))
    total = result.count()
    complete = result.filter("is_complete").count()
    meters = result.select("meter_id").distinct().count()
    logger.info("silver/%s: %s rows, %s meters", SILVER_TABLE, f"{total:,}", meters)
    logger.info("complete hours: %.2f%%", 100 * complete / total)


if __name__ == "__main__":
    main()
