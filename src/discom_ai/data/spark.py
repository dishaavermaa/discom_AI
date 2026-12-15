"""
spark.py: starts Spark (with Delta Lake switched on) for the whole project.

=============================================================================
WHAT IS SPARK? (simple version)
=============================================================================
Spark is a tool for working with tables that are TOO BIG for one normal
program to handle comfortably.

Our data: 30 million meter readings. pandas would load all of it into memory
at once and could get slow or run out of memory. Spark instead:

  1. SPLITS the table into pieces, called "partitions".
  2. Gives each piece to a WORKER. On a laptop, a worker = one CPU core.
  3. All workers process their pieces AT THE SAME TIME (in parallel).
  4. Combines the results.

Analogy: counting 30 million coins. One person counting alone is slow.
Split the coins into 8 piles, give 8 people one pile each, then add up
their 8 totals. Much faster. Spark is the manager that splits the work.

On a laptop ("local mode"), the "people" are your CPU cores.
On a cluster (Databricks / Azure), they are many separate computers.
THE CODE IS THE SAME. Only one setting ("master") changes.

=============================================================================
WHAT IS A SparkSession?
=============================================================================
The "front door" to Spark. Everything you do with Spark starts from it:
    spark.read.csv(...)     -> read files into a table (a "DataFrame")
    spark.sql("SELECT ...") -> run SQL
    df.write...             -> save a table
A program has ONE SparkSession. This file creates it.

=============================================================================
WHAT IS DELTA LAKE?
=============================================================================
A way of saving tables to disk (on top of Parquet files) that adds:
  - HISTORY: every write creates a new version, and you can read old
    versions ("time travel"). Useful if a bad job breaks a table.
  - SAFE WRITES: a write either fully happens or doesn't happen at all.
    No half-written tables if a job crashes in the middle.
Spark doesn't understand Delta by itself, so below we "switch it on".

=============================================================================
HOW OTHER FILES USE THIS
=============================================================================
    from discom_ai.data.spark import get_spark
    spark = get_spark()
    df = spark.read.csv("data/raw/...")
"""

# Lets us write modern type hints like `Settings | None`. Must be line 1 of code.
from __future__ import annotations

# configure_spark_with_delta_pip: a helper from the delta-spark package.
# It adds Delta's Java libraries to Spark (more on this at the bottom).
from delta import configure_spark_with_delta_pip

# SparkSession: the class for the "front door" explained above.
from pyspark.sql import SparkSession

# Our own config: every setting comes from settings.yaml, nothing hard-coded.
from discom_ai.config import Settings, get_settings


# -----------------------------------------------------------------------------
# THE FUNCTION
#
# Syntax:  def get_spark(settings: Settings | None = None) -> SparkSession:
#   def                    = "define a function"
#   settings               = the input (parameter) name
#   : Settings | None      = type hint: a Settings object OR nothing
#   = None                 = the default if the caller passes nothing
#   -> SparkSession        = type hint: this function RETURNS a SparkSession
#
# Why allow passing settings in? So tests can give it their own small
# settings. Normal code just calls get_spark() with nothing.
# -----------------------------------------------------------------------------
def get_spark(settings: Settings | None = None) -> SparkSession:
    """Create (or reuse) the SparkSession, configured from settings.yaml."""

    # `a or b` = "use a if it has a value, otherwise use b".
    # So: use the settings that were passed in, else load the normal ones.
    s = settings or get_settings()

    # -------------------------------------------------------------------------
    # BUILD THE SETTINGS FOR SPARK
    #
    # SparkSession.builder is a "builder": you add settings one by one,
    # then call getOrCreate() at the end to actually start Spark.
    #
    # Syntax: METHOD CHAINING
    #   Each .something(...) returns the builder again, so you can keep
    #   adding .config(...) calls in a chain:
    #       builder.appName(...).master(...).config(...)
    #   The outer ( ... ) brackets let us put each step on its own line,
    #   which is much easier to read than one very long line.
    # -------------------------------------------------------------------------
    builder = (
        SparkSession.builder
        # A name for this Spark program (shows up in Spark's logs and web UI).
        .appName(s.spark.app_name)
        # WHERE Spark runs. "local[*]" = on this laptop, [*] = use ALL CPU cores.
        # NOTE: on a real cluster only this setting changes; the rest of
        # the code stays the same.
        .master(s.spark.master)
        # .config("setting name", value) = set any Spark setting by name.
        #
        # How much memory Spark may use (from settings.yaml, e.g. "6g" = 6 GB).
        .config("spark.driver.memory", s.spark.driver_memory)
        # NOTE: "shuffle partitions" = how many pieces Spark splits the data
        # into after it regroups rows (groupBy, join). Default is 200, made for big
        # clusters. On a laptop, 200 tiny pieces waste time on overhead, so we
        # use 8 (about 1 per CPU core).
        .config("spark.sql.shuffle.partitions", s.spark.shuffle_partitions)
        # --- Switch Delta Lake ON (these 2 settings are copied from Delta's docs) ---
        # 1) The extension teaches Spark Delta's extra commands (e.g. time travel).
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        # 2) The catalog = Spark's "list of tables". This makes it Delta-aware.
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        # NOTE: pin the timezone. Without this, Spark uses the timezone of
        # whatever computer it runs on, so the same timestamp could come out
        # differently on my Mac vs an Azure VM. UTC = same result everywhere.
        .config("spark.sql.session.timeZone", "UTC")
        # Hide the progress bar Spark prints in the terminal (it's noisy).
        .config("spark.ui.showConsoleProgress", "false")
    )

    # -------------------------------------------------------------------------
    # START SPARK
    #
    # Spark itself is written in Scala/Java and runs on Java (that's why we
    # needed Java installed). PySpark is the Python "remote control" for it.
    #
    # configure_spark_with_delta_pip(builder):
    #   Delta's code is ALSO Java code (".jar" files). This helper tells Spark
    #   to download those jars. First run: downloaded from the internet
    #   (that's the "downloading https://repo1.maven.org/..." lines you saw).
    #   After that: reused from a local cache, so it's fast.
    #
    # .getOrCreate():
    #   If a SparkSession already exists in this program, REUSE it.
    #   Otherwise, start a new one. So calling get_spark() many times is cheap,
    #   and there is only ever ONE Spark per program.
    # -------------------------------------------------------------------------
    spark = configure_spark_with_delta_pip(builder).getOrCreate()

    # Spark prints a LOT of "INFO" messages. "WARN" = only show warnings and
    # errors, so the real problems are easy to spot.
    spark.sparkContext.setLogLevel("WARN")

    # Hand the ready-to-use SparkSession back to whoever called get_spark().
    return spark
