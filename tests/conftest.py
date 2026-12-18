"""
conftest.py: fixtures SHARED by every test file.

pytest loads this file automatically (the name must be exactly "conftest.py").
Any test in any file can ask for a fixture defined here just by naming it as a
parameter, e.g. `def test_x(spark): ...`. No import needed.
"""

from __future__ import annotations

import pytest
from pyspark.sql import SparkSession

from discom_ai.data.spark import get_spark


# -----------------------------------------------------------------------------
# FIXTURE: one Spark for ALL tests
#
# A fixture = a helper that pytest runs BEFORE a test and hands to it.
#
# NOTE: scope="session" = start Spark ONCE for the whole test run, not
# once per test (or per file). Starting Spark takes ~5 seconds, so with 30
# Spark tests that's 5s instead of 150s.
# -----------------------------------------------------------------------------
@pytest.fixture(scope="session")
def spark() -> SparkSession:
    return get_spark()
