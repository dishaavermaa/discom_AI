from __future__ import annotations

import logging
import random

from discom_ai.config import get_settings
from discom_ai.data.spark import get_spark

logger = logging.getLogger(__name__)

MeterRow = tuple[str, str, str]

SILVER_METERS = "meter_hourly"
SILVER_HIERARCHY = "meter_hierarchy"


def assign_hierarchy(
    meter_ids: list[str], n_zones: int, feeders_per_zone: int, seed: int
) -> list[MeterRow]:
    ids = sorted(set(meter_ids))
    random.Random(seed).shuffle(ids)
    n_feeders = n_zones * feeders_per_zone
    rows: list[MeterRow] = []

    for i, meter_id in enumerate(ids):
        feeder = i % n_feeders
        zone = feeder // feeders_per_zone
        rows.append((meter_id, f"F{feeder + 1:02d}", f"Z{zone + 1}"))
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    spark = get_spark(settings)
    meters = spark.read.format("delta").load(str(settings.paths.silver / SILVER_METERS))
    meter_ids = [row.meter_id for row in meters.select("meter_id").distinct().collect()]
    rows = assign_hierarchy(
        meter_ids,
        n_zones=settings.hierarchy.n_zones,
        feeders_per_zone=settings.hierarchy.feeders_per_zone,
        seed=settings.project.random_seed,
    )

    df = spark.createDataFrame(rows, schema="meter_id string, feeder_id string, zone_id string")
    df.write.format("delta").mode("overwrite").save(str(settings.paths.silver / SILVER_HIERARCHY))
    logger.info(
        "silver/%s: %s meters -> %s feeders -> %s zones",
        SILVER_HIERARCHY,
        len(rows),
        settings.hierarchy.n_feeders,
        settings.hierarchy.n_zones,
    )


if __name__ == "__main__":
    main()
