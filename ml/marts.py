"""Small summary tables for the dashboard's history pages (read straight from parquet/CSV).

    python -m ml.marts   ->  data/marts/{daily_demand,hourly_profile,zone_summary}.parquet
"""
from __future__ import annotations

from pyspark.sql import functions as F

from common.config import CFG
from common.io import log
from common.spark import get_spark


def main() -> None:
    spark = get_spark("marts")
    gold = spark.read.parquet(str(CFG.gold / "demand"))
    CFG.marts.mkdir(parents=True, exist_ok=True)

    daily = (gold.groupBy("service", "borough", "date")
                 .agg(F.sum("pickup_count").alias("pickups"),
                      F.max("is_holiday").alias("is_holiday"),
                      F.sum("is_raining").alias("rain_hours")))
    daily.toPandas().to_parquet(CFG.marts / "daily_demand.parquet", index=False)

    profile = (gold.groupBy("service", "day_of_week", "hour")
                   .agg((F.sum("pickup_count") / F.countDistinct("date")).alias("avg_pickups")))
    profile.toPandas().to_parquet(CFG.marts / "hourly_profile.parquet", index=False)

    zones = (gold.groupBy("service", "pu_zone", "zone_name", "borough")
                 .agg(F.avg("pickup_count").alias("avg_hourly_pickups"),
                      F.sum("pickup_count").alias("total_pickups"),
                      F.avg("closure_count").alias("avg_active_closures")))
    zones.toPandas().to_parquet(CFG.marts / "zone_summary.parquet", index=False)
    log.info("marts written to %s", CFG.marts)
    spark.stop()


if __name__ == "__main__":
    main()
