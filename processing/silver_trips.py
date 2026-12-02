"""Bronze -> silver: clean TLC trips into one common schema, one month at a time.

TLC files change column names and types between services and years (int32 vs int64 IDs,
double vs int passenger counts, micro vs nanosecond timestamps, Airport_fee vs airport_fee),
so each monthly file is read on its own, mapped to the common schema and appended.

Silver schema (data/silver/trips, partitioned by service/year/month):
  service, pickup_ts, dropoff_ts, pu_zone, do_zone, trip_distance, duration_min, fare, passengers

A per-month quality report is written to reports/silver_quality.csv.
    python -m processing.silver_trips [--overwrite]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from common.config import CFG, MAX_ZONE_ID
from common.io import log
from common.spark import get_spark

# source column -> common column, per service
COLUMN_MAP = {
    "yellow": {"tpep_pickup_datetime": "pickup_ts", "tpep_dropoff_datetime": "dropoff_ts",
               "PULocationID": "pu_zone", "DOLocationID": "do_zone", "trip_distance": "trip_distance",
               "fare_amount": "fare", "passenger_count": "passengers"},
    "green": {"lpep_pickup_datetime": "pickup_ts", "lpep_dropoff_datetime": "dropoff_ts",
              "PULocationID": "pu_zone", "DOLocationID": "do_zone", "trip_distance": "trip_distance",
              "fare_amount": "fare", "passenger_count": "passengers"},
    "fhvhv": {"pickup_datetime": "pickup_ts", "dropoff_datetime": "dropoff_ts",
              "PULocationID": "pu_zone", "DOLocationID": "do_zone", "trip_miles": "trip_distance",
              "base_passenger_fare": "fare"},   # no passenger count in HVFHV files
}

# cleaning thresholds (documented in the report)
MIN_DURATION_MIN, MAX_DURATION_MIN = 1.0, 300.0
MAX_DISTANCE_MI = 200.0
MAX_FARE = 1000.0
MAX_PASSENGERS = 9


def to_timestamp(col: str, dtype: T.DataType):
    """Handle TIMESTAMP, TIMESTAMP_NTZ and nanosecond longs (spark.sql.legacy.parquet.nanosAsLong)."""
    c = F.col(col)
    if isinstance(dtype, (T.LongType, T.IntegerType)):
        return F.timestamp_micros(F.floor(c / 1000))
    return c.cast("timestamp")


def standardise(df: DataFrame, service: str) -> DataFrame:
    mapping = COLUMN_MAP[service]
    types = {f.name.lower(): (f.name, f.dataType) for f in df.schema.fields}
    cols = []
    for src, dst in mapping.items():
        name, dtype = types[src.lower()]
        if dst.endswith("_ts"):
            cols.append(to_timestamp(name, dtype).alias(dst))
        elif dst.endswith("_zone"):
            cols.append(F.col(name).cast("int").alias(dst))
        else:
            cols.append(F.col(name).cast("double").alias(dst))
    out = df.select(*cols)
    if "passengers" not in out.columns:
        out = out.withColumn("passengers", F.lit(None).cast("double"))
    return out.withColumn("service", F.lit(service))


def clean(df: DataFrame, year: int, month: int) -> tuple[DataFrame, dict]:
    """Return cleaned trips plus counts of rows removed by each rule."""
    df = df.withColumn("duration_min",
                       (F.unix_timestamp("dropoff_ts") - F.unix_timestamp("pickup_ts")) / 60.0)
    rules = {
        "null_time_or_zone": F.col("pickup_ts").isNull() | F.col("dropoff_ts").isNull() | F.col("pu_zone").isNull(),
        "outside_file_month": (F.year("pickup_ts") != year) | (F.month("pickup_ts") != month),
        "invalid_pickup_zone": (F.col("pu_zone") < 1) | (F.col("pu_zone") > MAX_ZONE_ID),
        "bad_duration": (F.col("duration_min") < MIN_DURATION_MIN) | (F.col("duration_min") > MAX_DURATION_MIN),
        "bad_distance": (F.col("trip_distance") <= 0) | (F.col("trip_distance") > MAX_DISTANCE_MI),
        "bad_fare": (F.col("fare") < 0) | (F.col("fare") > MAX_FARE),
        "bad_passengers": F.col("passengers").isNotNull() & ((F.col("passengers") < 0) | (F.col("passengers") > MAX_PASSENGERS)),
    }
    # first rule that fires wins, so the counts add up to the total removed
    reason = F.lit(None).cast("string")
    for name, cond in reversed(list(rules.items())):
        reason = F.when(F.coalesce(cond, F.lit(False)), F.lit(name)).otherwise(reason)
    tagged = df.withColumn("_drop_reason", reason).cache()
    counts = {r["_drop_reason"] or "kept": r["count"] for r in tagged.groupBy("_drop_reason").count().collect()}
    kept = tagged.filter(F.col("_drop_reason").isNull()).drop("_drop_reason")
    before = kept.count()
    kept = kept.dropDuplicates()
    counts["duplicate"] = before - kept.count()
    counts["kept"] = counts.get("kept", 0) - counts["duplicate"]
    tagged.unpersist()
    return kept, counts


def process_file(spark: SparkSession, path: Path, service: str, out: Path) -> dict:
    month_str = path.stem.split("_tripdata_")[1]
    year, month = map(int, month_str.split("-"))
    raw = spark.read.parquet(str(path))
    n_raw = raw.count()
    cleaned, counts = clean(standardise(raw, service), year, month)
    (cleaned.withColumn("year", F.lit(year)).withColumn("month", F.lit(month))
     .repartition(4)
     .write.mode("overwrite").partitionBy("service", "year", "month")
     .option("partitionOverwriteMode", "dynamic").parquet(str(out)))
    rec = {"service": service, "month": month_str, "raw_rows": n_raw, **counts}
    log.info("%s %s raw=%d kept=%d (%.2f%% removed)", service, month_str, n_raw, counts["kept"],
             100 * (1 - counts["kept"] / max(n_raw, 1)))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true", help="re-process months already in silver")
    args = ap.parse_args()
    spark = get_spark("silver_trips")
    spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")
    out = CFG.silver / "trips"
    report_path = CFG.reports_dir / "silver_quality.csv"
    done = pd.read_csv(report_path) if report_path.exists() and not args.overwrite else pd.DataFrame()
    records = done.to_dict("records")
    done_keys = {(r["service"], r["month"]) for r in records}

    for service in CFG.services:
        for month in CFG.months():
            f = CFG.bronze / "tlc" / service / f"{service}_tripdata_{month}.parquet"
            if not f.exists():
                log.warning("missing %s (skipped)", f)
                continue
            if (service, month) in done_keys:
                log.info("already processed %s %s", service, month)
                continue
            records.append(process_file(spark, f, service, out))
            CFG.reports_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(records).fillna(0).to_csv(report_path, index=False)   # checkpoint after each month
    spark.stop()


if __name__ == "__main__":
    main()
