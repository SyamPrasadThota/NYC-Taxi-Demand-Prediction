"""Silver -> gold: one modelling table at zone x hour x service grain.

Every (service, zone, hour) appears, including hours with zero pickups, so lag features are
true "N hours ago" values. Lags only use data at least FORECAST_HORIZON_HOURS old (default 24,
i.e. day-ahead forecasting) so nothing from the future leaks into a row.

Output: data/gold/demand  (parquet, partitioned by service/year/month)
Checks: reports/gold_quality.json  (the step fails if the key is not unique)
    python -m features.gold
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from common.config import CFG
from common.io import log, write_json
from common.spark import get_spark
from features.definitions import (KEY, LABEL, SAME_HOUR_WEEK_LAGS, feature_columns, lag_hours,
                                  same_hour_day_lags)


def period_bounds() -> tuple[datetime, datetime]:
    start = datetime.fromisoformat(f"{CFG.start_month}-01")
    end = pd.Period(CFG.end_month).end_time.floor("h").to_pydatetime()
    return start, end


def ts_lit(dt: datetime):
    """Timestamp literal that does not depend on the machine's time zone
    (F.lit(datetime) would be shifted by PySpark using the OS time zone)."""
    return F.to_timestamp(F.lit(dt.strftime("%Y-%m-%d %H:%M:%S")))


def hourly_counts(spark) -> DataFrame:
    trips = spark.read.parquet(str(CFG.silver / "trips"))
    start, end = period_bounds()
    trips = trips.filter(F.col("service").isin(CFG.services) &
                         (F.col("pickup_ts") >= ts_lit(start)) & (F.col("pickup_ts") < ts_lit(end + timedelta(hours=1))))
    return (trips.groupBy("service", "pu_zone", F.date_trunc("hour", "pickup_ts").alias("hour_ts"))
                 .agg(F.count("*").alias(LABEL),
                      F.avg("trip_distance").alias("avg_distance"),
                      F.avg("duration_min").alias("avg_duration"),
                      F.avg("fare").alias("avg_fare"),
                      F.avg("passengers").alias("avg_passengers")))


def complete_grid(spark, counts: DataFrame, zones: DataFrame) -> DataFrame:
    start, end = period_bounds()
    hours = spark.sql(f"SELECT explode(sequence(timestamp'{start:%Y-%m-%d %H:%M:%S}', "
                      f"timestamp'{end:%Y-%m-%d %H:%M:%S}', interval 1 hour)) AS hour_ts")
    totals = counts.groupBy("service", "pu_zone").agg(F.sum(LABEL).alias("total"))
    eligible = (totals.filter(F.col("total") >= CFG.min_zone_pickups)
                      .join(zones.select(F.col("LocationID").alias("pu_zone")), "pu_zone")
                      .select("service", "pu_zone"))
    log.info("eligible (service, zone) pairs: %s",
             {r["service"]: r["count"] for r in eligible.groupBy("service").count().collect()})
    grid = eligible.crossJoin(F.broadcast(hours))
    return grid.join(counts, KEY, "left").fillna(0, [LABEL])


def add_history(df: DataFrame, horizon: int) -> DataFrame:
    w = Window.partitionBy("service", "pu_zone").orderBy("hour_ts")
    y = F.col(LABEL)
    for k in sorted(set(lag_hours(horizon) + same_hour_day_lags(horizon) + SAME_HOUR_WEEK_LAGS)):
        df = df.withColumn(f"_lag{k}", F.lag(y, k).over(w))
    for k in lag_hours(horizon):
        df = df.withColumn(f"lag_{k}h", F.col(f"_lag{k}"))
    day_lags = same_hour_day_lags(horizon)
    df = df.withColumn("rolling_7d_same_hour_mean", sum(F.col(f"_lag{k}") for k in day_lags) / len(day_lags))
    df = df.withColumn("same_hour_4w_mean", sum(F.col(f"_lag{k}") for k in SAME_HOUR_WEEK_LAGS) / len(SAME_HOUR_WEEK_LAGS))
    df = df.withColumn("rolling_24h_mean", F.avg(y).over(w.rowsBetween(-(horizon + 23), -horizon)))
    week = w.rowsBetween(-(horizon + 167), -horizon)
    for src, dst in [("avg_distance", "rolling_7d_avg_distance"), ("avg_duration", "rolling_7d_avg_duration"),
                     ("avg_fare", "rolling_7d_avg_fare")]:
        df = df.withColumn(dst, F.avg(src).over(week))
    return df.drop(*[c for c in df.columns if c.startswith("_lag")])


def add_calendar(df: DataFrame) -> DataFrame:
    m = F.month("hour_ts")
    dow = F.dayofweek("hour_ts")                    # Spark: 1 = Sunday ... 7 = Saturday
    df = (df.withColumn("date", F.to_date("hour_ts"))
            .withColumn("hour", F.hour("hour_ts"))
            .withColumn("day_of_week", ((dow + 5) % 7) + 1)     # 1 = Monday ... 7 = Sunday
            .withColumn("month", m)
            .withColumn("year", F.year("hour_ts"))
            .withColumn("is_weekend", (dow.isin(1, 7)).cast("int"))
            .withColumn("season", F.when(m.isin(12, 1, 2), 1).when(m.isin(3, 4, 5), 2)
                                   .when(m.isin(6, 7, 8), 3).otherwise(4)))
    rush = (~dow.isin(1, 7)) & (F.col("hour").between(7, 9) | F.col("hour").between(16, 19))
    return df.withColumn("rush_hour", rush.cast("int"))


def build(spark) -> DataFrame:
    zones = spark.read.parquet(str(CFG.ref / "zones.parquet"))
    counts = hourly_counts(spark)
    df = complete_grid(spark, counts, zones)
    df = add_history(df, CFG.horizon_hours)
    df = add_calendar(df)

    # need four full weeks of history before a row is usable (same_hour_4w_mean)
    start, _ = period_bounds()
    df = df.filter(F.col("hour_ts") >= ts_lit(start + timedelta(hours=max(SAME_HOUR_WEEK_LAGS))))

    zcols = zones.select(F.col("LocationID").alias("pu_zone"), "borough", F.col("zone").alias("zone_name"),
                         "area_sqmi", "centroid_lat", "centroid_lon")
    df = df.join(F.broadcast(zcols), "pu_zone", "left")

    hol = spark.read.parquet(str(CFG.ref / "holidays.parquet")).drop("holiday_name")
    df = df.join(F.broadcast(hol), "date", "left").fillna(0, ["is_holiday", "is_holiday_eve", "is_observed_holiday"])

    weather = (spark.read.parquet(str(CFG.silver / "weather_hourly.parquet")).drop("rain")
                 .withColumn("hour_ts", F.col("hour_ts").cast("timestamp")))
    df = df.join(F.broadcast(weather), "hour_ts", "left")

    events = spark.read.parquet(str(CFG.silver / "events_borough_hourly")).drop("event_duration_h")
    df = (df.join(events, ["borough", "hour_ts"], "left")
            .fillna(0, ["event_count", "event_major_count", "event_full_closure_count"])
            .withColumn("event_active", (F.col("event_count") > 0).cast("int")))

    closures = spark.read.parquet(str(CFG.silver / "closures_zone_daily"))
    df = (df.join(closures, ["pu_zone", "date"], "left")
            .fillna(0, ["closure_count", "closure_starts", "neighbor_closure_count", "closure_duration_days"])
            .withColumn("road_closed", (F.col("closure_count") > 0).cast("int")))
    return df


def quality_checks(df: DataFrame) -> dict:
    feats = [c for c in feature_columns(CFG.horizon_hours) if c not in ("borough_idx", "service_idx")]
    n = df.count()
    n_keys = df.select(*KEY).distinct().count()
    nulls = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in feats + [LABEL]]).first().asDict()
    report = {
        "rows": n, "unique_keys": n_keys, "duplicate_keys": n - n_keys,
        "services": {r["service"]: r["count"] for r in df.groupBy("service").count().collect()},
        "hour_range": [str(x) for x in df.agg(F.min("hour_ts"), F.max("hour_ts")).first()],
        "zero_pickup_share": df.filter(F.col(LABEL) == 0).count() / max(n, 1),
        "weather_coverage": 1 - (nulls["temperature"] or 0) / max(n, 1),
        "null_counts": {k: v for k, v in nulls.items() if v},
        "horizon_hours": CFG.horizon_hours,
    }
    write_json(report, CFG.reports_dir / "gold_quality.json")
    if report["duplicate_keys"]:
        raise ValueError(f"gold table has {report['duplicate_keys']} duplicate keys")
    if report["weather_coverage"] < 0.99:
        log.warning("weather joined for only %.1f%% of rows", 100 * report["weather_coverage"])
    return report


def main() -> None:
    spark = get_spark("gold")
    df = build(spark)
    out = str(CFG.gold / "demand")
    (df.withColumn("year_p", F.year("hour_ts")).withColumn("month_p", F.month("hour_ts"))
       .repartition("service", "year_p", "month_p")
       .write.mode("overwrite").partitionBy("service", "year_p", "month_p").parquet(out))
    report = quality_checks(spark.read.parquet(out))
    log.info("gold: %s rows, hours %s, zero-pickup share %.1f%%", f"{report['rows']:,}",
             report["hour_range"], 100 * report["zero_pickup_share"])
    spark.stop()


if __name__ == "__main__":
    main()
