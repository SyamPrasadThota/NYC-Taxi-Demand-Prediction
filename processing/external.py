"""Clean the external datasets and bring them to the grain they are joined at.

  weather   -> silver/weather_hourly.parquet       one row per NYC local hour
  holidays  -> ref/holidays.parquet                one row per calendar date
  events    -> silver/events_borough_hourly        one row per (borough, hour) with active events
  permits   -> silver/closures_zone_daily          one row per (taxi zone, day) with road-work closures

Why closures come from Street Construction Permits (tqtj-sjs8): the "Street Closures by
Intersection" dataset only lists closures active today (~1,200 rows), so it cannot cover
2022-2025. Permits carry planned work start/end dates and a geometry we can place in a zone.

Event locations are free text without coordinates, so events are joined at borough level.

Lists of event / permit types are written to reports/ so the team can tune the filters below.
    python -m processing.external
"""
from __future__ import annotations

import os
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyspark.sql import functions as F

from common.config import CFG
from common.io import log
from common.spark import get_spark

# --- filters (override with env vars after looking at reports/*_types.csv) --------------
EXCLUDE_EVENT_TYPES = [s.strip().lower() for s in os.environ.get(
    "EXCLUDE_EVENT_TYPES",
    "Production Event,Sport - Youth,Sport - Adult,Farmers Market,Religious Event,Construction,"
    "Theater Load in and Load Outs").split(",")]
MAJOR_EVENT_TYPES = [s.strip().lower() for s in os.environ.get(
    "MAJOR_EVENT_TYPES", "Parade,Street Festival,Athletic Race / Tour,Special Event").split(",")]
# Default = full road closures only. A broader pattern (ROADWAY|CLOSURE|...) also matches "OCCUPANCY OF
# ROADWAY AS STIPULATED" (equipment in a lane), found on ~55% of zone-days, which hides any closure effect.
CLOSURE_PERMIT_REGEX = os.environ.get("CLOSURE_PERMIT_REGEX", r"FULL ROADWAY CLOSURE")
EXCLUDE_PERMIT_REGEX = os.environ.get("EXCLUDE_PERMIT_REGEX", r"SIDEWALK|CANOPY")

BOROUGH_FIX = {"MANHATTAN": "Manhattan", "BROOKLYN": "Brooklyn", "QUEENS": "Queens",
               "BRONX": "Bronx", "THE BRONX": "Bronx", "STATEN ISLAND": "Staten Island"}


# --------------------------------------------------------------------------- weather
def build_weather() -> pd.DataFrame:
    files = sorted((CFG.bronze / "weather").glob("weather_*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["hour_ts"] = pd.to_datetime(df["local_time"])
    # DST fall-back repeats one local hour: keep a single row per wall-clock hour
    df = df.drop_duplicates("hour_ts").sort_values("hour_ts")
    out = pd.DataFrame({
        "hour_ts": df["hour_ts"],
        "temperature": df["temperature_2m"], "humidity": df["relative_humidity_2m"],
        "precipitation": df["precipitation"], "rain": df["rain"], "snowfall": df["snowfall"],
        "wind_speed": df["wind_speed_10m"], "weather_code": df["weather_code"],
    })
    out["is_raining"] = (out["rain"] >= 0.1).astype(int)
    out["is_snowing"] = (out["snowfall"] > 0).astype(int)
    out["bad_weather"] = ((out["is_raining"] == 1) | (out["is_snowing"] == 1) | (out["wind_speed"] >= 40)).astype(int)
    out["extreme_temperature"] = ((out["temperature"] <= -5) | (out["temperature"] >= 32)).astype(int)
    # Spark reads pandas datetimes as UTC instants; our session is UTC so wall-clock is kept
    out["hour_ts"] = out["hour_ts"].astype("datetime64[us]")
    CFG.silver.mkdir(parents=True, exist_ok=True)
    out.to_parquet(CFG.silver / "weather_hourly.parquet", index=False)
    log.info("weather: %d hours, %.1f%% raining, %.1f%% snowing", len(out),
             100 * out["is_raining"].mean(), 100 * out["is_snowing"].mean())
    return out


# --------------------------------------------------------------------------- holidays
def build_holidays() -> pd.DataFrame:
    h = pd.read_csv(CFG.bronze / "holidays" / "holidays.csv", parse_dates=["date"])
    days = pd.DataFrame({"date": pd.date_range(f"{CFG.start_month}-01",
                                               pd.Period(CFG.end_month).end_time.normalize(), freq="D")})
    hol = set(h["date"].dt.normalize())
    observed = set(h.loc[h["is_observed"], "date"].dt.normalize())
    days["is_holiday"] = days["date"].isin(hol).astype(int)
    days["is_observed_holiday"] = days["date"].isin(observed).astype(int)
    days["is_holiday_eve"] = (days["date"] + pd.Timedelta(days=1)).isin(hol).astype(int)
    names = h.groupby(h["date"].dt.normalize())["holiday_name"].first()
    days["holiday_name"] = days["date"].map(names)
    days["date"] = days["date"].dt.date
    CFG.ref.mkdir(parents=True, exist_ok=True)
    days.to_parquet(CFG.ref / "holidays.parquet", index=False)
    log.info("holidays: %d holiday dates in range", int(days["is_holiday"].sum()))
    return days


# --------------------------------------------------------------------------- events
def build_events(spark) -> None:
    files = sorted(str(p) for p in (CFG.bronze / "events").glob("events_*.csv"))
    ev = spark.read.option("header", True).option("multiLine", True).option("escape", '"').csv(files)
    ev = (ev.withColumn("start_ts", F.to_timestamp(F.substring("start_date_time", 1, 19), "yyyy-MM-dd'T'HH:mm:ss"))
            .withColumn("end_ts", F.to_timestamp(F.substring("end_date_time", 1, 19), "yyyy-MM-dd'T'HH:mm:ss"))
            .withColumn("event_type_lc", F.lower(F.trim("event_type")))
            .withColumn("borough", F.initcap(F.trim("event_borough"))))
    # report of what exists, before filtering
    CFG.reports_dir.mkdir(parents=True, exist_ok=True)
    (ev.groupBy("event_type", "street_closure_type").count().orderBy(F.desc("count"))
       .toPandas().to_csv(CFG.reports_dir / "event_types.csv", index=False))

    ev = ev.filter(F.col("start_ts").isNotNull() & F.col("end_ts").isNotNull() & (F.col("end_ts") >= F.col("start_ts")))
    ev = ev.filter(~F.col("event_type_lc").isin(EXCLUDE_EVENT_TYPES))
    ev = ev.withColumn("duration_h", (F.unix_timestamp("end_ts") - F.unix_timestamp("start_ts")) / 3600)
    # multi-day permits (e.g. month-long plaza events) are background, not disruptions
    ev = ev.filter(F.col("duration_h") <= CFG.max_event_hours)
    ev = (ev.withColumn("is_major", (F.col("event_type_lc").isin(MAJOR_EVENT_TYPES)).cast("int"))
            .withColumn("is_full_closure", F.lower(F.coalesce("street_closure_type", F.lit(""))).contains("full").cast("int"))
            # one event_id can appear on several rows (one per location): count it once per hour
            .withColumn("hour_ts", F.explode(F.sequence(F.date_trunc("hour", "start_ts"),
                                                         F.date_trunc("hour", "end_ts"),
                                                         F.expr("interval 1 hour")))))
    agg = (ev.groupBy("borough", "hour_ts")
             .agg(F.countDistinct("event_id").alias("event_count"),
                  F.countDistinct(F.when(F.col("is_major") == 1, F.col("event_id"))).alias("event_major_count"),
                  F.countDistinct(F.when(F.col("is_full_closure") == 1, F.col("event_id"))).alias("event_full_closure_count"),
                  F.avg("duration_h").alias("event_duration_h")))
    agg.write.mode("overwrite").parquet(str(CFG.silver / "events_borough_hourly"))
    log.info("events: %d borough-hours with at least one event", agg.count())


# --------------------------------------------------------------------------- permits
def _geoms_to_zone(chunk: pd.DataFrame, zones: gpd.GeoDataFrame) -> pd.DataFrame:
    geoms = shapely.from_wkt(chunk["wkt"].fillna("").values, on_invalid="ignore")
    ok = ~shapely.is_missing(geoms) & ~shapely.is_empty(geoms)
    chunk, geoms = chunk[ok], geoms[ok]
    if chunk.empty:
        return chunk.assign(LocationID=pd.Series(dtype=int))
    pts = shapely.centroid(geoms)
    xs = shapely.get_x(pts)
    crs = "EPSG:4326" if np.nanmedian(np.abs(xs)) <= 180 else "EPSG:2263"
    g = gpd.GeoDataFrame(chunk.reset_index(drop=True), geometry=pts, crs=crs).to_crs(zones.crs)
    j = gpd.sjoin(g, zones, predicate="within", how="inner")
    return pd.DataFrame(j.drop(columns=["geometry", "index_right"]))


def build_closures(spark) -> None:
    zones = gpd.read_parquet(CFG.ref / "zone_shapes_2263.parquet")
    files = sorted((CFG.bronze / "permits").glob("permits_*.csv"))
    road_re = re.compile(CLOSURE_PERMIT_REGEX, re.I)
    excl_re = re.compile(EXCLUDE_PERMIT_REGEX, re.I) if EXCLUDE_PERMIT_REGEX else None
    type_counts: dict[str, int] = {}
    parts = []
    for f in files:
        for chunk in pd.read_csv(f, dtype=str, chunksize=250_000):
            for t, n in chunk["permittypedesc"].fillna("<blank>").value_counts().items():
                type_counts[t] = type_counts.get(t, 0) + int(n)
            t = chunk["permittypedesc"].fillna("")
            keep = t.str.contains(road_re)
            if excl_re is not None:
                keep &= ~t.str.contains(excl_re)
            chunk = chunk[keep]
            chunk = chunk.assign(
                start=pd.to_datetime(chunk["issuedworkstartdate"].str[:10], errors="coerce"),
                end=pd.to_datetime(chunk["issuedworkenddate"].str[:10], errors="coerce"))
            chunk = chunk.dropna(subset=["start", "end"])
            chunk = chunk[chunk["end"] >= chunk["start"]]
            chunk["duration_days"] = (chunk["end"] - chunk["start"]).dt.days + 1
            # long-term work (months of scaffolding) is a background condition, not a closure event
            chunk = chunk[chunk["duration_days"] <= CFG.max_closure_days]
            z = _geoms_to_zone(chunk[["permitnumber", "permittypedesc", "start", "end", "duration_days", "wkt"]], zones)
            parts.append(z.drop(columns=["wkt"]))
    pd.Series(type_counts, name="count").sort_values(ascending=False).rename_axis("permittypedesc") \
      .reset_index().to_csv(CFG.reports_dir / "permit_types.csv", index=False)
    permits = pd.concat(parts, ignore_index=True).drop_duplicates("permitnumber")
    permits["start"] = permits["start"].dt.date
    permits["end"] = permits["end"].dt.date
    log.info("permits: %d short road-work permits placed in taxi zones", len(permits))

    p = spark.createDataFrame(permits[["permitnumber", "permittypedesc", "LocationID", "start", "end", "duration_days"]])
    daily = (p.withColumn("date", F.explode(F.sequence(F.col("start"), F.col("end"))))
              .groupBy(F.col("LocationID").cast("int").alias("pu_zone"), "date")
              .agg(F.count("*").alias("closure_count"),
                   F.sum((F.col("date") == F.col("start")).cast("int")).alias("closure_starts"),
                   F.avg("duration_days").alias("closure_duration_days")))
    nb = spark.read.parquet(str(CFG.ref / "zone_neighbors.parquet")) \
        .select(F.col("LocationID").cast("int").alias("pu_zone"), F.col("neighbor_id").cast("int").alias("nb"))
    nbc = (daily.select(F.col("pu_zone").alias("nb"), "date", "closure_count")
               .join(nb, "nb").groupBy("pu_zone", "date")
               .agg(F.sum("closure_count").alias("neighbor_closure_count")))
    out = daily.join(nbc, ["pu_zone", "date"], "full_outer").fillna(0, ["closure_count", "closure_starts", "neighbor_closure_count"])
    out.write.mode("overwrite").parquet(str(CFG.silver / "closures_zone_daily"))
    s = out.agg(F.count("*"), F.avg("closure_count")).first()
    log.info("closures: %d zone-days with own or neighbouring closures", s[0])


def main() -> None:
    build_weather()
    build_holidays()
    spark = get_spark("external")
    build_events(spark)
    build_closures(spark)
    spark.stop()


if __name__ == "__main__":
    main()
