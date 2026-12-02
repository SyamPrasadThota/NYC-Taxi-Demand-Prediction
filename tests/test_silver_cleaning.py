"""Cleaning rules remove exactly the bad rows and map every TLC schema to the common one."""
from datetime import datetime

from pyspark.sql import types as T

from processing.silver_trips import clean, standardise

YELLOW = T.StructType([
    T.StructField("tpep_pickup_datetime", T.TimestampType()),
    T.StructField("tpep_dropoff_datetime", T.TimestampType()),
    T.StructField("PULocationID", T.IntegerType()),
    T.StructField("DOLocationID", T.IntegerType()),
    T.StructField("trip_distance", T.DoubleType()),
    T.StructField("fare_amount", T.DoubleType()),
    T.StructField("passenger_count", T.DoubleType()),
])


def row(pu=datetime(2025, 3, 2, 10, 0), mins=12, zone=161, dist=2.0, fare=12.0, pax=1.0):
    from datetime import timedelta
    return (pu, pu + timedelta(minutes=mins), zone, 230, dist, fare, pax)


def test_clean_rules(spark):
    rows = [row(), row(pu=datetime(2025, 3, 2, 11)),         # 2 good
            row(),                                           # exact duplicate of the first
            row(mins=-5),                                    # dropoff before pickup
            row(zone=264),                                   # unknown zone
            row(dist=0.0),                                   # zero distance
            row(fare=-3.0),                                  # negative fare
            row(pax=12.0),                                   # too many passengers
            row(pu=datetime(2024, 12, 31, 23, 50))]          # belongs to another month's file
    df = standardise(spark.createDataFrame(rows, YELLOW), "yellow")
    kept, counts = clean(df, 2025, 3)
    assert kept.count() == 2
    assert counts["duplicate"] == 1
    assert counts["kept"] == 2
    for reason in ("bad_duration", "invalid_pickup_zone", "bad_distance", "bad_fare", "bad_passengers",
                   "outside_file_month"):
        assert counts[reason] == 1, reason
    assert set(kept.columns) >= {"service", "pickup_ts", "dropoff_ts", "pu_zone", "do_zone", "trip_distance",
                                 "duration_min", "fare", "passengers"}


def test_fhvhv_schema_and_nanosecond_timestamps(spark):
    """HVFHV files have different names, no passenger count, and may hold ns timestamps (read as long)."""
    ns = int(datetime(2025, 3, 2, 10, 0).timestamp() * 1e9)
    schema = T.StructType([T.StructField("pickup_datetime", T.LongType()),
                           T.StructField("dropoff_datetime", T.LongType()),
                           T.StructField("PULocationID", T.LongType()), T.StructField("DOLocationID", T.LongType()),
                           T.StructField("trip_miles", T.DoubleType()), T.StructField("base_passenger_fare", T.DoubleType())])
    df = spark.createDataFrame([(ns, ns + 15 * 60 * 10**9, 161, 230, 3.1, 20.0)], schema)
    out = standardise(df, "fhvhv").first()
    assert out["pickup_ts"] == datetime(2025, 3, 2, 10, 0)
    assert out["passengers"] is None and out["service"] == "fhvhv"
