"""Feature lists must never use information newer than the forecast horizon."""
import re

import pytest

from features.definitions import ABLATIONS, feature_columns, lag_hours, same_hour_day_lags


@pytest.mark.parametrize("horizon", [1, 3, 24])
def test_no_lag_shorter_than_horizon(horizon):
    for col in feature_columns(horizon):
        m = re.fullmatch(r"lag_(\d+)h", col)
        if m:
            assert int(m.group(1)) >= horizon, col
    assert all(k >= horizon for k in lag_hours(horizon))
    assert all(k >= horizon for k in same_hour_day_lags(horizon))


def test_trip_characteristics_are_lagged_only():
    """Same-hour averages (avg_fare etc.) are computed from the target hour's trips -> leakage."""
    cols = feature_columns(24)
    assert not {"avg_distance", "avg_duration", "avg_fare", "avg_passengers", "pickup_count"} & set(cols)


def test_ablations_drop_their_groups():
    full = set(feature_columns(24))
    for name, groups in ABLATIONS.items():
        cols = set(feature_columns(24, groups))
        if groups:
            assert cols < full
            assert "temperature" not in cols if "weather" in groups else True
            assert "closure_count" not in cols if "closures" in groups else True


def test_model_trains_when_a_zone_had_no_trips_last_week(spark):
    """Quiet zones have empty 7-day averages; training must fill them instead of crashing."""
    from pyspark.sql import functions as F

    from features.definitions import CATEGORICAL, MISSING_VALUE
    from ml.train import build_pipeline
    feats = feature_columns(24)
    numeric = [c for c in feats if c not in CATEGORICAL.values()]
    rows = [{**{c: float(i % 5) for c in numeric}, "borough": "Bronx", "service": "green", "label": float(i % 3)}
            for i in range(40)]
    df = spark.createDataFrame(rows)
    df = df.withColumn("rolling_7d_avg_fare", F.when(F.col("hour") > 2, F.col("rolling_7d_avg_fare")))  # some nulls
    df = df.fillna(MISSING_VALUE, subset=numeric)        # exactly what ml/train.py does
    import os
    os.environ["GBT_MAX_ITER"] = "2"
    model = build_pipeline(feats).fit(df)
    assert model.transform(df).count() == 40
