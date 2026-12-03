"""Single source of truth for feature names, shared by the gold builder, training and the API."""
from __future__ import annotations

LABEL = "pickup_count"
KEY = ["service", "pu_zone", "hour_ts"]


def lag_hours(horizon: int) -> list[int]:
    """Point lags that are already known `horizon` hours before the target hour."""
    return [k for k in (1, 2, 3, 24, 48, 168) if k >= horizon]


def same_hour_day_lags(horizon: int) -> list[int]:
    """Same hour on each of the previous 7 days (only those known at forecast time)."""
    return [24 * d for d in range(1, 8) if 24 * d >= horizon]


SAME_HOUR_WEEK_LAGS = [168, 336, 504, 672]   # same weekday & hour, previous 4 weeks


def feature_groups(horizon: int) -> dict[str, list[str]]:
    return {
        "time": ["hour", "day_of_week", "month", "is_weekend", "season", "rush_hour"],
        "calendar": ["is_holiday", "is_holiday_eve", "is_observed_holiday"],
        "location": ["pu_zone", "borough_idx", "service_idx", "area_sqmi", "centroid_lat", "centroid_lon"],
        "history": [f"lag_{k}h" for k in lag_hours(horizon)]
                   + ["rolling_24h_mean", "rolling_7d_same_hour_mean", "same_hour_4w_mean",
                      "rolling_7d_avg_distance", "rolling_7d_avg_duration", "rolling_7d_avg_fare"],
        "weather": ["temperature", "precipitation", "snowfall", "wind_speed", "humidity", "weather_code",
                    "is_raining", "is_snowing", "bad_weather", "extreme_temperature"],
        "events": ["event_count", "event_major_count", "event_full_closure_count", "event_active"],
        "closures": ["closure_count", "closure_starts", "road_closed", "closure_duration_days",
                     "neighbor_closure_count"],
    }


ABLATIONS = {
    "full": [],
    "no_external": ["weather", "events", "closures"],
    "no_events_closures": ["events", "closures"],
}


def feature_columns(horizon: int, drop_groups: list[str] | None = None) -> list[str]:
    groups = feature_groups(horizon)
    cols: list[str] = []
    for g, names in groups.items():
        if drop_groups and g in drop_groups:
            continue
        cols += names
    return cols


# categorical columns are indexed inside the Spark ML pipeline
CATEGORICAL = {"borough": "borough_idx", "service": "service_idx"}

# Spark's tree models refuse empty (null/NaN) inputs. Some are legitimately empty - e.g. a quiet zone
# with no trips in the previous 7 days has no average fare - so they are filled with this marker,
# which the trees can treat as "no data" (all real values of these features are >= 0).
MISSING_VALUE = -1.0
