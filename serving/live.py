"""Inputs for hours that are not in the downloaded data.

  * live   (up to LIVE_WINDOW_DAYS = 16 days ahead, or a past date outside the data):
             weather  - Open-Meteo forecast API (or the archive API for older past dates)
             events   - NYC Open Data permitted events: current list (tvpp-9vvx) + historical (bkfu-528j)
             closures - NYC Open Data street construction permits (tqtj-sjs8), placed in taxi zones
  * manual (further ahead): the user must enter events and closures; weather is either typed in
             or the "typical" weather for that month and hour over the previous 5 years.

Every fetch is cached for a few hours and never raises: on failure it returns None plus an
error message, and the API tells the user which inputs could not be fetched.
The same filters as the training pipeline (processing/external.py) are applied, so live counts
mean the same thing as the counts the model learned from.
"""
from __future__ import annotations

import io
import os
import re
import time
from datetime import date, timedelta
from zoneinfo import ZoneInfo

import geopandas as gpd
import numpy as np
import pandas as pd

from common.config import CFG
from common.io import http_get, log
from ingest.download import EVENT_COLS, EVENTS_ID, OPEN_METEO_URL, PERMIT_COLS, PERMITS_ID, SOCRATA, WEATHER_VARS
from processing.external import (CLOSURE_PERMIT_REGEX, EXCLUDE_EVENT_TYPES, EXCLUDE_PERMIT_REGEX, MAJOR_EVENT_TYPES,
                                 _geoms_to_zone)

LIVE_WINDOW_DAYS = int(os.environ.get("LIVE_WINDOW_DAYS", "16"))     # Open-Meteo forecasts reach 16 days
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
EVENTS_CURRENT_ID = "tvpp-9vvx"            # "NYC Permitted Event Information": events in the next month
NYC = ZoneInfo("America/New_York")
CACHE_TTL_S = int(os.environ.get("LIVE_CACHE_SECONDS", str(3 * 3600)))
MAX_PERMIT_ROWS = int(os.environ.get("LIVE_MAX_PERMIT_ROWS", "200000"))
TYPICAL_WEATHER_YEARS = 5
_cache: dict = {}


def now_nyc() -> pd.Timestamp:
    return pd.Timestamp.now(tz=NYC).tz_localize(None)


def live_window_end() -> pd.Timestamp:
    return now_nyc() + pd.Timedelta(days=LIVE_WINDOW_DAYS)


def _cached(key, fn):
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < CACHE_TTL_S:
        return hit[1]
    value = fn()
    if value[0] is not None:            # don't cache failures
        _cache[key] = (time.time(), value)
    return value


def _socrata(dataset: str, select: list[str], where: str, limit: int = 50_000, max_rows: int = 200_000) -> pd.DataFrame:
    headers = {"X-App-Token": os.environ["SOCRATA_APP_TOKEN"]} if os.environ.get("SOCRATA_APP_TOKEN") else {}
    pages, offset = [], 0
    while offset < max_rows:
        params = {"$select": ",".join(select), "$where": where, "$order": ":id", "$limit": limit, "$offset": offset}
        text = http_get(SOCRATA.format(dataset=dataset), params=params, headers=headers, retries=2, timeout=60).text
        page = pd.read_csv(io.StringIO(text), dtype=str)
        pages.append(page)
        if len(page) < limit:
            break
        offset += limit
    return pd.concat(pages, ignore_index=True) if pages else pd.DataFrame(columns=select)


# --------------------------------------------------------------------------- weather
def _weather_frame(payload: dict) -> pd.DataFrame:
    df = pd.DataFrame(payload["hourly"]).rename(columns={"time": "local_time"})
    df["hour_ts"] = pd.to_datetime(df["local_time"])
    return df.drop_duplicates("hour_ts")


def _to_model_weather(row) -> dict:
    return {"temperature": float(row["temperature_2m"]), "humidity": float(row["relative_humidity_2m"]),
            "precipitation": float(row["precipitation"]), "snowfall": float(row["snowfall"]),
            "wind_speed": float(row["wind_speed_10m"]), "weather_code": float(row["weather_code"])}


def weather_for_hour(ts: pd.Timestamp) -> tuple[dict | None, str]:
    """Forecast (or recent/old observed) weather for one NYC local hour."""
    day = ts.date()
    recent = day >= (now_nyc() - pd.Timedelta(days=60)).date()
    url, label = (FORECAST_URL, "live weather forecast (Open-Meteo)") if recent else \
                 (OPEN_METEO_URL, "recorded weather (Open-Meteo archive)")

    def fetch():
        try:
            params = {"latitude": CFG.weather_lat, "longitude": CFG.weather_lon, "hourly": ",".join(WEATHER_VARS),
                      "timezone": "America/New_York", "start_date": day.isoformat(), "end_date": day.isoformat()}
            return _weather_frame(http_get(url, params=params, retries=2, timeout=30).json()), ""
        except Exception as e:
            log.warning("weather fetch failed: %s", e)
            return None, f"weather service unavailable ({type(e).__name__})"

    df, err = _cached(("weather", day), fetch)
    if df is None:
        return None, err
    row = df[df["hour_ts"] == ts]
    if row.empty or row.iloc[0][["temperature_2m", "precipitation"]].isna().any():
        return None, "no weather value for that hour yet"
    return _to_model_weather(row.iloc[0]), label


def typical_weather(ts: pd.Timestamp) -> tuple[dict, str]:
    """'Typical' weather for this month and hour: average temperature/wind/humidity and the median
    (i.e. usually zero) rain and snow over the previous 5 years, plus how often it rained."""
    month = ts.month

    def fetch():
        frames = []
        try:
            for y in range(ts.year - TYPICAL_WEATHER_YEARS, ts.year):
                start = date(y, month, 1)
                end = (pd.Timestamp(start) + pd.offsets.MonthEnd(0)).date()
                if end >= (now_nyc() - pd.Timedelta(days=6)).date():
                    continue
                params = {"latitude": CFG.weather_lat, "longitude": CFG.weather_lon,
                          "hourly": ",".join(WEATHER_VARS), "timezone": "America/New_York",
                          "start_date": start.isoformat(), "end_date": end.isoformat()}
                frames.append(_weather_frame(http_get(OPEN_METEO_URL, params=params, retries=2, timeout=60).json()))
            return (pd.concat(frames) if frames else None), ""
        except Exception as e:
            log.warning("typical weather fetch failed: %s", e)
            return None, str(e)

    df, _ = _cached(("typical", month, ts.year), fetch)
    source = f"typical weather for {ts:%B} (average of {TYPICAL_WEATHER_YEARS} previous years, Open-Meteo)"
    if df is None:   # fall back to whatever weather was downloaded for training
        df = pd.read_parquet(CFG.silver / "weather_hourly.parquet").rename(columns={
            "temperature": "temperature_2m", "humidity": "relative_humidity_2m", "wind_speed": "wind_speed_10m"})
        source = f"typical weather for {ts:%B} from the downloaded data (online history unavailable)"
        if not (df["hour_ts"].dt.month == month).any():
            source = "average weather of the downloaded data (no data for this month)"
            month = None
    if month is not None:
        df = df[df["hour_ts"].dt.month == month]
    h = df[df["hour_ts"].dt.hour == ts.hour]
    out = {"temperature": float(h["temperature_2m"].mean()), "humidity": float(h["relative_humidity_2m"].mean()),
           "precipitation": float(h["precipitation"].median()), "snowfall": float(h["snowfall"].median()),
           "wind_speed": float(h["wind_speed_10m"].mean()),
           "weather_code": float(h["weather_code"].mode().iloc[0]) if not h["weather_code"].mode().empty else 0.0}
    out["share_rainy_hours"] = float((h["precipitation"] >= 0.1).mean())
    out["share_snowy_hours"] = float((h["snowfall"] > 0).mean())
    return out, source


# --------------------------------------------------------------------------- events
def _parse_ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(str).str[:19], format="%Y-%m-%dT%H:%M:%S", errors="coerce")


def events_by_borough(ts: pd.Timestamp) -> tuple[pd.DataFrame | None, str]:
    """Events active during this hour, counted per borough exactly like processing/external.py."""
    day = ts.date()

    def fetch():
        lo, hi = f"{day}T00:00:00", f"{day}T23:59:59"
        where = f"start_date_time <= '{hi}' AND end_date_time >= '{lo}'"
        frames, errors = [], []
        for ds_id in (EVENTS_CURRENT_ID, EVENTS_ID):
            try:
                frames.append(_socrata(ds_id, EVENT_COLS, where))
            except Exception as e:
                errors.append(f"{ds_id}: {type(e).__name__}")
        if not frames:
            return None, "events service unavailable (" + "; ".join(errors) + ")"
        return pd.concat(frames, ignore_index=True), ""

    ev, err = _cached(("events", day), fetch)
    if ev is None:
        return None, err
    ev = ev.copy()
    ev["start"], ev["end"] = _parse_ts(ev["start_date_time"]), _parse_ts(ev["end_date_time"])
    ev = ev.dropna(subset=["start", "end"])
    ev = ev[(ev["end"] >= ev["start"]) & ~ev["event_type"].fillna("").str.strip().str.lower().isin(EXCLUDE_EVENT_TYPES)]
    ev = ev[(ev["end"] - ev["start"]) <= pd.Timedelta(hours=CFG.max_event_hours)]
    ev = ev[(ev["start"].dt.floor("h") <= ts) & (ev["end"].dt.floor("h") >= ts)]
    ev["borough"] = ev["event_borough"].fillna("").str.strip().str.title()
    ev["major"] = ev["event_type"].fillna("").str.strip().str.lower().isin(MAJOR_EVENT_TYPES)
    ev["full"] = ev["street_closure_type"].fillna("").str.lower().str.contains("full")
    ev = ev.drop_duplicates(["event_id", "borough"])
    out = ev.groupby("borough").agg(event_count=("event_id", "nunique"),
                                    event_major_count=("major", "sum"),
                                    event_full_closure_count=("full", "sum")).reset_index()
    return out, "NYC permitted events (NYC Open Data, live)"


# --------------------------------------------------------------------------- closures
def _like_terms(regex: str) -> list[str]:
    """'ROADWAY|CLOSURE' -> ['ROADWAY', 'CLOSURE'] if the pattern is a plain list of words."""
    if not regex or re.search(r"[\\.^$*+?()\[\]{}]", regex):
        return []
    return [t.strip().upper().replace("'", "''") for t in regex.split("|") if t.strip()]


def permit_where(day: date) -> str:
    where = f"issuedworkstartdate <= '{day}T23:59:59' AND issuedworkenddate >= '{day}T00:00:00'"
    inc = _like_terms(CLOSURE_PERMIT_REGEX)
    if inc:
        where += " AND (" + " OR ".join(f"upper(permittypedesc) like '%{t}%'" for t in inc) + ")"
    for t in _like_terms(EXCLUDE_PERMIT_REGEX):
        where += f" AND NOT upper(permittypedesc) like '%{t}%'"
    return where


def count_closures(permits: pd.DataFrame, day: date, zones: gpd.GeoDataFrame,
                   neighbors: pd.DataFrame) -> pd.DataFrame:
    """Same rules as training: road-work permit types, <= 30 days long, placed in a zone by geometry."""
    p = permits.copy()
    t = p["permittypedesc"].fillna("")
    keep = t.str.contains(CLOSURE_PERMIT_REGEX, case=False, regex=True)
    if EXCLUDE_PERMIT_REGEX:
        keep &= ~t.str.contains(EXCLUDE_PERMIT_REGEX, case=False, regex=True)
    p = p[keep]
    p["start"] = pd.to_datetime(p["issuedworkstartdate"].str[:10], errors="coerce")
    p["end"] = pd.to_datetime(p["issuedworkenddate"].str[:10], errors="coerce")
    p = p.dropna(subset=["start", "end"])
    d = pd.Timestamp(day)
    p = p[(p["start"] <= d) & (p["end"] >= d)]
    p["duration_days"] = (p["end"] - p["start"]).dt.days + 1
    p = p[p["duration_days"] <= CFG.max_closure_days].drop_duplicates("permitnumber")
    z = _geoms_to_zone(p[["permitnumber", "start", "end", "duration_days", "wkt"]], zones) if len(p) else pd.DataFrame()
    all_zones = pd.Index(zones["LocationID"].astype(int), name="pu_zone")
    if z.empty:
        out = pd.DataFrame(index=all_zones).assign(closure_count=0, closure_starts=0, closure_duration_days=0.0)
    else:
        z["is_start"] = (z["start"] == d).astype(int)
        g = z.groupby(z["LocationID"].astype(int)).agg(closure_count=("permitnumber", "count"),
                                                       closure_starts=("is_start", "sum"),
                                                       closure_duration_days=("duration_days", "mean"))
        out = g.reindex(all_zones, fill_value=0)
    out = out.reset_index()
    return add_neighbor_counts(out, neighbors)


def add_neighbor_counts(closures: pd.DataFrame, neighbors: pd.DataFrame) -> pd.DataFrame:
    """neighbor_closure_count = sum of closure_count over the zones that touch each zone."""
    c = closures.set_index("pu_zone")["closure_count"]
    nb = neighbors.assign(c=neighbors["neighbor_id"].map(c).fillna(0))
    sums = nb.groupby("LocationID")["c"].sum()
    closures = closures.copy()
    closures["neighbor_closure_count"] = closures["pu_zone"].map(sums).fillna(0)
    return closures


def closures_by_zone(day: date, zones: gpd.GeoDataFrame, neighbors: pd.DataFrame) -> tuple[pd.DataFrame | None, str]:
    def fetch():
        try:
            df = _socrata(PERMITS_ID, PERMIT_COLS, permit_where(day), max_rows=MAX_PERMIT_ROWS)
            return df, ""
        except Exception as e:
            log.warning("permits fetch failed: %s", e)
            return None, f"road-work permits service unavailable ({type(e).__name__})"

    permits, err = _cached(("permits", day), fetch)
    if permits is None:
        return None, err
    if len(permits) and permits["wkt"].isna().all():
        # NYC stopped publishing permit locations in July 2025: permits exist but can't be placed in zones
        return None, (f"{len(permits):,} road-work permits found, but NYC no longer publishes their "
                      "locations (since July 2025)")
    return count_closures(permits, day, zones, neighbors), "NYC street construction permits (NYC Open Data, live)"
