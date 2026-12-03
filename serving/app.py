"""FastAPI service for the demand model.

    uvicorn serving.app:app --port 8000          (docs at http://localhost:8000/docs)

The Spark ML PipelineModel is loaded once at start-up, from the MLflow registry
(models:/nyc_taxi_demand@champion) or, if that is unavailable, from models/gbt_full.

Three modes, chosen from the requested hour:
  * historical - the hour is in the gold table: recorded weather, events and closures are used and
                 the actual pickups are returned for comparison.
  * live       - up to 16 days ahead (or a past date outside the data): weather, events and road-work
                 closures are fetched online (serving/live.py).
  * manual     - further ahead: the caller must give events and closures for every borough; weather is
                 typed in or the typical weather for that month (average of the previous 5 years).
In every mode the caller can override weather and per-borough events / closures ("what if?").
Recent-demand features always come from the data: the last 4 weeks for the same zone, weekday and hour.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Literal

import geopandas as gpd
import pandas as pd
import pyarrow.dataset as ds
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pyspark.sql import Row

from common.config import CFG
from common.io import log
from common.spark import get_spark
from features.definitions import CATEGORICAL, LABEL, MISSING_VALUE
from serving import live

STATE: dict = {}
WEATHER_FIELDS = ("temperature", "precipitation", "snowfall", "wind_speed", "humidity")
EVENT_COLS = ("event_count", "event_major_count", "event_full_closure_count")
CLOSURE_COLS = ("closure_count", "closure_starts", "closure_duration_days", "neighbor_closure_count")
ASSUMED_CLOSURE_DAYS = 7.0     # duration used when the user types in closures


# --------------------------------------------------------------------------- loading
def load_model():
    source = os.environ.get("MODEL_SOURCE", "auto")
    if source in ("auto", "mlflow"):
        try:
            import mlflow
            import mlflow.spark
            mlflow.set_tracking_uri(CFG.mlflow_uri)
            uri = os.environ.get("MODEL_URI", f"models:/{CFG.model_name}@champion")
            return mlflow.spark.load_model(uri), uri
        except Exception as e:
            if source == "mlflow":
                raise
            log.warning("MLflow model not available (%s); falling back to models/gbt_full", e)
    from pyspark.ml import PipelineModel
    return PipelineModel.load("models/gbt_full"), "models/gbt_full"


def gold_dataset():
    return ds.dataset(str(CFG.gold / "demand"), format="parquet", partitioning="hive")


def load_recent_profile(meta_features: list[str]) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Mean of every history feature for the last 4 weeks, per service/zone/weekday/hour."""
    d = gold_dataset()
    hours = d.to_table(columns=["hour_ts"]).column("hour_ts").to_pandas()
    first, last = hours.min(), hours.max()
    hist_cols = [c for c in meta_features if c.startswith(("lag_", "rolling_", "same_hour"))]
    t = d.to_table(filter=ds.field("hour_ts") > last - pd.Timedelta(days=28),
                   columns=["service", "pu_zone", "day_of_week", "hour", LABEL, *hist_cols]).to_pandas()
    t["service"] = t["service"].astype(str)
    prof = t.groupby(["service", "pu_zone", "day_of_week", "hour"], as_index=False).mean(numeric_only=True)
    return prof, first, last


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["spark"] = get_spark("api")
    STATE["model"], STATE["model_uri"] = load_model()
    with open("models/gbt_full_meta.json") as f:
        STATE["meta"] = json.load(f)
    STATE["features"] = STATE["meta"]["features"]
    STATE["zones"] = pd.read_parquet(CFG.ref / "zones.parquet")
    STATE["zone_shapes"] = gpd.read_parquet(CFG.ref / "zone_shapes_2263.parquet")
    STATE["neighbors"] = pd.read_parquet(CFG.ref / "zone_neighbors.parquet")
    STATE["profile"], STATE["data_start"], STATE["data_end"] = load_recent_profile(STATE["features"])
    STATE["services"] = sorted(STATE["profile"]["service"].unique())
    STATE["holidays"] = pd.read_parquet(CFG.ref / "holidays.parquet").set_index("date")
    log.info("API ready: model %s, services %s, data %s .. %s", STATE["model_uri"], STATE["services"],
             STATE["data_start"], STATE["data_end"])
    yield
    STATE["spark"].stop()


app = FastAPI(title="NYC Taxi Demand API", version="2.0", lifespan=lifespan)


# --------------------------------------------------------------------------- schemas
class BoroughInputs(BaseModel):
    major_events: int | None = Field(None, ge=0, description="parades, festivals, races active that hour")
    other_events: int | None = Field(None, ge=0, description="other permitted street events active that hour")
    road_closures_per_zone: float | None = Field(None, ge=0, description="road-work closures per taxi zone that day")


class InputsRequest(BaseModel):
    datetime: dt.datetime = Field(..., examples=["2025-03-21T18:00:00"], description="NYC local time")
    service: str = Field("yellow", examples=["yellow"])


class ForecastRequest(InputsRequest):
    weather_source: Literal["auto", "manual", "typical"] = Field(
        "auto", description="auto = recorded (past) / live forecast (next 16 days) / typical (further ahead)")
    temperature: float | None = Field(None, description="°C")
    precipitation: float | None = Field(None, description="mm in the hour")
    snowfall: float | None = Field(None, description="cm in the hour")
    wind_speed: float | None = Field(None, description="km/h")
    humidity: float | None = None
    boroughs: dict[str, BoroughInputs] = Field(default_factory=dict,
                                               description="per-borough events / closures (required > 16 days ahead)")


class ZoneForecastRequest(ForecastRequest):
    zone_id: int = Field(..., examples=[161])


# --------------------------------------------------------------------------- base rows
def calendar_features(ts: pd.Timestamp) -> dict:
    d = ts.date()
    hol = STATE["holidays"]
    if d in hol.index:
        hol_vals = {c: int(hol.at[d, c]) for c in ("is_holiday", "is_observed_holiday", "is_holiday_eve")}
    else:      # outside the downloaded range: compute on the fly
        import holidays as hl
        cal = hl.country_holidays("US", subdiv="NY", years=[d.year, d.year + 1], observed=True)
        name = cal.get(d)
        hol_vals = {"is_holiday": int(name is not None),
                    "is_observed_holiday": int(bool(name) and "observed" in name.lower()),
                    "is_holiday_eve": int((d + dt.timedelta(days=1)) in cal)}
    m, dow = ts.month, ts.dayofweek + 1
    return {"hour": ts.hour, "day_of_week": dow, "month": m, "is_weekend": int(dow >= 6),
            "season": 1 if m in (12, 1, 2) else 2 if m in (3, 4, 5) else 3 if m in (6, 7, 8) else 4,
            "rush_hour": int(dow <= 5 and (7 <= ts.hour <= 9 or 16 <= ts.hour <= 19)), **hol_vals}


def weather_flags(w: dict) -> dict:
    snow = (w.get("snowfall") or 0) > 0
    rain = (w.get("precipitation") or 0) >= 0.1 and not snow
    t = w.get("temperature")
    return {"is_raining": int(rain), "is_snowing": int(snow),
            "bad_weather": int(rain or snow or (w.get("wind_speed") or 0) >= 40),
            "extreme_temperature": int(t is not None and (t <= -5 or t >= 32))}


def historical_rows(service: str, ts: pd.Timestamp, zone_ids: list[int] | None) -> pd.DataFrame:
    flt = ((ds.field("service") == service) & (ds.field("year_p") == ts.year) &
           (ds.field("month_p") == ts.month) & (ds.field("hour_ts") == ts))
    if zone_ids:
        flt = flt & ds.field("pu_zone").isin(zone_ids)
    try:
        t = gold_dataset().to_table(filter=flt).to_pandas()
    except Exception:
        return pd.DataFrame()
    t["service"] = t["service"].astype(str)
    return t


def profile_rows(service: str, ts: pd.Timestamp, zone_ids: list[int] | None) -> pd.DataFrame:
    """History features from the last 4 weeks of data + zone attributes + calendar for the hour."""
    p = STATE["profile"]
    p = p[(p["service"] == service) & (p["day_of_week"] == ts.dayofweek + 1) & (p["hour"] == ts.hour)]
    if zone_ids:
        p = p[p["pu_zone"].isin(zone_ids)]
    z = STATE["zones"].rename(columns={"LocationID": "pu_zone", "zone": "zone_name"})
    p = p.drop(columns=[LABEL]).merge(
        z[["pu_zone", "borough", "zone_name", "area_sqmi", "centroid_lat", "centroid_lon"]], on="pu_zone", how="left")
    for k, v in calendar_features(ts).items():
        p[k] = v
    return p


def resolve_mode(service: str, ts: pd.Timestamp, zone_ids: list[int] | None) -> tuple[pd.DataFrame, str]:
    if service not in STATE["services"]:
        raise HTTPException(422, f"No data for service '{service}'. Available: {STATE['services']}. "
                                 "Add it to SERVICES in the config and re-run the pipeline.")
    rows = historical_rows(service, ts, zone_ids)
    if not rows.empty:
        return rows, "historical"
    rows = profile_rows(service, ts, zone_ids)
    if rows.empty:
        raise HTTPException(404, "No data for that zone and service (the zone may be too quiet for this service).")
    return rows, ("live" if ts <= live.live_window_end() else "manual")


def mode_label(mode: str, ts: pd.Timestamp) -> str:
    if mode == "historical":
        return "Past hour in your data: recorded weather, events and road work are used, and the real count is shown."
    if mode == "live":
        if ts < STATE["data_start"] or ts < live.now_nyc():
            return "Date outside your data: real weather, events and road work are fetched online."
        return (f"Within the next {live.LIVE_WINDOW_DAYS} days: live weather forecast, upcoming events and "
                "planned road work are fetched online.")
    return (f"More than {live.LIVE_WINDOW_DAYS} days ahead: no live data exists yet, so events and road "
            "closures must be entered; weather can be typed in or set to the typical weather for the month.")


# --------------------------------------------------------------------------- base inputs per mode
def _zero_closures() -> pd.DataFrame:
    z = STATE["zones"]["LocationID"].astype(int)
    return pd.DataFrame({"pu_zone": z, "closure_count": 0.0, "closure_starts": 0.0,
                         "closure_duration_days": 0.0, "neighbor_closure_count": 0.0})


def historical_closures(day: dt.date, rows: pd.DataFrame) -> pd.DataFrame:
    try:
        c = pd.read_parquet(CFG.silver / "closures_zone_daily", filters=[("date", "==", day)])
        base = _zero_closures().set_index("pu_zone")
        c = c.set_index(c["pu_zone"].astype(int))[list(CLOSURE_COLS)]
        base.update(c)
        return base.reset_index()
    except Exception:
        return rows[["pu_zone", *CLOSURE_COLS]].copy()


def base_inputs(mode: str, ts: pd.Timestamp, rows: pd.DataFrame) -> dict:
    """Weather (city-wide), events (per borough) and closures (per zone) before any user changes."""
    out = {"sources": {}, "warnings": []}
    if mode == "historical":
        r = rows.iloc[0]
        out["weather"] = {k: float(r[k]) for k in (*WEATHER_FIELDS, "weather_code") if pd.notna(r.get(k))}
        out["sources"]["weather"] = "recorded weather (downloaded data)"
        ev = rows.groupby("borough")[list(EVENT_COLS)].max().reset_index()
        out["events"] = ev
        out["sources"]["events"] = "recorded permitted events (downloaded data)"
        out["closures"] = historical_closures(ts.date(), rows)
        out["sources"]["closures"] = "recorded road-work permits (downloaded data)"
        return out

    if mode == "live":
        w, src = live.weather_for_hour(ts)
        if w is None:
            w, tsrc = live.typical_weather(ts)
            out["warnings"].append(f"Live weather not available ({src}); using {tsrc}.")
            src = tsrc
        out["weather"], out["sources"]["weather"] = w, src

        ev, src = live.events_by_borough(ts)
        if ev is None:
            out["warnings"].append(f"Live events not available ({src}); assuming no events - enter them if you know.")
            ev, src = pd.DataFrame(columns=["borough", *EVENT_COLS]), "not available"
        out["events"], out["sources"]["events"] = ev, src

        cl, src = live.closures_by_zone(ts.date(), STATE["zone_shapes"], STATE["neighbors"])
        if cl is None:
            out["warnings"].append(f"Live road-work data not available ({src}); assuming no closures - enter them if you know.")
            cl, src = _zero_closures(), "not available"
        out["closures"], out["sources"]["closures"] = cl, src
        return out

    # manual
    out["weather"], out["sources"]["weather"] = live.typical_weather(ts)
    out["events"], out["sources"]["events"] = None, "must be entered"
    out["closures"], out["sources"]["closures"] = None, "must be entered"
    return out


def borough_summary(rows: pd.DataFrame, events: pd.DataFrame | None, closures: pd.DataFrame | None) -> list[dict]:
    z = STATE["zones"][["LocationID", "borough"]].rename(columns={"LocationID": "pu_zone"})
    out = []
    for b in sorted(rows["borough"].dropna().unique()):
        rec = {"borough": b, "zones_modelled": int((rows["borough"] == b).sum()),
               "major_events": None, "other_events": None, "road_closures_per_zone": None}
        if events is not None:
            e = events[events["borough"] == b]
            major = int(e["event_major_count"].sum()) if len(e) else 0
            rec["major_events"] = major
            rec["other_events"] = max(int(e["event_count"].sum()) - major, 0) if len(e) else 0
        if closures is not None:
            c = closures.merge(z, on="pu_zone")
            rec["road_closures_per_zone"] = round(float(c.loc[c["borough"] == b, "closure_count"].mean()), 2)
        out.append(rec)
    return out


# --------------------------------------------------------------------------- apply the request
def build_frame(req: ForecastRequest, zone_ids: list[int] | None):
    ts = pd.Timestamp(req.datetime).floor("h").tz_localize(None)
    rows, mode = resolve_mode(req.service, ts, zone_ids)
    base = base_inputs(mode, ts, rows)
    sources, warnings = dict(base["sources"]), list(base["warnings"])

    # ---- weather
    typed = {k: getattr(req, k) for k in WEATHER_FIELDS if getattr(req, k) is not None}
    if req.weather_source == "typical" or (req.weather_source == "auto" and mode == "manual" and not typed):
        weather, sources["weather"] = live.typical_weather(ts)
    else:
        weather = dict(base["weather"])
    if req.weather_source == "manual" or typed:
        if mode != "historical":   # anything the user left blank means "none", not the forecast value
            weather.update({"precipitation": 0.0, "snowfall": 0.0})
        weather.update(typed)
        sources["weather"] = "entered by user"
    weather = {k: v for k, v in weather.items() if not k.startswith("share_")}
    weather.setdefault("weather_code", 3.0 if (weather.get("precipitation") or 0) < 0.1 else 63.0)

    # ---- events (per borough) and closures (per zone)
    needed = sorted(rows["borough"].dropna().unique())
    events = base["events"].copy() if base["events"] is not None else pd.DataFrame(columns=["borough", *EVENT_COLS])
    closures = base["closures"].copy() if base["closures"] is not None else _zero_closures()
    if mode == "manual":
        missing = [b for b in needed if b not in req.boroughs or any(
            getattr(req.boroughs[b], f) is None for f in ("major_events", "other_events", "road_closures_per_zone"))]
        if missing:
            raise HTTPException(422, {"message": "This hour is more than "
                                      f"{live.LIVE_WINDOW_DAYS} days ahead, so events and road closures must be "
                                      "entered for every borough.", "missing_boroughs": missing})
    zone_borough = STATE["zones"].set_index("LocationID")["borough"]
    events_changed = closures_changed = False
    for b, inp in req.boroughs.items():
        if inp.major_events is not None or inp.other_events is not None:
            cur = events[events["borough"] == b]
            major = inp.major_events if inp.major_events is not None else int(cur["event_major_count"].sum())
            other = inp.other_events if inp.other_events is not None else \
                max(int(cur["event_count"].sum()) - int(cur["event_major_count"].sum()), 0)
            events = pd.concat([events[events["borough"] != b], pd.DataFrame(
                [{"borough": b, "event_count": major + other, "event_major_count": major,
                  "event_full_closure_count": major}])], ignore_index=True)   # assume major events close streets
            events_changed = True
        if inp.road_closures_per_zone is not None:
            in_b = closures["pu_zone"].map(zone_borough) == b
            v = float(inp.road_closures_per_zone)
            closures.loc[in_b, "closure_count"] = v
            closures.loc[in_b, "closure_starts"] = 0.0
            closures.loc[in_b, "closure_duration_days"] = ASSUMED_CLOSURE_DAYS if v > 0 else 0.0
            closures_changed = True
    if events_changed:
        sources["events"] = "entered by user" if mode == "manual" else sources["events"] + " + your changes"
    if closures_changed:
        closures = live.add_neighbor_counts(closures, STATE["neighbors"])
        sources["closures"] = "entered by user" if mode == "manual" else sources["closures"] + " + your changes"

    # ---- assemble model input
    df = rows.drop(columns=[c for c in (*WEATHER_FIELDS, "weather_code", *EVENT_COLS, *CLOSURE_COLS,
                                        "is_raining", "is_snowing", "bad_weather", "extreme_temperature")
                            if c in rows.columns]).copy()
    for k, v in {**weather, **weather_flags(weather)}.items():
        df[k] = v
    ev = events.groupby("borough")[list(EVENT_COLS)].sum().reset_index() if len(events) else events
    df = df.merge(ev, on="borough", how="left")
    df = df.merge(closures[["pu_zone", *CLOSURE_COLS]], on="pu_zone", how="left")
    df[list(EVENT_COLS) + list(CLOSURE_COLS)] = df[list(EVENT_COLS) + list(CLOSURE_COLS)].fillna(0).astype(float)
    df["event_active"] = (df["event_count"] > 0).astype(int)
    df["road_closed"] = (df["closure_count"] > 0).astype(int)
    df["predicted_pickups"] = run_model(df)
    ctx = {"mode": mode, "mode_label": mode_label(mode, ts), "hour": str(ts), "sources": sources,
           "warnings": warnings, "weather": {**{k: round(float(v), 2) for k, v in weather.items()},
                                             **weather_flags(weather)},
           "borough_inputs": borough_summary(rows, events, closures)}
    return df, ctx


def run_model(df: pd.DataFrame) -> pd.Series:
    feats = [f for f in STATE["features"] if f not in CATEGORICAL.values()]
    rows = []
    for rec in df[feats + list(CATEGORICAL)].to_dict("records"):
        rows.append(Row(**{k: (str(v) if k in CATEGORICAL else          # same fill as training
                               MISSING_VALUE if v is None or (isinstance(v, float) and math.isnan(v)) else float(v))
                           for k, v in rec.items()}))
    out = STATE["model"].transform(STATE["spark"].createDataFrame(rows)).select("log_prediction").collect()
    return pd.Series([max(math.expm1(r[0]), 0.0) for r in out], index=df.index)


# --------------------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    return {"status": "ok", "model": STATE.get("model_uri"), "services": STATE.get("services"),
            "data_from": str(STATE.get("data_start")), "data_until": str(STATE.get("data_end")),
            "live_window_days": live.LIVE_WINDOW_DAYS, "now_nyc": str(live.now_nyc().floor("min")),
            "horizon_hours": STATE.get("meta", {}).get("horizon_hours"), "synthetic_data": CFG.is_synthetic()}


@app.get("/zones")
def zones():
    z = STATE["zones"].rename(columns={"LocationID": "zone_id"})
    return z.where(pd.notnull(z), None).to_dict("records")


@app.post("/inputs")
def inputs(req: InputsRequest):
    """What the forecast would use for this hour, before any changes - for pre-filling a form."""
    ts = pd.Timestamp(req.datetime).floor("h").tz_localize(None)
    rows, mode = resolve_mode(req.service, ts, None)
    base = base_inputs(mode, ts, rows)
    typical = None
    if mode == "manual":
        typical = {k: round(v, 2) for k, v in base["weather"].items()}
    return {"mode": mode, "mode_label": mode_label(mode, ts), "hour": str(ts),
            "weather": {k: round(float(v), 2) for k, v in base["weather"].items()},
            "typical_weather": typical, "sources": base["sources"], "warnings": base["warnings"],
            "boroughs": borough_summary(rows, base["events"], base["closures"]),
            "required": ["boroughs"] if mode == "manual" else []}


@app.post("/forecast/zones")
def forecast_all_zones(req: ForecastRequest):
    df, ctx = build_frame(req, None)
    cols = ["pu_zone", "zone_name", "borough", "predicted_pickups"] + ([LABEL] if ctx["mode"] == "historical" else [])
    out = df[cols].rename(columns={"pu_zone": "zone_id", LABEL: "actual_pickups"})
    agg = {"predicted_pickups": "sum", **({"actual_pickups": "sum"} if "actual_pickups" in out else {})}
    by_b = out.groupby("borough", as_index=False).agg(agg).sort_values("predicted_pickups", ascending=False)
    return {**ctx, "service": req.service, "total_predicted": round(float(out["predicted_pickups"].sum()), 1),
            "total_actual": int(out["actual_pickups"].sum()) if "actual_pickups" in out else None,
            "by_borough": by_b.round(1).to_dict("records"), "zones": out.round(2).to_dict("records")}


@app.post("/forecast")
def forecast(req: ZoneForecastRequest):
    df, ctx = build_frame(req, [req.zone_id])
    r = df.iloc[0]
    actual = r.get(LABEL) if ctx["mode"] == "historical" else None
    return {**ctx, "zone_id": req.zone_id, "zone_name": r.get("zone_name"), "borough": r.get("borough"),
            "service": req.service, "predicted_pickups": round(float(r["predicted_pickups"]), 1),
            "actual_pickups": None if actual is None or pd.isna(actual) else int(actual),
            "same_hour_last_week": None if pd.isna(r.get("lag_168h")) else float(r.get("lag_168h"))}


@lru_cache
def _csv(name: str) -> list[dict]:
    path = CFG.marts / name
    if not path.exists():
        raise HTTPException(404, f"{name} not built yet - run `make analyze`")
    df = pd.read_csv(path)
    return df.where(pd.notnull(df), None).to_dict("records")


@app.get("/feature-importance")
def feature_importance(top: int = 20):
    return _csv("feature_importance_full.csv")[:top]


@app.get("/metrics")
def metrics():
    with open(CFG.marts / "metrics.json") as f:
        return json.load(f)


@app.get("/disruptions")
def disruptions():
    summary = json.loads((CFG.marts / "disruption_summary.json").read_text())
    return {"summary": summary, "closure_effect": _csv("closure_effect.csv"),
            "event_effect": _csv("event_effect.csv"), "weather_effect": _csv("weather_effect.csv"),
            "holiday_effect": _csv("holiday_effect.csv")}
