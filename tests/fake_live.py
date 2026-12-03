"""Offline stand-ins for the live web services (Open-Meteo, NYC Open Data), shaped like the real
responses, so the live mode can be tested and demoed without internet access.

    from tests.fake_live import install; install()        # patches serving.live in this process
"""
from __future__ import annotations

import math
import re

import pandas as pd

from common.config import CFG


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


def fake_http_get(url, params=None, headers=None, **kw):
    if "open-meteo" not in url:
        raise ConnectionError(f"offline: {url}")
    hours = pd.date_range(params["start_date"], pd.Timestamp(params["end_date"]) + pd.Timedelta(hours=23), freq="h")
    wet = [(h.day % 3 == 0 and 14 <= h.hour <= 20) for h in hours]
    return _Resp({"hourly": {
        "time": [h.strftime("%Y-%m-%dT%H:%M") for h in hours],
        "temperature_2m": [round(8 + 6 * math.sin((h.hour - 9) / 24 * 2 * math.pi), 1) for h in hours],
        "relative_humidity_2m": [80 if w else 55 for w in wet],
        "precipitation": [2.4 if w else 0.0 for w in wet], "rain": [2.4 if w else 0.0 for w in wet],
        "snowfall": [0.0] * len(hours), "wind_speed_10m": [15.0] * len(hours),
        "weather_code": [63 if w else 3 for w in wet]}})


def fake_socrata(dataset, select, where, limit=50_000, max_rows=200_000):
    day = pd.Timestamp(re.search(r"(\d{4}-\d{2}-\d{2})T23:59:59", where).group(1))
    if dataset in ("tvpp-9vvx", "bkfu-528j"):
        f = lambda h: (day + pd.Timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%S.000")  # noqa: E731
        rows = [
            (1, "Parade", "Manhattan", f(16), f(20), "Full Street Closure"),
            (2, "Street Event", "Manhattan", f(10), f(19), "Curb Lane Only"),
            (3, "Production Event", "Brooklyn", f(6), f(22), "N/A"),         # film shoot: excluded
            (4, "Street Festival", "Brooklyn", f(12), f(21), "Full Street Closure"),
        ]
        return pd.DataFrame([{"event_id": str(i), "event_name": f"{t} {i}", "start_date_time": s, "end_date_time": e,
                              "event_agency": "SAPO", "event_type": t, "event_borough": b,
                              "event_location": "Main St", "street_closure_type": c} for i, t, b, s, e, c in rows])
    zones = pd.read_parquet(CFG.ref / "zones.parquet").dropna(subset=["centroid_lat"]).head(6)
    rows = []
    for i, z in enumerate(zones.itertuples()):
        wkt = f"POINT ({z.centroid_lon} {z.centroid_lat})"
        full = "DOT USE ONLY-FULL ROADWAY CLOSURE APPL'S"
        rows.append((full, day - pd.Timedelta(days=2), day + pd.Timedelta(days=3), wkt))
        if i == 0:
            rows.append(("SIDEWALK CONSTRUCTION", day, day, wkt))                                     # not a road
            rows.append(("OCCUPANCY OF ROADWAY AS STIPULATED", day, day, wkt))                        # lane use, not a closure
            rows.append((full, day - pd.Timedelta(days=60), day + pd.Timedelta(days=30), wkt))        # too long
            rows.append((full, day, day, wkt))                                                        # starts today
    return pd.DataFrame([{"permitnumber": f"P{n}", "permittypedesc": t,
                          "issuedworkstartdate": s.strftime("%Y-%m-%dT00:00:00.000"),
                          "issuedworkenddate": e.strftime("%Y-%m-%dT23:59:59.000"), "wkt": w}
                         for n, (t, s, e, w) in enumerate(rows)])


def install(setter=None):
    import serving.live as live
    set_ = setter or (lambda obj, name, val: setattr(obj, name, val))
    set_(live, "http_get", fake_http_get)
    set_(live, "_socrata", fake_socrata)
    live._cache.clear()
