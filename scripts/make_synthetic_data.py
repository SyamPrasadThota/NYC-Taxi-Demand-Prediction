"""Generate a SYNTHETIC bronze layer with the exact file layout and column names of the
real sources, so the whole pipeline can be tested without downloading anything.

It plants known effects so we can check the analysis recovers them:
  * a closure in a zone cuts its pickups by ~15% per active closure (max 2)
  * each closure in a neighbouring zone adds ~6% (max 3)  -> "displacement"
  * rain +8%, snow -20%, holidays -30%, major events in a borough +12%

Never present results from this data as findings - a marker file data/SYNTHETIC is written
and the dashboard shows a warning banner while it exists.

    python scripts/make_synthetic_data.py --months 2025-01,2025-04 --zones 30
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import CFG  # noqa: E402

BOROUGHS = ["Manhattan", "Brooklyn", "Queens", "Bronx"]
OWN_CLOSURE_EFFECT = -0.15
NEIGHBOR_CLOSURE_EFFECT = 0.06


def month_range(a: str, b: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(a, b, freq="M")]


def make_zones(n: int, out: Path, rng):
    import geopandas as gpd
    from shapely.geometry import box

    ncol = 6
    nrow = int(np.ceil(n / ncol))
    size = 5000.0                                   # 5000 ft squares, EPSG:2263 (NY State Plane)
    x0, y0 = 980000.0, 190000.0
    recs = []
    for i in range(n):
        r, c = divmod(i, ncol)
        recs.append({"LocationID": i + 1, "zone": f"Synthetic Zone {i + 1}",
                     "borough": BOROUGHS[min(r * len(BOROUGHS) // nrow, len(BOROUGHS) - 1)],
                     "row": r, "col": c,
                     "geometry": box(x0 + c * size, y0 + r * size, x0 + (c + 1) * size, y0 + (r + 1) * size)})
    gdf = gpd.GeoDataFrame(recs, crs="EPSG:2263")
    gdf["OBJECTID"] = gdf["LocationID"]
    gdf["Shape_Area"] = gdf.geometry.area
    gdf["Shape_Leng"] = gdf.geometry.length

    zdir = out / "zones"
    zdir.mkdir(parents=True, exist_ok=True)
    lookup = gdf[["LocationID", "borough", "zone"]].rename(columns={"borough": "Borough", "zone": "Zone"})
    lookup["service_zone"] = np.where(lookup["Borough"] == "Manhattan", "Yellow Zone", "Boro Zone")
    lookup = pd.concat([lookup, pd.DataFrame({"LocationID": [264, 265], "Borough": ["Unknown", "N/A"],
                                              "Zone": ["N/A", "Outside of NYC"],
                                              "service_zone": ["N/A", "N/A"]})])
    lookup.to_csv(zdir / "taxi_zone_lookup.csv", index=False)

    with tempfile.TemporaryDirectory() as tmp:
        shp_dir = Path(tmp) / "taxi_zones"
        shp_dir.mkdir()
        gdf[["OBJECTID", "Shape_Leng", "Shape_Area", "zone", "LocationID", "borough", "geometry"]].to_file(
            shp_dir / "taxi_zones.shp")
        with zipfile.ZipFile(zdir / "taxi_zones.zip", "w") as z:
            for f in shp_dir.iterdir():
                z.write(f, f"taxi_zones/{f.name}")

    # queen adjacency (squares touching at an edge or a corner)
    nb = {}
    for a in recs:
        nb[a["LocationID"]] = [b["LocationID"] for b in recs if b is not a
                               and abs(a["row"] - b["row"]) <= 1 and abs(a["col"] - b["col"]) <= 1]
    return gdf, nb


def make_weather(hours: pd.DatetimeIndex, out: Path, rng) -> pd.DataFrame:
    n = len(hours)
    doy = hours.dayofyear.values
    temp = 12 - 12 * np.cos(2 * np.pi * (doy - 15) / 365) + 4 * np.sin(2 * np.pi * (hours.hour.values - 9) / 24)
    temp = temp + rng.normal(0, 2.5, n)
    # rain/snow arrive in multi-hour spells
    wet = (pd.Series(rng.random(n) < 0.035).rolling(6, min_periods=1).max().values > 0)
    precip = np.where(wet, rng.gamma(1.2, 1.0, n), 0.0)
    snow = np.where(wet & (temp < 0.5), precip * 0.7, 0.0)
    rain = np.where(wet & (temp >= 0.5), precip, 0.0)
    df = pd.DataFrame({
        "local_time": hours.strftime("%Y-%m-%dT%H:%M"),
        "temperature_2m": temp.round(1),
        "relative_humidity_2m": np.clip(60 + 25 * wet + rng.normal(0, 10, n), 10, 100).round(),
        "precipitation": precip.round(2), "rain": rain.round(2), "snowfall": snow.round(2),
        "wind_speed_10m": np.abs(rng.normal(14, 7, n)).round(1),
        "weather_code": np.where(snow > 0, 73, np.where(rain > 0, 63, np.where(rng.random(n) < .5, 3, 0))),
    })
    wdir = out / "weather"
    wdir.mkdir(parents=True, exist_ok=True)
    for y, g in df.groupby(hours.year):
        g.to_csv(wdir / f"weather_{y}.csv", index=False)
    return df


def make_events(days: pd.DatetimeIndex, out: Path, rng) -> pd.DataFrame:
    types = ["Street Event", "Parade", "Street Festival", "Athletic Race / Tour", "Production Event",
             "Sport - Youth", "Farmers Market", "Block Party"]
    p = [0.18, 0.04, 0.08, 0.05, 0.3, 0.2, 0.1, 0.05]
    recs = []
    eid = 1
    for d in days:
        for b in BOROUGHS:
            for _ in range(rng.poisson(2.0)):
                start = d + pd.Timedelta(hours=int(rng.integers(7, 20)))
                dur = int(rng.integers(2, 9))
                et = rng.choice(types, p=p)
                recs.append({"event_id": eid, "event_name": f"{et} #{eid}",
                             "start_date_time": start.strftime("%Y-%m-%dT%H:%M:%S.000"),
                             "end_date_time": (start + pd.Timedelta(hours=dur)).strftime("%Y-%m-%dT%H:%M:%S.000"),
                             "event_agency": "Street Activity Permit Office", "event_type": et,
                             "event_borough": b, "event_location": f"Main St between A St and B St",
                             "street_closure_type": rng.choice(["Full Street Closure", "Curb Lane Only", "N/A"],
                                                               p=[.35, .25, .4])})
                eid += 1
    df = pd.DataFrame(recs)
    edir = out / "events"
    edir.mkdir(parents=True, exist_ok=True)
    years = pd.to_datetime(df["start_date_time"]).dt.year
    for y, g in df.groupby(years):
        g.to_csv(edir / f"events_{y}.csv", index=False)
    return df


def make_permits(days: pd.DatetimeIndex, zones, out: Path, rng) -> pd.DataFrame:
    import geopandas as gpd
    from shapely.geometry import LineString, Point

    z4326 = zones.to_crs("EPSG:4326")
    recs = []
    pid = 1
    road_types = ["DOT USE ONLY-FULL ROADWAY CLOSURE APPL'S"]          # the real full-closure permit type
    # not closures (must be filtered out): the lane-occupancy type is very common in the real data
    other_types = ["OCCUPANCY OF ROADWAY AS STIPULATED", "SIDEWALK CONSTRUCTION", "PLACE MATERIAL ON SIDEWALK"]
    for zrow, zrow4326 in zip(zones.itertuples(), z4326.itertuples()):
        minx, miny, maxx, maxy = zrow4326.geometry.bounds
        rate = rng.uniform(0.02, 0.12)                  # new road closures per zone-day
        for d in days:
            for _ in range(rng.poisson(rate)):
                dur = int(rng.integers(1, 10)) if rng.random() < .85 else int(rng.integers(40, 200))
                recs.append((pid, rng.choice(road_types), d, d + pd.Timedelta(days=dur - 1), zrow.borough,
                             minx, miny, maxx, maxy))
                pid += 1
            for _ in range(rng.poisson(0.6)):           # non-closure permits (should be filtered out)
                recs.append((pid, rng.choice(other_types), d, d + pd.Timedelta(days=int(rng.integers(1, 20))),
                             zrow.borough, minx, miny, maxx, maxy))
                pid += 1
    rows = []
    for pid, ptype, s, e, b, minx, miny, maxx, maxy in recs:
        x, y = rng.uniform(minx + 1e-4, maxx - 1e-4), rng.uniform(miny + 1e-4, maxy - 1e-4)
        geom = Point(x, y) if rng.random() < .7 else LineString([(x, y), (min(x + 2e-4, maxx - 1e-5), y)])
        rows.append({"permitnumber": f"P{pid:08d}", "permittypedesc": ptype, "permitstatusshortdesc": "ISSUED",
                     "issuedworkstartdate": s.strftime("%Y-%m-%dT00:00:00.000"),
                     "issuedworkenddate": e.strftime("%Y-%m-%dT23:59:59.000"), "boroughname": b.upper(),
                     "onstreetname": "MAIN STREET", "fromstreetname": "A STREET", "tostreetname": "B STREET",
                     "permitpurposecomments": "synthetic", "wkt": geom.wkt})
    df = pd.DataFrame(rows)
    pdir = out / "permits"
    pdir.mkdir(parents=True, exist_ok=True)
    years = pd.to_datetime(df["issuedworkstartdate"]).dt.year
    for y, g in df.groupby(years):
        g.to_csv(pdir / f"permits_{y}.csv", index=False)
    return df


def closure_counts(permits: pd.DataFrame, zones, days, nb):
    """True active road-closure count per (zone, day), used to plant the effect."""
    import geopandas as gpd
    from shapely import wkt as swkt

    road = permits[permits["permittypedesc"].str.contains("FULL ROADWAY CLOSURE")].copy()
    dur = (pd.to_datetime(road["issuedworkenddate"]) - pd.to_datetime(road["issuedworkstartdate"])).dt.days + 1
    road = road[dur <= CFG.max_closure_days]
    g = gpd.GeoDataFrame(road, geometry=[swkt.loads(w).centroid for w in road["wkt"]], crs="EPSG:4326")
    g = gpd.sjoin(g.to_crs(zones.crs), zones[["LocationID", "geometry"]], predicate="within")
    own = pd.DataFrame(0, index=pd.Index(days.date, name="date"), columns=zones["LocationID"])
    for r in g.itertuples():
        s = pd.Timestamp(r.issuedworkstartdate[:10]).date()
        e = pd.Timestamp(r.issuedworkenddate[:10]).date()
        own.loc[(own.index >= s) & (own.index <= e), r.LocationID] += 1
    neigh = pd.DataFrame({z: own[nb[z]].sum(axis=1) for z in own.columns})
    return own, neigh


def make_trips(hours, zones, weather, events, own, neigh, holidays, months, out, rng, services):
    n_h = len(hours)
    hod = hours.hour.values
    dow = hours.dayofweek.values
    daily = np.array([.35, .2, .12, .1, .12, .3, .6, .9, 1.0, .85, .8, .85, .9, .9, .95, 1.0, 1.05, 1.15,
                      1.25, 1.15, 1.0, .9, .75, .55])
    weekend = np.array([.6, .5, .4, .3, .2, .2, .25, .3, .45, .6, .75, .85, .9, .95, .95, .95, .95, 1.0,
                        1.05, 1.05, 1.0, 1.0, .95, .8])
    prof = np.where(dow >= 5, weekend[hod], daily[hod])
    rain = weather["rain"].values > 0.1
    snow = weather["snowfall"].values > 0
    mult_w = np.where(snow, 0.80, np.where(rain, 1.08, 1.0))
    hol = np.isin(hours.normalize().date, list(holidays))
    mult_h = np.where(hol, 0.7, 1.0)

    ev = events[~events["event_type"].isin(["Production Event", "Sport - Youth", "Farmers Market"])].copy()
    ev["s"] = pd.to_datetime(ev["start_date_time"]).dt.floor("h")
    ev["e"] = pd.to_datetime(ev["end_date_time"]).dt.floor("h")
    ev_major = {b: np.zeros(n_h) for b in BOROUGHS}
    hpos = pd.Series(np.arange(n_h), index=hours)
    for r in ev.itertuples():
        if r.event_type in ("Parade", "Street Festival", "Athletic Race / Tour") or r.street_closure_type == "Full Street Closure":
            idx = hpos[(hpos.index >= r.s) & (hpos.index <= r.e)].values
            ev_major[r.event_borough][idx] += 1

    day_idx = pd.Index(own.index).get_indexer(hours.normalize().date)
    base = {"yellow": (2, 30), "green": (0.3, 4), "fhvhv": (5, 40)}
    for service in services:
        lo, hi = base[service]
        cells = []
        for z in zones.itertuples():
            zbase = rng.uniform(lo, hi) * (1.6 if z.borough == "Manhattan" and service == "yellow" else 1.0)
            c_own = np.minimum(own[z.LocationID].values[day_idx], 2)
            c_nb = np.minimum(neigh[z.LocationID].values[day_idx], 3)
            mult_c = (1 + OWN_CLOSURE_EFFECT * c_own) * (1 + NEIGHBOR_CLOSURE_EFFECT * c_nb)
            mult_e = 1 + 0.12 * np.minimum(ev_major[z.borough], 2)
            lam = zbase * prof * mult_w * mult_h * mult_c * mult_e
            cnt = rng.poisson(lam)
            cells.append((z.LocationID, cnt))
        for m in months:
            mask = hours.strftime("%Y-%m") == m
            hrs = hours[mask]
            pu, ts = [], []
            for zid, cnt in cells:
                c = cnt[mask]
                pu.append(np.repeat(zid, c.sum()))
                ts.append(np.repeat(hrs.values, c))
            pu = np.concatenate(pu)
            ts = np.concatenate(ts) + rng.integers(0, 3600, len(pu)).astype("timedelta64[s]")
            write_service_month(service, m, pu, ts, zones, out, rng)


def write_service_month(service, month, pu, ts, zones, out, rng):
    n = len(pu)
    zone_ids = zones["LocationID"].values
    do = rng.choice(zone_ids, n)
    dist = np.round(rng.lognormal(0.7, 0.7, n), 2)
    dur_s = (dist / rng.uniform(7, 14, n) * 3600 + rng.integers(60, 400, n)).astype("int64")
    drop = ts + dur_s.astype("timedelta64[s]")
    fare = np.round(3 + 2.8 * dist + dur_s / 60 * 0.7, 2)

    # --- dirty rows the cleaning step must remove ------------------------------------
    k = max(1, n // 200)
    bad = rng.choice(n, 4 * k, replace=False)
    dist[bad[:k]] = -1.0                                  # negative distance
    drop[bad[k:2 * k]] = ts[bad[k:2 * k]] - np.timedelta64(5, "m")   # dropoff before pickup
    pu = pu.copy()
    pu[bad[2 * k:3 * k]] = 264                            # unknown zone
    ts = ts.copy()
    ts[bad[3 * k:4 * k]] = np.datetime64("2009-01-01T00:00:00")      # wrong month
    drop[bad[3 * k:4 * k]] = np.datetime64("2009-01-01T00:20:00")

    if service in ("yellow", "green"):
        pre = "tpep" if service == "yellow" else "lpep"
        df = pd.DataFrame({
            "VendorID": rng.integers(1, 3, n).astype("int32"),
            f"{pre}_pickup_datetime": ts.astype("datetime64[us]"),
            f"{pre}_dropoff_datetime": drop.astype("datetime64[us]"),
            "passenger_count": rng.choice([1, 1, 1, 2, 3, 0], n).astype("float64"),
            "trip_distance": dist, "RatecodeID": 1.0, "store_and_fwd_flag": "N",
            "PULocationID": pu.astype("int32"), "DOLocationID": do.astype("int32"),
            "payment_type": rng.integers(1, 3, n).astype("int64"), "fare_amount": fare,
            "extra": 0.5, "mta_tax": 0.5, "tip_amount": np.round(fare * .15, 2), "tolls_amount": 0.0,
            "improvement_surcharge": 1.0, "total_amount": np.round(fare * 1.3, 2),
            "congestion_surcharge": 2.5, "Airport_fee": 0.0,
        })
        if service == "green":
            df = df.drop(columns=["Airport_fee"]).assign(ehail_fee=None, trip_type=1.0)
            # green files are written with nanosecond timestamps to exercise that code path
            for c in ("lpep_pickup_datetime", "lpep_dropoff_datetime"):
                df[c] = df[c].astype("datetime64[ns]")
    else:
        df = pd.DataFrame({
            "hvfhs_license_num": rng.choice(["HV0003", "HV0005"], n), "dispatching_base_num": "B03404",
            "originating_base_num": "B03404", "request_datetime": (ts - np.timedelta64(4, "m")).astype("datetime64[us]"),
            "on_scene_datetime": ts.astype("datetime64[us]"), "pickup_datetime": ts.astype("datetime64[us]"),
            "dropoff_datetime": drop.astype("datetime64[us]"), "PULocationID": pu.astype("int64"),
            "DOLocationID": do.astype("int64"), "trip_miles": dist, "trip_time": dur_s,
            "base_passenger_fare": fare, "tolls": 0.0, "bcf": 0.5, "sales_tax": 1.0,
            "congestion_surcharge": 2.75, "airport_fee": 0.0, "tips": 0.0, "driver_pay": fare * .7,
            "shared_request_flag": "N", "shared_match_flag": "N", "access_a_ride_flag": " ",
            "wav_request_flag": "N", "wav_match_flag": "N",
        })
    df = pd.concat([df, df.iloc[: max(1, n // 500)]])     # exact duplicate rows
    d = out / "tlc" / service
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / f"{service}_tripdata_{month}.parquet", index=False)
    print(f"  {service} {month}: {len(df):,} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", default="2025-01,2025-04", help="first,last month")
    ap.add_argument("--zones", type=int, default=30)
    ap.add_argument("--services", default="yellow,green")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    first, last = a.months.split(",")
    months = month_range(first, last)
    out = CFG.bronze
    # new raw data -> every derived layer is stale. Remove them, including the cleaning checkpoint
    # (reports/silver_quality.csv), which would otherwise make the cleaning step skip "already done" months.
    for stale in (out, CFG.silver, CFG.gold, CFG.marts, CFG.ref):
        if stale.exists():
            shutil.rmtree(stale)
    (CFG.reports_dir / "silver_quality.csv").unlink(missing_ok=True)
    out.mkdir(parents=True)
    (CFG.data_dir / "SYNTHETIC").write_text("This data directory contains SYNTHETIC data.\n")

    hours = pd.date_range(f"{first}-01", pd.Period(last).end_time.floor("h"), freq="h")
    days = pd.date_range(hours[0].normalize(), hours[-1].normalize(), freq="D")
    print(f"synthetic data: {len(months)} months, {a.zones} zones, {len(hours)} hours")

    zones, nb = make_zones(a.zones, out, rng)
    weather = make_weather(hours, out, rng)
    events = make_events(days, out, rng)
    permits = make_permits(days, zones, out, rng)

    import holidays as hl
    cal = hl.country_holidays("US", subdiv="NY", years=sorted(set(hours.year)), observed=True)
    hdir = out / "holidays"
    hdir.mkdir(parents=True, exist_ok=True)
    hdf = pd.DataFrame(sorted(cal.items()), columns=["date", "holiday_name"])
    hdf["is_observed"] = hdf["holiday_name"].str.contains("observed", case=False)
    hdf.to_csv(hdir / "holidays.csv", index=False)

    own, neigh = closure_counts(permits, zones, days, nb)
    make_trips(hours, zones, weather, events, own, neigh, set(cal.keys()), months, out, rng,
               a.services.split(","))
    print("planted effects: own closure %.0f%%/closure, neighbour closure +%.0f%%/closure"
          % (OWN_CLOSURE_EFFECT * 100, NEIGHBOR_CLOSURE_EFFECT * 100))


if __name__ == "__main__":
    main()
