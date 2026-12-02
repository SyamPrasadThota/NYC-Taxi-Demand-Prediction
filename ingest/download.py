"""Download every raw dataset into the bronze layer.

    python -m ingest.download                 # everything in config range
    python -m ingest.download --only tlc      # just the TLC parquet files
    START_MONTH=2025-01 END_MONTH=2025-03 python -m ingest.download   # 3-month sample

Sources (verified Nov 2026):
  TLC trips    https://d37ci6vzurychx.cloudfront.net/trip-data/{service}_tripdata_YYYY-MM.parquet
  Taxi zones   https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv  and  taxi_zones.zip
  Weather      https://archive-api.open-meteo.com/v1/archive   (hourly, NYC local time)
  Events       NYC Open Data bkfu-528j  "NYC Permitted Event Information - Historical"
  Closures     NYC Open Data tqtj-sjs8  "Street Construction Permits (2022 - Present)"
  Holidays     python `holidays` package (US federal + New York State)
"""
from __future__ import annotations

import argparse
import io
import os
from datetime import date

import pandas as pd

from common.config import CFG
from common.io import download_file, http_get, log

TLC_BASE = "https://d37ci6vzurychx.cloudfront.net/trip-data"
ZONE_LOOKUP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
ZONE_SHAPE_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
SOCRATA = "https://data.cityofnewyork.us/resource/{dataset}.csv"
EVENTS_ID = "bkfu-528j"
PERMITS_ID = "tqtj-sjs8"

WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "rain",
                "snowfall", "wind_speed_10m", "weather_code"]
EVENT_COLS = ["event_id", "event_name", "start_date_time", "end_date_time", "event_agency",
              "event_type", "event_borough", "event_location", "street_closure_type"]
PERMIT_COLS = ["permitnumber", "permittypedesc", "permitstatusshortdesc", "issuedworkstartdate",
               "issuedworkenddate", "boroughname", "onstreetname", "fromstreetname",
               "tostreetname", "permitpurposecomments", "wkt"]


# --------------------------------------------------------------------------- TLC
def download_tlc() -> None:
    for service in CFG.services:
        for month in CFG.months():
            name = f"{service}_tripdata_{month}.parquet"
            try:
                download_file(f"{TLC_BASE}/{name}", CFG.bronze / "tlc" / service / name)
            except Exception as e:  # a missing month should not kill a 4-year download
                log.error("FAILED %s: %s", name, e)


def download_zones() -> None:
    download_file(ZONE_LOOKUP_URL, CFG.bronze / "zones" / "taxi_zone_lookup.csv")
    download_file(ZONE_SHAPE_URL, CFG.bronze / "zones" / "taxi_zones.zip")


# --------------------------------------------------------------------------- weather
def parse_open_meteo(payload: dict) -> pd.DataFrame:
    hourly = payload["hourly"]
    df = pd.DataFrame(hourly)
    df = df.rename(columns={"time": "local_time"})
    return df


def download_weather() -> None:
    out_dir = CFG.bronze / "weather"
    out_dir.mkdir(parents=True, exist_ok=True)
    for year in CFG.years():
        dest = out_dir / f"weather_{year}.csv"
        if dest.exists():
            log.info("skip (exists) %s", dest)
            continue
        start = max(date(year, 1, 1), date.fromisoformat(CFG.start_month + "-01"))
        end = date(year, 12, 31)
        params = {
            "latitude": CFG.weather_lat, "longitude": CFG.weather_lon,
            "start_date": start.isoformat(), "end_date": end.isoformat(),
            "hourly": ",".join(WEATHER_VARS),
            "timezone": "America/New_York",   # times come back as NYC wall-clock, like TLC
        }
        df = parse_open_meteo(http_get(OPEN_METEO_URL, params=params).json())
        df.to_csv(dest, index=False)
        log.info("weather %s: %d hourly rows", year, len(df))


# --------------------------------------------------------------------------- Socrata
def socrata_pages(dataset: str, select: list[str], where: str, page_size: int = 50_000):
    """Yield DataFrames page by page from a NYC Open Data (Socrata) dataset."""
    headers = {}
    if os.environ.get("SOCRATA_APP_TOKEN"):           # optional, raises rate limits
        headers["X-App-Token"] = os.environ["SOCRATA_APP_TOKEN"]
    offset = 0
    while True:
        params = {"$select": ",".join(select), "$where": where, "$order": ":id",
                  "$limit": page_size, "$offset": offset}
        text = http_get(SOCRATA.format(dataset=dataset), params=params, headers=headers,
                        timeout=300).text
        page = pd.read_csv(io.StringIO(text), dtype=str)
        if page.empty:
            break
        yield page
        offset += len(page)
        log.info("%s: %d rows so far", dataset, offset)
        if len(page) < page_size:
            break


def _save_pages(dataset, select, where, dest):
    if dest.exists():
        log.info("skip (exists) %s", dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    first = True
    n = 0
    for page in socrata_pages(dataset, select, where):
        page.to_csv(tmp, mode="w" if first else "a", header=first, index=False)
        first = False
        n += len(page)
    if first:  # no rows at all
        pd.DataFrame(columns=select).to_csv(tmp, index=False)
    tmp.rename(dest)
    log.info("saved %s (%d rows)", dest, n)


def _year_bounds(year: int) -> tuple[str, str]:
    return f"{year}-01-01T00:00:00", f"{year + 1}-01-01T00:00:00"


def download_events() -> None:
    for year in CFG.years():
        lo, hi = _year_bounds(year)
        where = f"start_date_time >= '{lo}' AND start_date_time < '{hi}'"
        _save_pages(EVENTS_ID, EVENT_COLS, where, CFG.bronze / "events" / f"events_{year}.csv")


def download_permits() -> None:
    first_day = f"{CFG.start_month}-01T00:00:00"
    # permits that started before the window but were still running inside it
    _save_pages(PERMITS_ID, PERMIT_COLS,
                f"issuedworkstartdate < '{first_day}' AND issuedworkenddate >= '{first_day}'",
                CFG.bronze / "permits" / "permits_carryover.csv")
    for year in CFG.years():
        lo, hi = _year_bounds(year)
        where = f"issuedworkstartdate >= '{lo}' AND issuedworkstartdate < '{hi}'"
        _save_pages(PERMITS_ID, PERMIT_COLS, where, CFG.bronze / "permits" / f"permits_{year}.csv")


# --------------------------------------------------------------------------- holidays
def build_holidays() -> pd.DataFrame:
    import holidays

    years = list(range(min(CFG.years()) - 1, max(CFG.years()) + 2))
    cal = holidays.country_holidays("US", subdiv="NY", years=years, observed=True)
    df = pd.DataFrame(sorted(cal.items()), columns=["date", "holiday_name"])
    df["is_observed"] = df["holiday_name"].str.contains("observed", case=False)
    dest = CFG.bronze / "holidays" / "holidays.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    log.info("holidays: %d rows -> %s", len(df), dest)
    return df


STEPS = {
    "zones": download_zones,
    "holidays": build_holidays,
    "weather": download_weather,
    "events": download_events,
    "permits": download_permits,
    "tlc": download_tlc,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=",".join(STEPS), help="comma list of: " + ",".join(STEPS))
    args = ap.parse_args()
    log.info("months %s..%s, services %s", CFG.start_month, CFG.end_month, CFG.services)
    for step in args.only.split(","):
        log.info("=== %s ===", step)
        STEPS[step.strip()]()


if __name__ == "__main__":
    main()
