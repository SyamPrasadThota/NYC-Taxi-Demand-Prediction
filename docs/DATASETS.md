# Datasets

All links checked on 30 Nov 2026. `python -m ingest.download` fetches everything below for the
period in the chosen config file.

## 1. TLC trip records (primary, Parquet, one file per month)

URL pattern: `https://d37ci6vzurychx.cloudfront.net/trip-data/{service}_tripdata_{YYYY}-{MM}.parquet`

| service | what | approx. size per month (Parquet) |
|---|---|---|
| `yellow` | Yellow cabs: pickup/drop-off time and zone, distance, fare, passengers | ~50–60 MB, ~3–4 M trips |
| `green` | Green (boro) cabs, same fields | ~1–2 MB |
| `fhvhv` | High-volume for-hire (Uber, Lyft): times, zones, miles, fare, no passenger count | ~400–500 MB, ~20 M trips |

Index page: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page — data dictionaries are linked there.
`python -m ingest.size_report` measures the actual rows and **uncompressed** size from the Parquet
footers (the course asks for > ~10 GB uncompressed). Put its table in the report.

## 2. Taxi zones

* Lookup: https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv (LocationID, Borough, Zone, service_zone)
* Shapes: https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip (EPSG:2263, NY State Plane feet)

Zones 264 (Unknown) and 265 (Outside NYC) are dropped. A few LocationIDs have several polygons;
they are merged. Neighbours = zones whose borders touch (100 ft buffer).

## 3. Weather — Open-Meteo historical archive

`https://archive-api.open-meteo.com/v1/archive?latitude=40.7812&longitude=-73.9665&hourly=temperature_2m,relative_humidity_2m,precipitation,rain,snowfall,wind_speed_10m,weather_code&timezone=America/New_York&start_date=…&end_date=…`

Free, no key. Requested with `timezone=America/New_York` so hours match TLC's local timestamps.
Docs: https://open-meteo.com/en/docs/historical-weather-api

## 4. NYC Permitted Event Information – Historical (bkfu-528j)

https://data.cityofnewyork.us/d/bkfu-528j — ~2.9 M rows. Fields used: event_id, event_name,
start/end date-time, event_type, event_borough, event_location, street_closure_type.
Locations are text ("Broadway between …"), so events are aggregated per **borough × hour**.
Film shoots, youth/adult sports, farmers markets etc. are excluded by default; parades, festivals,
races and "special events" count as *major*. Check `reports/event_types.csv` and adjust.

## 5. Street Construction Permits (2022 – Present) (tqtj-sjs8)

https://data.cityofnewyork.us/d/tqtj-sjs8 — ~4 M rows. Fields used: permit number, permit type,
issued work start/end dates, borough, streets, WKT geometry. Permits whose type matches
`CLOSURE_PERMIT_REGEX` (default `ROADWAY|CLOSURE|STREET OPENING`, excluding sidewalk/canopy work) and
that last ≤ 30 days are placed in a taxi zone and expanded to **zone × day**.
**Check `reports/permit_types.csv` after the first run** and tune the regex to the real type names.

Not used: *Street Closures due to Construction Activities by Intersection* (478a-yykk) — it holds only
currently active closures (~1,200 rows), so it has no 2022–2025 history.

Optional token: set `SOCRATA_APP_TOKEN` (free at data.cityofnewyork.us) to avoid rate limits.

## 6. Holidays

Built offline with the `holidays` package (US federal + New York State, observed days flagged).
Note it includes NY observances such as Lincoln's Birthday and Susan B. Anthony Day; the holiday
analysis reports each holiday separately so you can see which ones actually change demand.

## 7. Live sources (used by the API's Forecast page, not for training)

| Input | Source | Notes |
|---|---|---|
| Weather, next 16 days | `https://api.open-meteo.com/v1/forecast` | hourly, `timezone=America/New_York`, no key |
| Typical weather for far-future hours | Open-Meteo archive, same month in the previous 5 years | mean temperature/wind, median rain/snow |
| Upcoming events | https://data.cityofnewyork.us/d/tvpp-9vvx ("NYC Permitted Event Information", next month, updated daily) | plus the historical dataset for past dates |
| Planned road work | https://data.cityofnewyork.us/d/tqtj-sjs8 | permits are issued before work starts, so future dates are covered |

The same event-type and permit-type filters as training are applied (`processing/external.py`).

## Known limitations (write these in the report)

* One weather station (Central Park) for the whole city.
* Observed weather is used; a real day-ahead system would use a forecast.
* Events only at borough level; permits record *planned* work dates, not actual closures.
* Expected level = previous 4 weeks, so a closure that lasts several weeks is partly absorbed into
  its own baseline (effects are, if anything, underestimated).
