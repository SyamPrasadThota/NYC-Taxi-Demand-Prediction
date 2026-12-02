# NYC Taxi Demand Prediction — and where demand goes when streets close

Big-data pipeline (Spark) that forecasts **hourly taxi pickups per NYC taxi zone** one day ahead,
from four years of TLC trip records joined with weather, holidays, permitted events and DOT road-work
permits. The model is tracked in MLflow, served with FastAPI and explored in a Streamlit dashboard.

**Research question (the original part):** when road work closes streets in a zone, does taxi demand
*disappear*, or is it *displaced* to the neighbouring zones? And do disruption features make forecasts
better exactly when disruptions happen?

```
TLC trips (Parquet) ──► bronze ──► silver (clean trips) ──► gold (zone × hour × service + features)
weather / holidays / events / permits ─────────────────────┘          │
                                                                       ├─► baselines + Spark GBT (MLflow) ──► FastAPI ──► Streamlit
                                                                       └─► disruption analysis (fixed-effects regressions) ─┘
```

## Quick start (no downloads: synthetic test data)

```bash
python -m pip install -r requirements.txt      # Python 3.11-3.13 (3.12 recommended, not 3.14), Java 17
make demo                                      # synthetic data + whole pipeline (~5 min)
make serve ENV=config/synthetic.env            # API  -> http://localhost:8000/docs
make ui    ENV=config/synthetic.env            # dashboard -> http://localhost:8501
make mlflow-ui                                 # experiments -> http://localhost:5000
```

The synthetic data has the real files' layout and column names, plus **known planted effects**
(closure −15 %/closure, neighbour +6 %/closure, rain +8 %, snow −20 %, holidays −30 %). The analysis
recovers them (own −15.5 %, neighbour +4.7 %, rain +8 %, snow −18 %), which validates the method.
A `data/SYNTHETIC` marker makes the dashboard show a warning; never report these numbers as findings.

## Running on the real data

```bash
make clean                                     # remove synthetic data first
make download ENV=config/sample.env            # 3 months, yellow + green + Uber/Lyft (~1.5 GB)
make pipeline ENV=config/sample.env            # prove the path works end to end

make download ENV=config/full.env              # Jan 2022 – Dec 2025
make size-report ENV=config/full.env           # rows + uncompressed GB -> reports/dataset_size.md
make pipeline ENV=config/full.env
```

* If `size-report` is under ~10 GB uncompressed, add `fhvhv` to `SERVICES` in `config/full.env`
  (Uber/Lyft, ~20 M trips/month) and download again.
* After the first `make external`, open `reports/permit_types.csv` and `reports/event_types.csv` and
  tune `CLOSURE_PERMIT_REGEX`, `EXCLUDE_EVENT_TYPES` and `MAJOR_EVENT_TYPES` (see `processing/external.py`).
  The defaults are educated guesses — the real category names must be checked.
* GBT on the full table is slow on a laptop; `TRAIN_SAMPLE_FRACTION=0.3` trains on 30 % of training
  rows and still evaluates on the full validation and test sets. Set `ABLATIONS=` to skip ablation models.

Every setting is an environment variable (`common/config.py`); the three files in `config/` are presets.
`docker compose run --rm pipeline` and `docker compose up api ui mlflow` run the same thing in Docker.

## The dashboard and live forecasts

| Page | What it shows |
|---|---|
| **Forecast** | Pick a service, date and hour. The mode is chosen automatically: **past hour in the data** → recorded weather, events and road work, plus the real count; **within the next 16 days** → live weather forecast (Open-Meteo), upcoming permitted events and planned road work (NYC Open Data); **further ahead** → you must enter events and road closures for every borough, and weather is typed in or set to the typical weather for that month (average of the previous 5 years). Every input can be changed for a what-if. Results as a zone map or **by borough** (totals, busiest zones, zoomed map). |
| **Explore the data** | One page with a dropdown: demand over time, weather & holidays, events & road closures - plain bar charts with "clear effect / could be chance" labels. |
| **How good is the model?** | Accuracy in plain words, comparison with simple rules, what the model pays attention to, accuracy during rain/events/road work, forecast vs reality. Technical metrics in an expander. |

Live inputs never change the model's recent-demand features: those come from the last 4 weeks of the
downloaded TLC data (TLC publishes trips about two months late). Live fetches are cached for 3 hours;
if a live source is down, the dashboard says so and you can type the value in.
`LIVE_WINDOW_DAYS` (default 16) sets where live data ends and manual entry begins.

## Data sources

| Data | Link | Joined on |
|---|---|---|
| TLC trip records (yellow, green, HVFHV) | https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page | — |
| Taxi zone lookup + shapefile | https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv, `.../misc/taxi_zones.zip` | zone |
| Hourly weather (Open-Meteo archive, Central Park) | https://open-meteo.com/en/docs/historical-weather-api | hour |
| NYC Permitted Event Information – Historical | https://data.cityofnewyork.us/d/bkfu-528j | borough × hour |
| Street Construction Permits (2022–Present) | https://data.cityofnewyork.us/d/tqtj-sjs8 | zone × day |
| *Live:* weather forecast | https://api.open-meteo.com/v1/forecast | hour |
| *Live:* upcoming permitted events (next month) | https://data.cityofnewyork.us/d/tvpp-9vvx | borough × hour |
| US + New York State holidays | `holidays` Python package | date |

Why not "Street Closures due to Construction Activities by Intersection" (478a-yykk)? It only lists
closures active **now** (~1,200 rows), so it cannot cover 2022–2025. Construction permits carry planned
work dates and a geometry that can be placed in a taxi zone. Event locations are free text, so events
are joined at borough level. Details: [docs/DATASETS.md](docs/DATASETS.md).

## Method

* **Silver** — each monthly file is mapped to one schema (column names and types differ by service and
  year, some files use nanosecond timestamps). Rows are removed for bad times, unknown zones, impossible
  durations/distances/fares, wrong month, duplicates; counts per rule go to `reports/silver_quality.csv`.
* **Gold** — a complete zone × hour × service grid (zero-pickup hours included), so lags are exact.
  Default horizon is **24 h (day-ahead)**: no feature uses data newer than 24 h before the target hour.
  Trip characteristics (distance, fare) are only used as 7-day lagged averages, never same-hour.
* **Model** — Spark ML Pipeline (StringIndexer → VectorAssembler → GBTRegressor) on `log(1 + pickups)`,
  chronological split (train ≤ Jun 2025, validation Jul–Sep 2025, test Oct–Dec 2025), compared with
  three baselines and two ablations (no weather/events/closures; no events/closures). Metrics: WAPE,
  MAE, RMSE, R², overall, by zone, and **during** rain/snow/holidays/events/closures.
* **Disruption analysis** — outcome = log(actual / expected), expected = same zone, weekday and hour
  over the previous 4 weeks. Closures: zone-day regression on own and neighbouring closures with zone
  and date fixed effects, standard errors clustered by zone. Events: borough-hour regression with
  borough and hour fixed effects. Weather and holidays: average deviation by condition.
* **Leakage guards** — chronological split; lags ≥ horizon; StringIndexers fit on training data only;
  test set used once. Observed (not forecast) weather is used, so weather results are an *offline*
  experiment — state this in the report.

## Repository layout

```
ingest/        download.py (all sources), size_report.py
processing/    zones.py, silver_trips.py, external.py
features/      definitions.py (feature lists), gold.py (+ quality checks)
ml/            train.py (baselines, GBT, MLflow), disruptions.py, marts.py
serving/       app.py  FastAPI: /health /zones /inputs /forecast /forecast/zones /feature-importance /metrics /disruptions
               live.py live weather / events / road-work fetchers (same filters as training)
ui/            app.py  Streamlit: Forecast (map + borough view), Explore the data, How good is the model?
tests/         unit tests + integration tests (pytest -m integration)
data_contracts/ silver and gold schemas      config/  run presets      docs/  datasets, architecture, team workflow
MLproject, python_env.yaml, Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

## Team

See [docs/TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md) for who owns which folder, the branch/PR rules and
the six-week plan.
