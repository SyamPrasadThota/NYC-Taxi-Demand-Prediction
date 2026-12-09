# NYC Taxi Demand Prediction: where does demand go when streets close?

An end-to-end big-data project that **forecasts hourly pickups in each of New York City's 263 taxi zones one
day ahead**, for yellow cabs, green cabs and Uber/Lyft, and tests whether **full road closures make taxi demand
disappear or move to neighbouring zones**.

Four years of NYC TLC trip records (**1.1 billion trips, 36 GB**, Jan 2022 – Dec 2025) are processed with
**Apache Spark** into a star-schema warehouse, joined with hourly weather, holidays, permitted events and
street-construction permits, and used to train a **Spark ML gradient-boosted tree** model tracked in **MLflow**.
Forecasts are served by a **FastAPI** service and explored in a **Streamlit** dashboard that can use live
weather, event and road-work data.

*Big Data & Data Warehouse (DATA 228) group project — Abhijith Reddy, Bharathvaz Reddy, Syam Prasad.*

---

## Research questions and answers

| Question | Answer |
|---|---|
| **Forecast:** how many pickups will each zone see in a given hour, one day ahead? | **84% accurate** (WAPE 15.9%) on Oct–Dec 2025, which the model never saw: 11% fewer errors than the best simple rule, 24% fewer than "same hour last week". Typical miss ±8.7 pickups per zone and hour. |
| **Context:** do weather, holidays and events make the forecast better, and when? | Not on average, because recent demand carries most of the signal. They help in **unusual hours**: on holidays the model makes about a third fewer errors than "same hour last week", and in rain the weather inputs cut errors by about 5%. |
| **Closures:** does demand disappear or move next door when a street is fully closed? | **Neither, measurably.** Across 8,930 full road closures, every effect in the zone and next door is within ±0.4% (95% CI includes zero). The same method recovers effects planted in synthetic data, so the null result is real. |

## Results

| Method (test set: Oct–Dec 2025) | WAPE | Accuracy |
|---|---:|---:|
| Simple rule: mean of same hour over last 7 days | 25.0% | 75% |
| Simple rule: same hour last week | 21.0% | 79% |
| Simple rule: mean of same weekday & hour over last 4 weeks | 17.8% | 82% |
| **Gradient-boosted trees, all features** | **15.9%** | **84%** |
| GBT without events & closures | 15.7% | 84% |
| GBT without weather, events & closures | 15.5% | 84% |

Data pipeline: 1,102,451,257 trips → 21,495,000 zone-hour rows, 0 duplicate keys, weather for 100% of hours,
38.2% zero-pickup hours. About 3% of yellow-cab trips and 0.03% of Uber/Lyft trips were removed by cleaning.

## Architecture

```
 TLC trips (yellow, green, Uber/Lyft) ─┐
 Open-Meteo weather ───────────────────┤
 NYC permitted events ─────────────────┼─► bronze ─► silver ─► gold (fact: zone × hour × service, 43 features)
 NYC street construction permits ──────┤   raw       clean       │
 holidays (US + NY) ───────────────────┘                         ├─► Spark GBT + baselines (MLflow) ─┐
                                                                 ├─► disruption analysis ─► marts ───┼─► FastAPI ─► Streamlit
                                       live weather / events / planned road work ───────────────────┘
```

* **Bronze** – raw files as downloaded. **Silver** – one clean trip schema, hourly weather, events per borough
  and hour, closures per zone and day. **Gold** – the fact table `gold.demand`, keyed by
  `service, pu_zone, hour_ts`, with every hour (including zero pickups) so lags are exact.
* **Storage** – Parquet, partitioned by `service/year/month`; Spark reads it directly (no database server).
  Dashboard summary tables live in `data/marts`, MLflow runs and the model registry in `mlruns/mlflow.db`.
* More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DATASETS.md](docs/DATASETS.md).

### Tech stack

| Tool | Used for |
|---|---|
| PySpark 3.5 | ingestion, cleaning, joins, feature table |
| Spark ML | gradient-boosted tree regressor (60 trees, depth 7, log1p target) |
| GeoPandas / Shapely | placing permits in taxi zones, zone neighbours |
| MLflow | experiment tracking and model registry (alias `champion`) |
| FastAPI | REST API: `/forecast`, `/forecast/zones`, `/metrics`, `/disruptions`, … |
| Streamlit, Plotly, pydeck | dashboard with maps and charts |
| Make, MLproject, Docker Compose | one-command reruns |
| pytest, GitHub Actions | 22 unit and integration tests on every push |

## The dashboard

| Page | What it shows |
|---|---|
| **Forecast** | Pick a service, date and hour. **Past hour in the data** → recorded weather, events and road work, plus the real count. **Within the next 16 days** → live weather forecast (Open-Meteo), upcoming permitted events and planned road work (NYC Open Data). **Further ahead** → you enter events and road closures for every borough; weather is typed in or set to the typical weather for that month. Every input can be changed for a what-if. Results as a zone map or **by borough**. |
| **Explore the data** | One dropdown: demand over time (weekly trips, busiest hours, busiest zones), weather & holidays, events & road closures, with "clear effect / could be chance" labels. |
| **How good is the model?** | Accuracy in plain words, comparison with simple rules, what the model pays attention to, accuracy in unusual hours, forecast vs reality per zone. |

Recent-demand inputs always come from the last 4 weeks of downloaded TLC data (TLC publishes about two months
late). NYC stopped publishing construction-permit locations in July 2025, so live road work is shown as
"not available" and can be entered by hand.

## Data sources

| Data | Link | Joined on |
|---|---|---|
| TLC trip records (yellow, green, HVFHV) | https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page | — |
| Taxi zone lookup + shapefile | https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv, `.../misc/taxi_zones.zip` | zone |
| Hourly weather (Open-Meteo archive, Central Park) | https://open-meteo.com/en/docs/historical-weather-api | hour |
| NYC Permitted Event Information – Historical | https://data.cityofnewyork.us/d/bkfu-528j | borough × hour |
| Street Construction Permits (2022–Present) | https://data.cityofnewyork.us/d/tqtj-sjs8 | zone × day |
| *Live:* weather forecast | https://api.open-meteo.com/v1/forecast | hour |
| *Live:* upcoming permitted events | https://data.cityofnewyork.us/d/tvpp-9vvx | borough × hour |
| US + New York State holidays | `holidays` Python package | date |

## How to run

Requirements: Python 3.11–3.13 (**3.12 recommended**; 3.14 is not supported by Spark 3.5) and Java 17 or 21.
The full data is 25 GB on disk (36 GB uncompressed) plus Spark scratch space. On Windows, use WSL2.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Quick demo (no downloads, synthetic data)

```bash
make demo                                      # synthetic data + whole pipeline (~5 min)
make serve ENV=config/synthetic.env            # API        -> http://localhost:8000/docs
make ui    ENV=config/synthetic.env            # dashboard  -> http://localhost:8501
make mlflow-ui                                 # experiments -> http://localhost:5000
```

The synthetic data has the real files' layout and **planted effects** (closure −15%, neighbour +6%, rain,
snow, holidays). The analysis recovers them, which validates the method. Never report these numbers as findings.

### Full run on the real data

```bash
make clean                                     # remove synthetic data first
make download    ENV=config/full.env           # Jan 2022 – Dec 2025, yellow + green + Uber/Lyft
make size-report ENV=config/full.env           # rows + uncompressed GB -> reports/dataset_size.md
make pipeline    ENV=config/full.env           # silver -> external -> gold -> train -> analyze
make serve       ENV=config/full.env           # in one terminal
make ui          ENV=config/full.env           # in another
```

`config/sample.env` runs three months as a quick end-to-end check. If Spark runs out of temporary disk space,
set `SPARK_LOCAL_DIRS` in the config to a folder on a larger drive. `TRAIN_SAMPLE_FRACTION` (0.2 in
`full.env`) controls how much of the training data the GBT uses; validation and test always use every row.

Docker: `ENV_FILE=config/full.env docker compose run --rm pipeline`, then `docker compose up api ui mlflow`.
MLflow project: `mlflow run . -P env_file=config/full.env`.
Tests: `make test`.

## Method in brief

* **Cleaning** – each monthly file is mapped to one schema; rows with bad times, unknown zones, impossible
  durations/distances/fares, the wrong month, or duplicates are removed, with counts per rule in
  `reports/silver_quality.csv`.
* **Leakage control** – 24-hour forecast horizon: no input is newer than 24 h before the target hour;
  trip characteristics are only used as 7-day lagged averages; chronological split (train ≤ Jun 2025,
  validation Jul–Sep 2025, test Oct–Dec 2025); indexers fitted on training data only.
* **Model** – StringIndexer → VectorAssembler → GBTRegressor on `log(1 + pickups)`, compared with three
  seasonal rules and two ablations. Metrics: WAPE (main), MAE, RMSE, R², overall and during
  rain/snow/holidays/events/closures.
* **Closures** – only `FULL ROADWAY CLOSURE` permits count (a broader filter marked 54.6% of zone-days as
  closed). Outcome log(actual / expected), expected = same zone, weekday and hour over the previous 4 weeks;
  regression on own and neighbouring closures with zone and date fixed effects, standard errors clustered by zone.

## Repository layout

```
ingest/          download.py (all sources), size_report.py
processing/      zones.py, silver_trips.py, external.py
features/        definitions.py (feature lists), gold.py (+ quality checks)
ml/              train.py (baselines, GBT, MLflow), disruptions.py, marts.py
serving/         app.py (FastAPI), live.py (live weather / events / road work)
ui/              app.py (Streamlit: Forecast, Explore the data, How good is the model?)
tests/           unit + integration tests
config/          run presets: synthetic.env, sample.env, full.env
data_contracts/  silver and gold schemas
docs/            ARCHITECTURE.md, DATASETS.md, PROPOSAL.md, TEAM_WORKFLOW.md
MLproject, python_env.yaml, Dockerfile, docker-compose.yml, Makefile, .github/workflows/ci.yml
```

## Team

| Member | Part | Main work |
|---|---|---|
| Syam Prasad | A – data ingestion & cleaning | downloaders, dataset size report, schema harmonisation, trip cleaning, full pipeline run |
| Bharathvaz Reddy | B – features & machine learning | weather/event/closure processing, gold features, GBT + baselines in MLflow, disruption analysis |
| Abhijith Reddy | C – API, dashboard & platform | FastAPI with live inputs, Streamlit dashboard, Docker & CI, integration tests |

Branch and pull-request rules: [docs/TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md).

## Limitations

Observed (not forecast) weather is used for training and testing; events are known only per borough;
permit locations end in July 2025, so the test months have no located closures; TLC data is only per taxi zone.
