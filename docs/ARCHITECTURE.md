# Architecture

```mermaid
flowchart LR
  subgraph Sources
    TLC[TLC Parquet<br/>yellow · green · fhvhv]
    Z[Taxi zones<br/>CSV + shapefile]
    W[Open-Meteo<br/>hourly weather]
    E[Permitted events]
    P[Construction permits]
    H[Holidays]
  end
  TLC --> B[(bronze<br/>raw files)]
  Z --> B
  W --> B
  E --> B
  P --> B
  H --> B
  B -->|silver_trips.py| S[(silver<br/>clean trips)]
  B -->|external.py, zones.py| X[(weather hourly · events borough-hour<br/>closures zone-day · zone neighbours)]
  S -->|gold.py| G[(gold<br/>zone × hour × service<br/>+ features)]
  X --> G
  G -->|train.py| M[Baselines + Spark GBT<br/>MLflow runs & registry]
  G -->|disruptions.py, marts.py| A[(marts<br/>effects, metrics, trends)]
  M --> API[FastAPI]
  A --> API
  API --> UI[Streamlit dashboard]
  A --> UI
```

| Layer | Grain | Path |
|---|---|---|
| bronze | source files as downloaded | `data/bronze/` |
| silver | one row per clean trip; weather per hour; events per borough-hour; closures per zone-day | `data/silver/` |
| gold | one row per service × zone × hour (zeros included) | `data/gold/demand` |
| marts | small tables for the dashboard and report | `data/marts/` |

Reproducibility: `scripts/run_pipeline.sh <config>` (also `make pipeline`, `mlflow run . -e main`,
`docker compose run pipeline`) rebuilds everything from bronze; settings live in `config/*.env`;
package versions are pinned; seeds are fixed; every training run logs parameters, metrics, feature
importance and the model to MLflow, and the deployed model is the registry alias `champion`.
