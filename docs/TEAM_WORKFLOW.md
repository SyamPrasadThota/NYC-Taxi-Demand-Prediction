# Team workflow

## Ownership (three people; each person reviews another person's pull requests)

| Part | Person | Owns | Then, on the real data |
|---|---|---|---|
| **Base + A: data ingestion & cleaning** | repo owner | `README.md`, `requirements.txt`, `Makefile`, `config/`, `common/{config,spark,io}.py`, `ingest/`, `processing/zones.py`, `processing/silver_trips.py`, `scripts/`, `data_contracts/silver_trips.yaml`, `docs/DATASETS.md`, `docs/PROPOSAL.md` | run downloads, dataset-size report, check cleaning thresholds against `reports/silver_quality.csv` |
| **B: external data, features & ML** | member 2 | `processing/external.py`, `features/`, `ml/`, `common/{metrics,tracking}.py`, `serving/live.py`, `MLproject`, `data_contracts/gold_demand.yaml`, feature/ML/live tests | tune event & permit filters, train, run the disruption analysis, write the results section |
| **C: API, dashboard & platform** | member 3 | `serving/app.py`, `ui/`, `Dockerfile`, `docker-compose.yml`, `.github/` (CI, templates), integration tests, `docs/ARCHITECTURE.md`, this file | run API + dashboard on real outputs, demo script, backup video, slides |

`bash scripts/copy_part.sh <base|A|B|C> <full project folder> <repo folder>` copies a part's files.
Merge order: base → A → B → C. CI arrives with part C and needs all parts to pass.

## Git rules (this is graded: commits, PRs, issues, reviews, merges over a sustained period)

1. Every piece of work starts as a GitHub issue assigned to its owner (template in `.github/ISSUE_TEMPLATE`).
2. Branch per issue: `feat/<issue>-short-name`, `fix/...`, `docs/...`.
3. Open a PR early, link the issue (`Closes #12`), fill in the template.
4. Protect `main`: at least **one approving review** and green CI before merge.
5. Small PRs, merged several times a week; no data, models or `mlflow.db` in git (`.gitignore`).
6. Record decisions in PR descriptions — they become evidence for the report.

## Six-week plan

| Week | Goal | Done when |
|---|---|---|
| 1 | Repo, environment, CI green, synthetic demo runs | `make demo` passes for all four members |
| 2 | Real 3-month sample, then full download + size report | `reports/dataset_size.md` ≥ ~10 GB uncompressed |
| 3 | Full silver + gold; tune event and permit filters | `gold_quality.json` clean, filters documented |
| 4 | Baselines, GBT, ablations, MLflow | GBT beats best baseline on validation |
| 5 | Disruption analysis, API + dashboard on real outputs, tests | demo path works end to end |
| 6 | Report, slides (with contributions slide), rehearsal, backup video | submission |

If the deadline is closer than six weeks: skip HVFHV unless needed for size, set
`TRAIN_SAMPLE_FRACTION=0.2`, keep the closure-displacement analysis (it is the original contribution).

## Six-minute demo

1. Problem + data size (1 min) — `reports/dataset_size.md`.
2. Forecast page (2 min) — a past Friday 6 PM: predicted vs actual; click **Tomorrow** to show live
   weather/events/road work; switch to **By borough**; then **In 1 month** and fill in the events table.
3. Events & road closures page (1 min) — the displacement result.
4. MLflow + FastAPI `/docs` (1 min).
5. Model performance page + conclusion (1 min).
