#!/usr/bin/env bash
# Copy one team member's files from the full project (unzipped nyc-taxi-demand.zip) into a git repo folder.
#   bash scripts/copy_part.sh <base|A|B|C> <full project folder> <repo folder>
# base = shared setup (repo owner, first) | A = data ingestion & cleaning
# B    = external data, features, ML, live data | C = API, dashboard, Docker, CI, docs
set -euo pipefail
PART=${1:?part: base, A, B or C}; SRC=${2:?full project folder}; DST=${3:?repo folder}
case "$PART" in
  base) FILES=(README.md requirements.txt .gitignore Makefile python_env.yaml pytest.ini
               config/full.env config/sample.env config/synthetic.env
               common/__init__.py common/config.py common/spark.py common/io.py
               tests/conftest.py scripts/run_pipeline.sh scripts/copy_part.sh docs/PROPOSAL.md) ;;
  A) FILES=(ingest/__init__.py ingest/download.py ingest/size_report.py
            processing/__init__.py processing/zones.py processing/silver_trips.py
            data_contracts/silver_trips.yaml scripts/make_synthetic_data.py
            tests/test_silver_cleaning.py docs/DATASETS.md) ;;
  B) FILES=(processing/external.py features/__init__.py features/definitions.py features/gold.py
            common/metrics.py common/tracking.py ml/__init__.py ml/train.py ml/disruptions.py ml/marts.py
            data_contracts/gold_demand.yaml MLproject serving/live.py
            tests/test_definitions.py tests/test_external.py tests/fake_live.py tests/test_live.py) ;;
  C) FILES=(serving/__init__.py serving/app.py ui/__init__.py ui/app.py Dockerfile docker-compose.yml
            .github/workflows/ci.yml .github/pull_request_template.md .github/ISSUE_TEMPLATE/task.md
            tests/test_integration.py docs/ARCHITECTURE.md docs/TEAM_WORKFLOW.md) ;;
  *) echo "unknown part $PART"; exit 1 ;;
esac
for f in "${FILES[@]}"; do
  mkdir -p "$DST/$(dirname "$f")"
  cp "$SRC/$f" "$DST/$f"
  echo "copied $f"
done
[[ "$PART" == base ]] && chmod +x "$DST/scripts/"*.sh || true
