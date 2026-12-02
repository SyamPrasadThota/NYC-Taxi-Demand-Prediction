#!/usr/bin/env bash
# Run every step from raw files to trained model and dashboard tables, in order.
#   scripts/run_pipeline.sh config/sample.env           (real 3-month sample)
#   scripts/run_pipeline.sh config/full.env --download  (also downloads the raw data)
set -euo pipefail
ENV_FILE="${1:-config/full.env}"
set -a; source "$ENV_FILE"; set +a
export MLFLOW_DISABLE_AGENT_HINT=1
echo ">> using $ENV_FILE  ($START_MONTH..$END_MONTH, services $SERVICES)"
if [[ "${2:-}" == "--download" ]]; then python -m ingest.download; fi
python -m ingest.size_report
python -m processing.zones
python -m processing.silver_trips
python -m processing.external
python -m features.gold
python -m ml.train
python -m ml.disruptions
python -m ml.marts
echo ">> done. Start the API with 'make serve' and the dashboard with 'make ui'."
