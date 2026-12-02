# Usage:  make <target> ENV=config/sample.env      (default ENV=config/full.env)
ENV ?= config/full.env
RUN = set -a && . ./$(ENV) && set +a && MLFLOW_DISABLE_AGENT_HINT=1
PY ?= python

.PHONY: help setup download size-report silver external gold train analyze pipeline serve ui mlflow-ui test synthetic demo clean

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' Makefile | sed 's/:.*##/\t/'

setup:           ## install Python dependencies
	$(PY) -m pip install -r requirements.txt

download:        ## download raw data for the ENV period into data/bronze
	$(RUN) $(PY) -m ingest.download

size-report:     ## rows and uncompressed GB per source -> reports/dataset_size.md
	$(RUN) $(PY) -m ingest.size_report

silver:          ## zones + clean trips (bronze -> silver)
	$(RUN) $(PY) -m processing.zones && $(RUN) $(PY) -m processing.silver_trips

external:        ## weather, holidays, events, road-work closures
	$(RUN) $(PY) -m processing.external

gold:            ## zone x hour x service feature table + quality checks
	$(RUN) $(PY) -m features.gold

train:           ## baselines, GBT, ablations -> MLflow + data/marts
	$(RUN) $(PY) -m ml.train

analyze:         ## disruption analysis + dashboard marts
	$(RUN) $(PY) -m ml.disruptions && $(RUN) $(PY) -m ml.marts

pipeline:        ## everything after download, in order
	scripts/run_pipeline.sh $(ENV)

serve:           ## FastAPI on :8000 (docs at /docs)
	$(RUN) uvicorn serving.app:app --host 0.0.0.0 --port 8000

ui:              ## Streamlit dashboard on :8501
	$(RUN) streamlit run ui/app.py --server.port 8501

mlflow-ui:       ## MLflow experiment browser on :5000
	mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000

synthetic:       ## generate SYNTHETIC test data in data/bronze
	$(PY) scripts/make_synthetic_data.py --services yellow,green,fhvhv

demo:            ## synthetic data + full pipeline (no downloads needed)
	$(MAKE) synthetic && $(MAKE) pipeline ENV=config/synthetic.env

test:            ## unit tests (+ integration tests if a pipeline run exists)
	$(RUN) $(PY) -m pytest -q

clean:           ## delete generated data, models and runs (keeps nothing!)
	rm -rf data models mlruns reports spark-warehouse
