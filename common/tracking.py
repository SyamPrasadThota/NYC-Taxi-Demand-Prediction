"""MLflow setup shared by training and analysis. Everything lives under ./mlruns
(SQLite run database + artifacts), so one folder holds the whole experiment history."""
from __future__ import annotations

from pathlib import Path

import mlflow

from common.config import CFG


def setup_mlflow() -> None:
    if CFG.mlflow_uri.startswith("sqlite:///"):
        Path(CFG.mlflow_uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(CFG.mlflow_uri)
    if mlflow.get_experiment_by_name(CFG.experiment) is None:
        artifacts = Path("mlruns/artifacts").resolve()
        artifacts.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(CFG.experiment, artifact_location=artifacts.as_uri())
    mlflow.set_experiment(CFG.experiment)
