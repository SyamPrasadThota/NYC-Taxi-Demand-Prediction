"""Train and evaluate the demand model with a chronological split, tracked in MLflow.

  * baselines: same hour last week, mean of the same hour over the previous 7 days,
    and mean of the same weekday+hour over the previous 4 weeks
  * Spark ML Pipeline: StringIndexer -> VectorAssembler -> GBTRegressor on log(1 + pickups)
  * ablations: the same model without weather/events/closures, to measure what they add
  * outputs: MLflow runs + registered model (alias "champion"), and dashboard marts in data/marts

    python -m ml.train
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import mlflow
import mlflow.spark
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel

from common.config import CFG
from common.io import log, write_json
from common.metrics import grouped_wape, regression_metrics
from common.spark import get_spark
from common.tracking import setup_mlflow
from features.definitions import ABLATIONS, CATEGORICAL, LABEL, MISSING_VALUE, feature_columns

BASELINES = {
    "baseline_last_week": "lag_168h",
    "baseline_7d_same_hour": "rolling_7d_same_hour_mean",
    "baseline_4w_same_weekday_hour": "same_hour_4w_mean",
}
CONDITIONS = ["is_raining", "is_snowing", "extreme_temperature", "is_holiday", "event_active", "road_closed"]
MODEL_DIR = "models"


def ts(s: str):
    return F.to_timestamp(F.lit(s))


def split(gold: DataFrame) -> tuple[DataFrame, DataFrame, DataFrame]:
    train = gold.filter(F.col("hour_ts") <= ts(CFG.train_end))
    val = gold.filter((F.col("hour_ts") > ts(CFG.train_end)) & (F.col("hour_ts") <= ts(CFG.val_end)))
    test = gold.filter(F.col("hour_ts") > ts(CFG.val_end))
    return train, val, test


def build_pipeline(features: list[str]) -> Pipeline:
    indexers = [StringIndexer(inputCol=src, outputCol=dst, handleInvalid="keep")
                for src, dst in CATEGORICAL.items()]
    assembler = VectorAssembler(inputCols=features, outputCol="features", handleInvalid="keep")
    gbt = GBTRegressor(featuresCol="features", labelCol="label", predictionCol="log_prediction",
                       maxIter=CFG.gbt_max_iter, maxDepth=CFG.gbt_max_depth, stepSize=0.1,
                       subsamplingRate=0.8, maxBins=64, seed=CFG.seed)
    return Pipeline(stages=[*indexers, assembler, gbt])


def predict(model, df: DataFrame, out_col: str = "prediction") -> DataFrame:
    p = model.transform(df)
    return p.withColumn(out_col, F.greatest(F.expm1("log_prediction"), F.lit(0.0))).drop(
        "features", "log_prediction", *CATEGORICAL.values())


def feature_importance(model, features: list[str]) -> pd.DataFrame:
    imp = model.stages[-1].featureImportances.toArray()
    df = pd.DataFrame({"feature": features, "importance": imp}).sort_values("importance", ascending=False)
    from features.definitions import feature_groups
    group_of = {f: g for g, fs in feature_groups(CFG.horizon_hours).items() for f in fs}
    df["group"] = df["feature"].map(group_of)
    return df


def log_spark_model(model, registered_name: str):
    """mlflow.spark.log_model; handles the `name` vs `artifact_path` change in MLflow 3."""
    try:
        info = mlflow.spark.log_model(model, name="model", registered_model_name=registered_name)
    except TypeError:
        info = mlflow.spark.log_model(model, artifact_path="model", registered_model_name=registered_name)
    return info


def main() -> None:
    spark = get_spark("train")
    setup_mlflow()
    CFG.marts.mkdir(parents=True, exist_ok=True)

    gold = spark.read.parquet(str(CFG.gold / "demand")).withColumn("label", F.log1p(F.col(LABEL).cast("double")))
    numeric_feats = [c for c in feature_columns(CFG.horizon_hours) if c not in CATEGORICAL.values()]
    gold = gold.fillna(MISSING_VALUE, subset=numeric_feats)   # e.g. no trips in a zone last week
    train, val, test = split(gold)
    if CFG.train_sample_fraction < 1:
        train = train.sample(fraction=CFG.train_sample_fraction, seed=CFG.seed)
    train = train.persist(StorageLevel.MEMORY_AND_DISK)
    n = {"train": train.count(), "val": val.count(), "test": test.count()}
    log.info("rows %s (train <= %s < val <= %s < test)", n, CFG.train_end, CFG.val_end)
    if min(n.values()) == 0:
        raise SystemExit("empty split - check TRAIN_END / VAL_END against the gold date range")

    results: dict = {"rows": n, "horizon_hours": CFG.horizon_hours, "synthetic_data": CFG.is_synthetic(),
                     "split": {"train_end": CFG.train_end, "val_end": CFG.val_end}, "models": {}}

    with mlflow.start_run(run_name=f"train_{datetime.now(timezone.utc):%Y%m%d_%H%M}") as parent:
        mlflow.log_params({"horizon_hours": CFG.horizon_hours, "train_end": CFG.train_end,
                           "val_end": CFG.val_end, "services": ",".join(CFG.services),
                           "period": f"{CFG.start_month}..{CFG.end_month}",
                           "train_sample_fraction": CFG.train_sample_fraction,
                           "synthetic_data": CFG.is_synthetic(), **{f"rows_{k}": v for k, v in n.items()}})

        # ---------------- baselines
        for name, col in BASELINES.items():
            res = {}
            for part, df in (("val", val), ("test", test)):
                res[part] = regression_metrics(df.withColumn("prediction", F.coalesce(F.col(col), F.lit(0.0))))
                mlflow.log_metrics({f"{name}_{part}_{k}": v for k, v in res[part].items() if k != "n"})
            results["models"][name] = res
            log.info("%-30s test WAPE %.3f", name, res["test"]["wape"])

        # ---------------- GBT variants
        test_preds = test
        full_model = None
        for variant in ["full", *[a for a in CFG.ablations if a in ABLATIONS]]:
            feats = feature_columns(CFG.horizon_hours, ABLATIONS[variant])
            with mlflow.start_run(run_name=f"gbt_{variant}", nested=True):
                mlflow.log_params({"variant": variant, "n_features": len(feats), "maxIter": CFG.gbt_max_iter,
                                   "maxDepth": CFG.gbt_max_depth, "seed": CFG.seed,
                                   "dropped_groups": ",".join(ABLATIONS[variant]) or "none"})
                t0 = time.time()
                model = build_pipeline(feats).fit(train)
                mlflow.log_metric("train_seconds", time.time() - t0)
                res = {}
                for part, df in (("val", val), ("test", test)):
                    res[part] = regression_metrics(predict(model, df))
                    mlflow.log_metrics({f"{part}_{k}": v for k, v in res[part].items() if k != "n"})
                results["models"][f"gbt_{variant}"] = res
                log.info("%-30s test WAPE %.3f  (val %.3f, %.0fs)", f"gbt_{variant}", res["test"]["wape"],
                         res["val"]["wape"], time.time() - t0)

                fi = feature_importance(model, feats)
                fi_path = CFG.marts / f"feature_importance_{variant}.csv"
                fi.to_csv(fi_path, index=False)
                mlflow.log_artifact(str(fi_path))
                pred_col = "prediction" if variant == "full" else f"prediction_{variant}"
                test_preds = predict(model, test_preds, pred_col)

                if variant == "full":
                    full_model = model
                    info = log_spark_model(model, CFG.model_name)
                    try:
                        client = mlflow.MlflowClient()
                        version = info.registered_model_version or client.get_latest_versions(CFG.model_name)[0].version
                        client.set_registered_model_alias(CFG.model_name, "champion", version)
                        results["registered_version"] = str(version)
                    except Exception as e:  # registry is optional (e.g. plain file store)
                        log.warning("could not set model alias: %s", e)

        # ---------------- local copy + metadata for the API
        full_model.write().overwrite().save(f"{MODEL_DIR}/gbt_full")
        meta = {"features": feature_columns(CFG.horizon_hours), "horizon_hours": CFG.horizon_hours,
                "trained_at": datetime.now(timezone.utc).isoformat(), "mlflow_run_id": parent.info.run_id,
                "model_name": CFG.model_name, "synthetic_data": CFG.is_synthetic(),
                "test_metrics": results["models"]["gbt_full"]["test"]}
        with open(f"{MODEL_DIR}/gbt_full_meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        # ---------------- marts for the dashboard
        for name, col in BASELINES.items():
            test_preds = test_preds.withColumn(name, F.coalesce(F.col(col), F.lit(0.0)))
        keep = ["service", "pu_zone", "borough", "zone_name", "hour_ts", "date", "hour", "day_of_week", LABEL,
                "prediction", *[c for c in test_preds.columns if c.startswith("prediction_")],
                *BASELINES.keys(), *CONDITIONS]
        test_preds = test_preds.select(*keep).persist(StorageLevel.MEMORY_AND_DISK)
        test_preds.write.mode("overwrite").parquet(str(CFG.marts / "test_predictions"))

        pred_cols = ["prediction", *[c for c in test_preds.columns if c.startswith("prediction_")], *BASELINES]
        rows = []
        for cond in CONDITIONS:
            for pc in pred_cols:
                g = grouped_wape(test_preds, [cond], pred=pc).toPandas()
                g = g.rename(columns={cond: "value"}).assign(condition=cond, model=pc)
                rows.append(g)
        err = pd.concat(rows, ignore_index=True)
        err.to_csv(CFG.marts / "error_by_condition.csv", index=False)

        by_zone = grouped_wape(test_preds, ["service", "pu_zone", "zone_name", "borough"]).toPandas()
        base_zone = grouped_wape(test_preds, ["service", "pu_zone"], pred="baseline_last_week").toPandas()
        by_zone = by_zone.merge(base_zone[["service", "pu_zone", "wape"]].rename(columns={"wape": "baseline_wape"}),
                                on=["service", "pu_zone"])
        by_zone.to_csv(CFG.marts / "metrics_by_zone.csv", index=False)
        by_service = {}
        for s in CFG.services:
            part = test_preds.filter(F.col("service") == s)
            by_service[s] = {pc: regression_metrics(part, pred=pc) for pc in ("prediction", "baseline_last_week")}
        results["by_service_test"] = by_service

        write_json(results, CFG.marts / "metrics.json")
        for p in ("metrics.json", "error_by_condition.csv", "metrics_by_zone.csv"):
            mlflow.log_artifact(str(CFG.marts / p))
        mlflow.set_tag("synthetic_data", str(CFG.is_synthetic()))

    log.info("done. MLflow run %s", parent.info.run_id)
    spark.stop()


if __name__ == "__main__":
    main()
