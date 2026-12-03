"""Forecast accuracy metrics, computed in Spark so they scale to the full test set."""
from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def regression_metrics(df: DataFrame, label: str = "pickup_count", pred: str = "prediction") -> dict:
    """WAPE, MAE, RMSE and R2 on the original (pickup count) scale."""
    row = df.agg(
        F.count("*").alias("n"),
        F.sum(F.abs(F.col(label) - F.col(pred))).alias("abs_err"),
        F.sum(F.col(label)).alias("total"),
        F.avg(F.abs(F.col(label) - F.col(pred))).alias("mae"),
        F.sqrt(F.avg(F.pow(F.col(label) - F.col(pred), 2))).alias("rmse"),
        F.avg(F.col(label)).alias("mean_y"),
        F.sum(F.pow(F.col(label) - F.col(pred), 2)).alias("sse"),
    ).first()
    mean_y = row["mean_y"] or 0.0
    sst = df.agg(F.sum(F.pow(F.col(label) - F.lit(mean_y), 2))).first()[0] or 0.0
    return {
        "n": int(row["n"]),
        "wape": float(row["abs_err"] / row["total"]) if row["total"] else float("nan"),
        "mae": float(row["mae"]),
        "rmse": float(row["rmse"]),
        "r2": float(1 - row["sse"] / sst) if sst else float("nan"),
    }


def grouped_wape(df: DataFrame, by: list[str], label: str = "pickup_count", pred: str = "prediction") -> DataFrame:
    return (
        df.groupBy(*by)
        .agg(
            F.count("*").alias("n"),
            F.sum(label).alias("actual"),
            F.sum(pred).alias("predicted"),
            (F.sum(F.abs(F.col(label) - F.col(pred))) / F.sum(label)).alias("wape"),
            F.avg(F.abs(F.col(label) - F.col(pred))).alias("mae"),
        )
    )
