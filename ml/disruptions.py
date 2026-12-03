"""The project's original analysis: how weather, holidays, events and road closures move demand.

For every row we compare actual pickups with an "expected" level that ignores the disruption:
the average for the same zone, weekday and hour over the previous 4 weeks (same_hour_4w_mean).
The outcome is the log ratio  y = log((actual + 1) / (expected + 1)), so  exp(b) - 1  reads as a % change.

  1. Road closures - zone x day. Two-way fixed effects (zone and date) regression of y on
     closures in the zone itself and closures in neighbouring zones, with standard errors
     clustered by zone. Own < 0 and neighbour > 0  ->  demand is displaced, not lost.
  2. Events       - borough x hour, with borough and hour fixed effects (absorbs weather etc.).
  3. Weather      - city x hour, average y by condition relative to dry, mild hours.
  4. Holidays     - city x day, average y per holiday.

Outputs: data/marts/{closure_effect,closure_buckets,event_effect,weather_effect,holiday_effect}.csv
    python -m ml.disruptions
"""
from __future__ import annotations

import os

import mlflow
import numpy as np
import pandas as pd
from pyspark.sql import functions as F

from common.config import CFG
from common.io import log, write_json
from common.spark import get_spark
from common.tracking import setup_mlflow

MIN_EXPECTED_PER_DAY = 20      # skip zone-days too small to measure a % change
# NYC stopped publishing permit locations in July 2025. After this date closures cannot be placed in
# zones, so the closure analysis stops here instead of reading "no data" as "no closures".
CLOSURE_DATA_END = os.environ.get("CLOSURE_DATA_END")      # e.g. 2025-07-10; unset = use all dates


# --------------------------------------------------------------------------- statistics
def demean_twoway(df: pd.DataFrame, cols: list[str], fe1: str, fe2: str, iters: int = 50, tol: float = 1e-10):
    """Remove two sets of fixed effects by alternating projections."""
    out = df[cols].astype(float).copy()
    for _ in range(iters):
        before = out.values.copy()
        out -= out.groupby(df[fe1]).transform("mean")
        out -= out.groupby(df[fe2]).transform("mean")
        if np.max(np.abs(out.values - before)) < tol:
            break
    return out


def ols_cluster(y: np.ndarray, X: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients with cluster-robust (CR1) standard errors."""
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    u = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    codes, uniq = pd.factorize(clusters)
    for g in range(len(uniq)):
        idx = codes == g
        s = X[idx].T @ u[idx]
        meat += np.outer(s, s)
    G, n, k = len(uniq), len(y), X.shape[1]
    adj = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    V = adj * xtx_inv @ meat @ xtx_inv
    return beta, np.sqrt(np.diag(V))


def fe_regression(df, y, xs, fe1, fe2, cluster) -> pd.DataFrame:
    d = demean_twoway(df, [y, *xs], fe1, fe2)
    beta, se = ols_cluster(d[y].values, d[xs].values, df[cluster].values)
    res = pd.DataFrame({"term": xs, "coef": beta, "se": se})
    res["ci_low"], res["ci_high"] = res["coef"] - 1.96 * res["se"], res["coef"] + 1.96 * res["se"]
    for c in ("coef", "ci_low", "ci_high"):
        res[f"pct_{c}"] = 100 * (np.exp(res[c]) - 1)
    res["n_obs"] = len(df)
    return res


def log_ratio(actual, expected):
    return np.log((actual + 1.0) / (expected + 1.0))


# --------------------------------------------------------------------------- analyses
def closure_analysis(gold) -> tuple[pd.DataFrame, pd.DataFrame]:
    zd = (gold.groupBy("service", "pu_zone", "date")
              .agg(F.sum("pickup_count").alias("actual"), F.sum("same_hour_4w_mean").alias("expected"),
                   F.max("closure_count").alias("own"), F.max("neighbor_closure_count").alias("neighbor"))
              .toPandas())
    zd = zd[zd["expected"] >= MIN_EXPECTED_PER_DAY].copy()
    if CLOSURE_DATA_END:
        zd = zd[pd.to_datetime(zd["date"]) <= pd.Timestamp(CLOSURE_DATA_END)]
        log.info("closure analysis limited to dates up to %s (%d zone-days)", CLOSURE_DATA_END, len(zd))
    zd["y"] = log_ratio(zd["actual"], zd["expected"])
    # cap counts so a handful of extreme days don't drive the slope
    zd["own_closures"] = zd["own"].clip(upper=5)
    zd["neighbor_closures"] = zd["neighbor"].clip(upper=10)
    res, buckets = [], []
    for service, g in zd.groupby("service"):
        if g["own_closures"].std() == 0:
            continue
        r = fe_regression(g, "y", ["own_closures", "neighbor_closures"], "pu_zone", "date", "pu_zone")
        res.append(r.assign(service=service))
        g = g.assign(own_bucket=pd.cut(g["own"], [-1, 0, 1, 2, np.inf], labels=["0", "1", "2", "3+"]),
                     nb_bucket=pd.cut(g["neighbor"], [-1, 0, 2, 5, np.inf], labels=["0", "1-2", "3-5", "6+"]))
        # remove the citywide daily shock before averaging, so buckets compare like with like
        g["y_adj"] = g["y"] - g.groupby("date")["y"].transform("mean")
        for col in ("own_bucket", "nb_bucket"):
            b = g.groupby(col, observed=True)["y_adj"].agg(["mean", "count", "std"]).reset_index()
            b = b.rename(columns={col: "bucket"}).assign(kind=col.replace("_bucket", ""), service=service)
            b["pct_vs_expected"] = 100 * (np.exp(b["mean"]) - 1)
            b["pct_ci"] = 100 * 1.96 * b["std"] / np.sqrt(b["count"])
            buckets.append(b)
    return (pd.concat(res, ignore_index=True) if res else pd.DataFrame(),
            pd.concat(buckets, ignore_index=True) if buckets else pd.DataFrame())


def event_analysis(gold) -> pd.DataFrame:
    bh = (gold.groupBy("service", "borough", "hour_ts")
              .agg(F.sum("pickup_count").alias("actual"), F.sum("same_hour_4w_mean").alias("expected"),
                   F.max("event_major_count").alias("major"), F.max("event_count").alias("events"),
                   F.max("event_full_closure_count").alias("full_closures"))
              .toPandas())
    bh = bh[bh["expected"] >= 5].copy()
    bh["y"] = log_ratio(bh["actual"], bh["expected"])
    bh["major_events"] = bh["major"].clip(upper=3)
    bh["other_events"] = (bh["events"] - bh["major"]).clip(lower=0, upper=10)
    bh["full_street_closures"] = bh["full_closures"].clip(upper=5)
    bh["hour_key"] = bh["hour_ts"].astype(str)
    out = []
    for service, g in bh.groupby("service"):
        xs = [x for x in ("major_events", "other_events", "full_street_closures") if g[x].std() > 0]
        if xs:
            out.append(fe_regression(g, "y", xs, "borough", "hour_key", "borough").assign(service=service))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def weather_analysis(gold) -> pd.DataFrame:
    ch = (gold.groupBy("service", "hour_ts")
              .agg(F.sum("pickup_count").alias("actual"), F.sum("same_hour_4w_mean").alias("expected"),
                   F.first("is_raining").alias("is_raining"), F.first("is_snowing").alias("is_snowing"),
                   F.first("extreme_temperature").alias("extreme_temperature"),
                   F.first("is_holiday").alias("is_holiday"), F.first("rush_hour").alias("rush_hour"))
              .toPandas())
    ch = ch[(ch["is_holiday"] == 0) & (ch["expected"] > 0)]
    ch["y"] = log_ratio(ch["actual"], ch["expected"])
    ch["condition"] = np.select(
        [ch["is_snowing"] == 1, ch["is_raining"] == 1, ch["extreme_temperature"] == 1],
        ["snow", "rain", "extreme temperature"], default="dry & mild")
    rows = []
    for (service, rush), g in ch.groupby(["service", "rush_hour"]):
        ref = g.loc[g["condition"] == "dry & mild", "y"].mean()
        for cond, gg in g.groupby("condition"):
            rows.append({"service": service, "rush_hour": int(rush), "condition": cond, "hours": len(gg),
                         "pct_vs_dry": 100 * (np.exp(gg["y"].mean() - ref) - 1),
                         "pct_ci": 100 * 1.96 * gg["y"].std() / np.sqrt(len(gg)) if len(gg) > 1 else np.nan})
    return pd.DataFrame(rows)


def holiday_analysis(gold, spark) -> pd.DataFrame:
    hol = spark.read.parquet(str(CFG.ref / "holidays.parquet")).select("date", "holiday_name", "is_holiday_eve")
    cd = (gold.groupBy("service", "date")
              .agg(F.sum("pickup_count").alias("actual"), F.sum("same_hour_4w_mean").alias("expected"))
              .join(hol, "date", "left").toPandas())
    cd["y"] = log_ratio(cd["actual"], cd["expected"])
    fallback = pd.Series(np.where(cd["is_holiday_eve"] == 1, "(holiday eve)", "normal day"), index=cd.index)
    cd["holiday_name"] = cd["holiday_name"].fillna(fallback)
    out = (cd.groupby(["service", "holiday_name"])["y"].agg(["mean", "count"]).reset_index())
    out["pct_vs_expected"] = 100 * (np.exp(out["mean"]) - 1)
    return out.drop(columns="mean").rename(columns={"count": "days"})


def main() -> None:
    spark = get_spark("disruptions")
    gold = spark.read.parquet(str(CFG.gold / "demand")).cache()
    CFG.marts.mkdir(parents=True, exist_ok=True)

    closure, buckets = closure_analysis(gold)
    events = event_analysis(gold)
    weather = weather_analysis(gold)
    holidays = holiday_analysis(gold, spark)
    outputs = {"closure_effect": closure, "closure_buckets": buckets, "event_effect": events,
               "weather_effect": weather, "holiday_effect": holidays}
    for name, df in outputs.items():
        df.to_csv(CFG.marts / f"{name}.csv", index=False)

    # plain-language verdict for the report / dashboard
    verdicts = {}
    for r in closure.groupby("service"):
        service, g = r
        own = g.set_index("term").loc["own_closures"]
        nb = g.set_index("term").loc["neighbor_closures"]
        own_sig = own["ci_high"] < 0
        nb_sig = nb["ci_low"] > 0
        verdicts[service] = (
            "displaced to neighbouring zones" if own_sig and nb_sig else
            "lost (not picked up nearby)" if own_sig and not nb_sig else
            "no clear effect")
        log.info("%s closures: own %+.1f%% [%+.1f, %+.1f], neighbour %+.1f%% [%+.1f, %+.1f] -> %s",
                 service, own["pct_coef"], own["pct_ci_low"], own["pct_ci_high"],
                 nb["pct_coef"], nb["pct_ci_low"], nb["pct_ci_high"], verdicts[service])
    write_json({"closure_verdict": verdicts, "closure_data_end": CLOSURE_DATA_END,
                "synthetic_data": CFG.is_synthetic()}, CFG.marts / "disruption_summary.json")

    setup_mlflow()
    with mlflow.start_run(run_name="disruption_analysis"):
        mlflow.set_tag("synthetic_data", str(CFG.is_synthetic()))
        for _, r in closure.iterrows():
            mlflow.log_metric(f"{r['service']}_{r['term']}_pct", float(r["pct_coef"]))
        for name in outputs:
            mlflow.log_artifact(str(CFG.marts / f"{name}.csv"))
        mlflow.log_artifact(str(CFG.marts / "disruption_summary.json"))
    spark.stop()


if __name__ == "__main__":
    main()
