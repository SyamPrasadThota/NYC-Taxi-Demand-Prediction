"""Checks on a finished pipeline run (run `make demo` or `make pipeline` first)."""
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from common.config import CFG

pytestmark = pytest.mark.integration
needs_gold = pytest.mark.skipif(not (CFG.gold / "demand").exists(), reason="no gold table yet")
needs_model = pytest.mark.skipif(not Path("models/gbt_full_meta.json").exists(), reason="no trained model yet")


@needs_gold
def test_gold_matches_data_contract():
    contract = yaml.safe_load(Path("data_contracts/gold_demand.yaml").read_text())
    gold = pd.read_parquet(CFG.gold / "demand")
    for col in contract["columns"]:
        assert col["name"] in gold.columns, col["name"]
        if not col.get("nullable", True):
            assert gold[col["name"]].notna().all(), col["name"]
        if "min" in col:
            assert (gold[col["name"]].dropna() >= col["min"]).all(), col["name"]
    assert not gold.duplicated(contract["primary_key"]).any()


@needs_gold
def test_lags_look_back_exactly_n_hours():
    gold = pd.read_parquet(CFG.gold / "demand", filters=[("service", "==", CFG.services[0])])
    z = gold[gold["pu_zone"] == gold["pu_zone"].min()].sort_values("hour_ts").reset_index(drop=True)
    assert (z["hour_ts"].diff().dropna() == pd.Timedelta(hours=1)).all(), "grid has gaps"
    assert (z["lag_168h"].iloc[168:].values == z["pickup_count"].iloc[:-168].values).all()


@needs_model
def test_api_endpoints(monkeypatch):
    from fastapi.testclient import TestClient

    import serving.live as live
    from serving.app import app
    from tests.fake_live import fake_http_get, fake_socrata
    monkeypatch.setattr(live, "http_get", fake_http_get)
    monkeypatch.setattr(live, "_socrata", fake_socrata)
    live._cache.clear()
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok" and set(health["services"]) == set(CFG.services)
        assert len(client.get("/zones").json()) > 0
        gold = pd.read_parquet(CFG.gold / "demand", columns=["hour_ts", "pu_zone", "service"])
        row = gold.iloc[len(gold) // 2]
        svc = str(row["service"])

        # past hour in the data -> recorded inputs + the real count
        r = client.post("/forecast", json={"zone_id": int(row["pu_zone"]), "service": svc,
                                           "datetime": row["hour_ts"].isoformat()})
        assert r.status_code == 200, r.text
        assert r.json()["mode"] == "historical" and r.json()["actual_pickups"] is not None

        # tomorrow -> live inputs, user can override
        tomorrow = (live.now_nyc() + pd.Timedelta(days=1)).floor("h").isoformat()
        inp = client.post("/inputs", json={"service": svc, "datetime": tomorrow}).json()
        assert inp["mode"] == "live" and inp["sources"]["weather"].startswith("live weather")
        r = client.post("/forecast/zones", json={"service": svc, "datetime": tomorrow, "weather_source": "manual",
                                                 "precipitation": 5.0, "temperature": 10.0})
        assert r.status_code == 200 and r.json()["weather"]["is_raining"] == 1
        assert r.json()["sources"]["weather"] == "entered by user"

        # two months ahead -> events and closures are mandatory
        later = (live.now_nyc() + pd.Timedelta(days=60)).floor("h").isoformat()
        inp = client.post("/inputs", json={"service": svc, "datetime": later}).json()
        assert inp["mode"] == "manual" and inp["required"] == ["boroughs"]
        r = client.post("/forecast/zones", json={"service": svc, "datetime": later})
        assert r.status_code == 422 and r.json()["detail"]["missing_boroughs"]
        filled = {b["borough"]: {"major_events": 0, "other_events": 1, "road_closures_per_zone": 0.5}
                  for b in inp["boroughs"]}
        r = client.post("/forecast/zones", json={"service": svc, "datetime": later, "boroughs": filled})
        assert r.status_code == 200 and r.json()["total_predicted"] > 0
        assert r.json()["sources"]["closures"] == "entered by user" and r.json()["by_borough"]

        assert client.post("/forecast", json={"zone_id": 1, "service": "bus", "datetime": later}).status_code == 422
        assert len(client.get("/feature-importance?top=5").json()) == 5
        assert "closure_effect" in client.get("/disruptions").json()


@needs_model
def test_model_beats_last_week_baseline():
    m = json.loads((CFG.marts / "metrics.json").read_text())
    assert m["models"]["gbt_full"]["test"]["wape"] < m["models"]["baseline_last_week"]["test"]["wape"]
