"""Live inputs must be counted exactly like the training data (same filters, same grain)."""
import pandas as pd
import pytest

from common.config import CFG
from tests.fake_live import fake_http_get, fake_socrata

needs_ref = pytest.mark.skipif(not (CFG.ref / "zones.parquet").exists(), reason="run the pipeline first")


@pytest.fixture
def live(monkeypatch):
    import serving.live as live
    monkeypatch.setattr(live, "http_get", fake_http_get)
    monkeypatch.setattr(live, "_socrata", fake_socrata)
    live._cache.clear()
    return live


def test_permit_query_filters_types_and_dates(live):
    w = live.permit_where(pd.Timestamp("2026-12-03").date())
    assert "issuedworkstartdate <= '2026-12-03T23:59:59'" in w
    assert "issuedworkenddate >= '2026-12-03T00:00:00'" in w
    assert "upper(permittypedesc) like '%FULL ROADWAY CLOSURE%'" in w
    assert "NOT upper(permittypedesc) like '%SIDEWALK%'" in w


def test_like_terms_only_for_plain_word_lists(live):
    assert live._like_terms("ROADWAY|STREET OPENING") == ["ROADWAY", "STREET OPENING"]
    assert live._like_terms(r"ROAD.*WAY") == []        # real regex: filtered in pandas instead


def test_events_counted_for_the_hour(live):
    ev, src = live.events_by_borough(pd.Timestamp("2026-12-03 18:00"))
    ev = ev.set_index("borough")
    # Manhattan: parade (major, full closure) + street event; the two datasets overlap -> no double count
    assert ev.loc["Manhattan", "event_count"] == 2
    assert ev.loc["Manhattan", "event_major_count"] == 1
    assert ev.loc["Manhattan", "event_full_closure_count"] == 1
    # Brooklyn: film shoot excluded, festival counted
    assert ev.loc["Brooklyn", "event_count"] == 1
    ev9, _ = live.events_by_borough(pd.Timestamp("2026-12-03 09:00"))
    assert "Manhattan" not in set(ev9["borough"])     # nothing active at 9 AM


@needs_ref
def test_closures_counted_per_zone(live):
    import geopandas as gpd
    zones = gpd.read_parquet(CFG.ref / "zone_shapes_2263.parquet")
    nb = pd.read_parquet(CFG.ref / "zone_neighbors.parquet")
    day = pd.Timestamp("2026-12-03").date()
    c, src = live.closures_by_zone(day, zones, nb)
    first = pd.read_parquet(CFG.ref / "zones.parquet").dropna(subset=["centroid_lat"]).iloc[0]["LocationID"]
    row = c.set_index("pu_zone").loc[int(first)]
    # zone 1 has: a 6-day full closure + a 1-day closure starting today; sidewalk, lane-occupancy and
    # 90-day permits are dropped
    assert row["closure_count"] == 2 and row["closure_starts"] == 1
    assert len(c) == len(zones)
    # neighbour counts are the sum over touching zones
    touching = nb[nb["LocationID"] == first]["neighbor_id"]
    assert row["neighbor_closure_count"] == c.set_index("pu_zone").loc[touching, "closure_count"].sum()


def test_live_weather_for_hour(live):
    w, src = live.weather_for_hour(pd.Timestamp("2026-12-03 18:00"))
    assert src.startswith("live weather forecast") and w["precipitation"] > 0     # day 3 is wet at 18:00
    w, src = live.weather_for_hour(pd.Timestamp("2026-12-03 09:00"))
    assert w["precipitation"] == 0


@needs_ref
def test_typical_weather_is_a_typical_hour(live):
    w, src = live.typical_weather(pd.Timestamp("2027-03-06 18:00"))
    assert "previous years" in src
    assert w["precipitation"] == 0                    # median hour is dry even though it rains 1 day in 3
    assert 0 < w["share_rainy_hours"] < 1


@needs_ref
def test_permits_without_locations_are_reported_not_counted_as_zero(live, monkeypatch):
    import geopandas as gpd
    from tests.fake_live import fake_socrata

    def no_locations(dataset, select, where, **kw):
        df = fake_socrata(dataset, select, where)
        return df.assign(wkt=None) if dataset == "tqtj-sjs8" else df

    monkeypatch.setattr(live, "_socrata", no_locations)
    zones = gpd.read_parquet(CFG.ref / "zone_shapes_2263.parquet")
    nb = pd.read_parquet(CFG.ref / "zone_neighbors.parquet")
    c, msg = live.closures_by_zone(pd.Timestamp("2026-12-04").date(), zones, nb)
    assert c is None and "no longer publishes" in msg
