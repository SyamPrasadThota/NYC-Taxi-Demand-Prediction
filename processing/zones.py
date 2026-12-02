"""Reference tables built from the taxi-zone lookup CSV and shapefile.

Outputs (data/ref/):
  zones.parquet           LocationID, borough, zone, service_zone, area_sqmi, centroid_lat, centroid_lon
  zone_neighbors.parquet  LocationID, neighbor_id   (zones whose borders touch)
  zones.geojson           simplified WGS84 polygons for the dashboard map
"""
from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd

from common.config import CFG, INVALID_ZONES
from common.io import log

SQFT_PER_SQMI = 5280 ** 2


def read_zone_shapes() -> gpd.GeoDataFrame:
    """Read taxi_zones.zip wherever the .shp sits inside it; one polygon per LocationID."""
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(CFG.bronze / "zones" / "taxi_zones.zip") as z:
            z.extractall(tmp)
        shp = next(Path(tmp).rglob("*.shp"))
        gdf = gpd.read_file(shp)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:2263")          # the TLC file is NY State Plane (feet)
    gdf = gdf.to_crs("EPSG:2263")
    gdf["LocationID"] = gdf["LocationID"].astype(int)
    # the official file has a few LocationIDs split across several rows -> merge them
    gdf = gdf[["LocationID", "geometry"]].dissolve(by="LocationID", as_index=False)
    return gdf


def build() -> None:
    CFG.ref.mkdir(parents=True, exist_ok=True)
    lookup = pd.read_csv(CFG.bronze / "zones" / "taxi_zone_lookup.csv")
    lookup = lookup.rename(columns={"Borough": "borough", "Zone": "zone"})
    lookup = lookup[~lookup["LocationID"].isin(INVALID_ZONES)]

    shapes = read_zone_shapes()
    shapes["area_sqmi"] = shapes.geometry.area / SQFT_PER_SQMI
    cent = shapes.geometry.representative_point().to_crs("EPSG:4326")
    shapes["centroid_lon"] = cent.x
    shapes["centroid_lat"] = cent.y

    zones = lookup.merge(shapes.drop(columns="geometry"), on="LocationID", how="left")
    zones.to_parquet(CFG.ref / "zones.parquet", index=False)

    # neighbours: polygons that touch after a 100 ft buffer (closes slivers between borders)
    buf = shapes[["LocationID", "geometry"]].copy()
    buf["geometry"] = buf.geometry.buffer(100)
    pairs = gpd.sjoin(buf, buf, predicate="intersects", lsuffix="a", rsuffix="b")
    pairs = pairs[pairs["LocationID_a"] != pairs["LocationID_b"]]
    nb = (pairs[["LocationID_a", "LocationID_b"]]
          .rename(columns={"LocationID_a": "LocationID", "LocationID_b": "neighbor_id"})
          .drop_duplicates().sort_values(["LocationID", "neighbor_id"]))
    nb.to_parquet(CFG.ref / "zone_neighbors.parquet", index=False)

    geo = shapes[["LocationID", "geometry"]].merge(lookup[["LocationID", "borough", "zone"]], on="LocationID")
    geo["geometry"] = geo.geometry.simplify(80)
    geo.to_crs("EPSG:4326").to_file(CFG.ref / "zones.geojson", driver="GeoJSON")
    shapes[["LocationID", "geometry"]].to_parquet(CFG.ref / "zone_shapes_2263.parquet", index=False)
    log.info("zones: %d zones, %d neighbour pairs (avg %.1f per zone)",
             len(zones), len(nb), len(nb) / max(1, nb["LocationID"].nunique()))


if __name__ == "__main__":
    build()
