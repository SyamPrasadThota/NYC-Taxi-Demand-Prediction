"""Central configuration. Every setting can be overridden with an environment variable,
so the same code runs on the 3-month sample, the full 2022-2025 data, CI and Docker."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _list(name: str, default: str) -> list[str]:
    return [x.strip() for x in _env(name, default).split(",") if x.strip()]


@dataclass(frozen=True)
class Config:
    # ---- paths ---------------------------------------------------------------
    data_dir: Path = Path(_env("DATA_DIR", "data"))
    reports_dir: Path = Path(_env("REPORTS_DIR", "reports"))

    # ---- scope ---------------------------------------------------------------
    start_month: str = _env("START_MONTH", "2022-01")   # inclusive, YYYY-MM
    end_month: str = _env("END_MONTH", "2025-12")       # inclusive, YYYY-MM
    # yellow, green, fhvhv (fhvhv = Uber/Lyft; large, but helps the >10 GB requirement)
    services: list[str] = field(default_factory=lambda: _list("SERVICES", "yellow,green"))

    # ---- modelling -----------------------------------------------------------
    # How far ahead we forecast. 24 = day-ahead: lag features never look closer than 24h.
    horizon_hours: int = int(_env("FORECAST_HORIZON_HOURS", "24"))
    train_end: str = _env("TRAIN_END", "2025-06-30 23:00:00")
    val_end: str = _env("VAL_END", "2025-09-30 23:00:00")
    train_sample_fraction: float = float(_env("TRAIN_SAMPLE_FRACTION", "1.0"))
    gbt_max_iter: int = int(_env("GBT_MAX_ITER", "60"))
    gbt_max_depth: int = int(_env("GBT_MAX_DEPTH", "7"))
    # Ablations show what weather / events / closures add. Empty string disables them.
    ablations: list[str] = field(default_factory=lambda: _list("ABLATIONS", "no_external,no_events_closures"))
    # Zones with fewer pickups than this over the whole period are dropped per service
    min_zone_pickups: int = int(_env("MIN_ZONE_PICKUPS", "500"))
    seed: int = int(_env("SEED", "42"))

    # ---- external data -------------------------------------------------------
    weather_lat: float = float(_env("WEATHER_LAT", "40.7812"))   # Central Park
    weather_lon: float = float(_env("WEATHER_LON", "-73.9665"))
    max_event_hours: int = int(_env("MAX_EVENT_HOURS", "72"))
    max_closure_days: int = int(_env("MAX_CLOSURE_DAYS", "30"))

    # ---- MLflow / serving ----------------------------------------------------
    mlflow_uri: str = _env("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db")
    experiment: str = _env("MLFLOW_EXPERIMENT", "nyc_taxi_demand")
    model_name: str = _env("MODEL_NAME", "nyc_taxi_demand")
    api_url: str = _env("API_URL", "http://localhost:8000")

    # ---- derived paths -------------------------------------------------------
    @property
    def bronze(self) -> Path:
        return self.data_dir / "bronze"

    @property
    def silver(self) -> Path:
        return self.data_dir / "silver"

    @property
    def gold(self) -> Path:
        return self.data_dir / "gold"

    @property
    def marts(self) -> Path:
        return self.data_dir / "marts"

    @property
    def ref(self) -> Path:
        """Small reference tables (zones, neighbours, holidays)."""
        return self.data_dir / "ref"

    def months(self) -> list[str]:
        y, m = map(int, self.start_month.split("-"))
        ey, em = map(int, self.end_month.split("-"))
        out = []
        while (y, m) <= (ey, em):
            out.append(f"{y:04d}-{m:02d}")
            m += 1
            if m == 13:
                y, m = y + 1, 1
        return out

    def years(self) -> list[int]:
        return sorted({int(m[:4]) for m in self.months()})

    def is_synthetic(self) -> bool:
        return (self.data_dir / "SYNTHETIC").exists()


CFG = Config()

# Taxi zones 264 ("Unknown") and 265 ("Outside of NYC") are not real places.
INVALID_ZONES = (264, 265)
MAX_ZONE_ID = 263
