import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


@pytest.fixture
def spark():
    """A live SparkSession for each test (getOrCreate reuses it; the API test stops it on shutdown,
    so a session-wide fixture could hand later tests a stopped session)."""
    os.environ.setdefault("SPARK_DRIVER_MEMORY", "2g")
    os.environ.setdefault("SPARK_SHUFFLE_PARTITIONS", "4")
    from common.spark import get_spark
    return get_spark("tests")
