"""One place to build the SparkSession so every step uses identical settings."""
from __future__ import annotations

import os
import sys
import time

if sys.version_info >= (3, 14):
    sys.exit(f"Python {sys.version.split()[0]} is not supported by Spark 3.5 (it cannot serialise data on 3.14+).\n"
             "Create the environment with Python 3.12, e.g.:  uv venv -p 3.12 .venv && uv pip install -r requirements.txt")

from pyspark.sql import SparkSession

# PySpark converts timestamps to/from Python datetimes using the *operating-system* time zone.
# Pin the Python process and the JVM to UTC so NYC wall-clock times never shift on any laptop.
os.environ["TZ"] = "UTC"
if hasattr(time, "tzset"):
    time.tzset()


# UTC + the flags Apache Arrow needs on Java 17/21 (used by toPandas / createDataFrame)
JAVA_OPTS = ("-Duser.timezone=UTC -Dio.netty.tryReflectionSetAccessible=true "
             "--add-opens=java.base/java.nio=ALL-UNNAMED "
             "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED")


def get_spark(app: str = "nyc-taxi-demand") -> SparkSession:
    builder = (
        SparkSession.builder.appName(app)
        .master(os.environ.get("SPARK_MASTER", "local[*]"))
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "6g"))
        .config("spark.driver.extraJavaOptions", JAVA_OPTS)
        .config("spark.executor.extraJavaOptions", JAVA_OPTS)
        .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE_PARTITIONS", "64"))
        # All TLC timestamps are NYC wall-clock times with no time zone. Running the session
        # in UTC means Spark never shifts them, so "18:00" stays "18:00" everywhere.
        .config("spark.sql.session.timeZone", "UTC")
        # Some TLC files store nanosecond timestamps; read them as longs and convert ourselves.
        .config("spark.sql.legacy.parquet.nanosAsLong", "true")
        .config("spark.sql.parquet.int96RebaseModeInRead", "CORRECTED")
        .config("spark.sql.parquet.datetimeRebaseModeInRead", "CORRECTED")
        .config("spark.sql.adaptive.enabled", "true")
        # Arrow speeds up toPandas but Spark 3.5's Arrow does not run on Java 21; off by default
        .config("spark.sql.execution.arrow.pyspark.enabled", os.environ.get("SPARK_ARROW", "false"))
        .config("spark.ui.showConsoleProgress", "false")
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel(os.environ.get("SPARK_LOG_LEVEL", "WARN"))
    return spark
