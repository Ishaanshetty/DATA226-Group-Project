"""SparkSession factory shared by every batch, ML and streaming job.

Local standalone mode (``local[*]``: one JVM, one executor thread per core), as in
the course's Week 6 setup. On a cluster only ``master`` changes.
"""

from __future__ import annotations

import os
import sys

from pyspark.sql import SparkSession

from lbviral import config


def get_spark(app_name: str, kafka: bool = False, master: str | None = None) -> SparkSession:
    # Workers must use the same interpreter as the driver (venvs, Airflow, Docker).
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    builder = (
        SparkSession.builder.appName(app_name)
        .master(master or "local[*]")
        .config("spark.driver.memory", config.SPARK_DRIVER_MEMORY)
        # Initial shuffle partition count; AQE coalesces it down per stage at runtime.
        .config("spark.sql.shuffle.partitions", config.SPARK_SHUFFLE_PARTITIONS)
        # Adaptive Query Execution (Week 7), "plan, execute, re-plan" at shuffle boundaries:
        #  1. coalescePartitions: merge small post-shuffle partitions (e.g. the
        #     track x week groupBy outputs far less data than the listens scan);
        #  2. dynamic join switching: a sort-merge join becomes a broadcast hash join
        #     when one side is small at runtime (spark.sql.adaptive.autoBroadcastJoinThreshold,
        #     which defaults to spark.sql.autoBroadcastJoinThreshold = 10 MB);
        #  3. skewJoin: split oversized sort-merge-join partitions. Note this only acts on
        #     joins. Listen counts are skewed toward popular tracks, but in this pipeline that
        #     skew sits in groupBy aggregations (handled by map-side partial aggregation, not
        #     by skewJoin). The gold joins are keyed by (track_key, week) or track_key, unique
        #     per side; only the (artist_key, week) join can be skewed (prolific artists), and
        #     skewJoin triggers only for partitions > 256 MB and > 5x the median.
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.adaptive.skewJoin.enabled", "true")
        # Week boundaries (date_trunc('week')) must not depend on the host time zone.
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.parquet.int96RebaseModeInWrite", "CORRECTED")
        .config("spark.ui.showConsoleProgress", "false")
    )
    # Optional: keep the Spark UI after a job ends (AQE plans, skew/coalesce evidence for
    # the report) by writing event logs, then view them with the Spark History Server.
    # Off by default; set SPARK_EVENT_LOG_DIR=/abs/path to enable. Does not change results.
    event_dir = os.environ.get("SPARK_EVENT_LOG_DIR")
    if event_dir:
        os.makedirs(event_dir, exist_ok=True)
        builder = builder.config("spark.eventLog.enabled", "true").config("spark.eventLog.dir", event_dir)
    if kafka:
        builder = builder.config("spark.jars.packages", config.KAFKA_SPARK_PACKAGE)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
