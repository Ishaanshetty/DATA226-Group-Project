"""Bronze: raw dump parquet -> typed listens partitioned by listen_date.

    python -m lbviral.etl.bronze [--input data/raw/parquet]

Load strategy (Week 3): full refresh. The source is a full dump, so every run
rebuilds the layer with ``mode("overwrite")``; rerunning on the same input gives
the same table (idempotent) and no backfill logic is needed. The overwrite is
not atomic (unlike the lecture's CTAS + SWAP pattern): if a run fails midway,
rerun it before the downstream layers.
"""

from __future__ import annotations

import argparse
import json

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from lbviral import config
from lbviral.spark import get_spark

BRONZE_COLS = [
    "listened_at",
    "user_id",
    "recording_msid",
    "recording_mbid",
    "recording_name",
    "artist_name",
    "artist_credit_id",
    "artist_credit_mbids",
    "release_name",
]


def to_bronze(raw: DataFrame, window_start: str | None = None) -> DataFrame:
    df = raw.select(*BRONZE_COLS).withColumn("listen_date", F.to_date("listened_at"))
    if window_start:
        df = df.where(F.col("listened_at") >= F.to_timestamp(F.lit(window_start)))
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(config.RAW_DIR / "parquet"))
    ap.add_argument("--output", default=str(config.BRONZE_DIR))
    args = ap.parse_args()

    manifest = config.RAW_DIR / "manifest.json"
    window_start = json.loads(manifest.read_text())["window_start"] if manifest.exists() else None

    spark = get_spark("lbviral-bronze")
    raw = spark.read.parquet(args.input)
    bronze = to_bronze(raw, window_start)
    # repartition by the partition column before partitionBy: one shuffle so each
    # listen_date directory gets a single ~150 MB file instead of one small file per
    # input split (the Week 7 rule: repartition only with a clear reason).
    (bronze.repartition("listen_date").write.mode("overwrite").partitionBy("listen_date").parquet(args.output))
    print(f"bronze rows: {spark.read.parquet(args.output).count():,}")


if __name__ == "__main__":
    main()
