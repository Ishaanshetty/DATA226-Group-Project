"""Silver: clean + dedupe listens, assign a stable track_key, split off the replay tail.

    python -m lbviral.etl.silver

Full refresh like bronze (overwrite, idempotent for a fixed bronze input). The
lecture's "curation" tier: bronze = raw, silver = cleaned, gold = analytics.
Note: ``to_silver`` is evaluated three times in ``main`` (max date, silver write,
replay write), so bronze is scanned and deduplicated three times; persisting it
would trade memory for time.
"""

from __future__ import annotations

import argparse

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from lbviral import config
from lbviral.spark import get_spark


def normalize(col: str) -> F.Column:
    return F.lower(F.trim(F.regexp_replace(F.col(col), r"\s+", " ")))


def to_silver(bronze: DataFrame) -> DataFrame:
    """Drop bad rows, dedupe resubmissions and derive track/artist keys.

    track_key  = MusicBrainz recording MBID when the listen was mapped, else a
                 hash of the normalized "artist :: title" so unmapped tracks
                 (often brand-new releases - exactly the ones that go viral)
                 are not discarded.
    artist_key = first artist MBID if mapped, else normalized artist name.
    """
    text_key = F.sha2(F.concat_ws("::", normalize("artist_name"), normalize("recording_name")), 256)
    return (
        bronze.where(F.col("listened_at").isNotNull() & F.col("user_id").isNotNull())
        # Drops listens stamped in the future (client clock errors). current_timestamp()
        # makes the filter depend on run time; the dump end date would be stricter.
        .where(F.col("listened_at") <= F.current_timestamp())
        .where(F.length(F.trim("recording_name")) > 0)
        .dropDuplicates(["user_id", "listened_at", "recording_msid"])
        .withColumn(
            "track_key",
            F.when(F.col("recording_mbid").isNotNull(), F.col("recording_mbid")).otherwise(
                F.concat(F.lit("t:"), F.substring(text_key, 1, 32))
            ),
        )
        .withColumn(
            "artist_key",
            F.coalesce(F.element_at("artist_credit_mbids", 1), F.concat(F.lit("a:"), normalize("artist_name"))),
        )
        .select(
            "listened_at",
            "listen_date",
            "user_id",
            "track_key",
            "artist_key",
            "recording_name",
            "artist_name",
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-days", type=int, default=config.REPLAY_DAYS)
    args = ap.parse_args()

    spark = get_spark("lbviral-silver")
    silver = to_silver(spark.read.parquet(str(config.BRONZE_DIR)))
    max_date = silver.agg(F.max("listen_date")).first()[0]
    # Align the replay start to a Monday so no ISO week is split between the
    # batch history and the live stream.
    replay_start = F.to_date(F.date_trunc("week", F.date_sub(F.lit(max_date), args.replay_days - 1)))

    (
        silver.where(F.col("listen_date") < replay_start)
        .write.mode("overwrite")
        .partitionBy("listen_date")
        .parquet(str(config.SILVER_DIR))
    )
    (
        # Global sort (range-partitioned shuffle) so the Kafka producer can replay the
        # held-out tail in event-time order by reading the files sequentially.
        silver.where(F.col("listen_date") >= replay_start)
        .orderBy("listened_at")
        .write.mode("overwrite")
        .parquet(str(config.REPLAY_DIR))
    )
    s = spark.read.parquet(str(config.SILVER_DIR))
    print(f"silver rows: {s.count():,}  replay rows: {spark.read.parquet(str(config.REPLAY_DIR)).count():,}")


if __name__ == "__main__":
    main()
