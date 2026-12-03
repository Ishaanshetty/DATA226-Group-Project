"""Spark Structured Streaming: Kafka listens -> live weekly track features -> scores.

    python -m lbviral.streaming.stream_features

* source: Kafka topic ``listens`` (keyed by track_key), at most ``--max-offsets``
  offsets per micro-batch so a backlog is drained at a bounded rate (backpressure)
* event-time weekly tumbling windows aligned to Monday (same grain as the batch
  gold table); event time is the listen's ``listened_at`` in the payload, not the
  Kafka append timestamp
* 1-day watermark: listens up to a day late still update their week, after that
  the window state is dropped
* processing-time trigger (``--trigger``), update output mode, ``foreachBatch``:
  join the live counts with batch history (lags, artist stats, track age) using
  the *same* feature function as training, score with the champion model, push
  the current week to Redis (``leaderboard:live``) and log every row to parquet
* delivery semantics: offsets and window state are checkpointed, so after a
  restart each listen is counted once in the state. The sinks are idempotent per
  micro-batch (Redis overwrites, parquet overwrites ``batch_id=N``), so a batch
  replayed after a crash leaves the same result: effectively exactly-once
  end to end.

History and the second replay week: the batch gold tables end with the last
week before the replay (2026-10-26 on the real data). By default the job also
aggregates the *complete* replay weeks with the batch functions
(``weekly_track_agg`` / ``weekly_artist_agg``), which stands in for the nightly
batch ETL closing last week. Lags only look at weeks strictly before the week
being scored, so a week-2 track gets its real week-1 listeners as
``listeners_lag1`` instead of 0, and no future information is used. Pass
``--no-replay-history`` to reproduce the old behaviour.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import mlflow.spark
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from lbviral import config
from lbviral.config import FEATURE_COLS, LABELS, SERVICES
from lbviral.etl.features import (
    ARTIST_WEEKLY_DIR,
    add_history_features,
    complete_weeks,
    weekly_artist_agg,
    weekly_track_agg,
)
from lbviral.ml.evaluate import with_score
from lbviral.serving import feature_store
from lbviral.spark import get_spark

SCHEMA = T.StructType([
    T.StructField("listened_at", T.TimestampType()),
    T.StructField("user_id", T.LongType()),
    T.StructField("track_key", T.StringType()),
    T.StructField("artist_key", T.StringType()),
    T.StructField("recording_name", T.StringType()),
    T.StructField("artist_name", T.StringType()),
])


def live_week_counts(events: DataFrame) -> DataFrame:
    # Spark windows are aligned to the epoch (a Thursday); +4 days => Monday.
    return (
        events.withWatermark("listened_at", "1 day")
        .groupBy(F.window("listened_at", "7 days", "7 days", "4 days").alias("w"), "track_key")
        .agg(
            F.count("*").alias("listens"),
            F.approx_count_distinct("user_id").alias("listeners"),
            F.approx_count_distinct(F.to_date("listened_at")).alias("days_active"),
            F.last("recording_name").alias("recording_name"),
            F.last("artist_name").alias("artist_name"),
            F.max("listened_at").alias("last_event"),
        )
        .select(F.to_date("w.start").alias("week"), "track_key", "listens", "listeners", "days_active",
                "recording_name", "artist_name", "last_event")
    )


def project_full_week(batch: DataFrame) -> DataFrame:
    """Scale a week still in progress up to a full week so it is comparable to the
    complete weeks the model was trained on (otherwise growth looks negative early
    in the week). Elapsed time = latest event seen in this micro-batch - week start.
    """
    now = batch.agg(F.max("last_event")).first()[0]
    elapsed_days = F.greatest(
        F.lit(1.0),
        F.least(F.lit(7.0), (F.lit(now).cast("long") - F.col("week").cast("timestamp").cast("long")) / 86400.0),
    )
    factor = F.lit(7.0) / elapsed_days
    return (
        batch.withColumn("listeners", F.round(F.col("listeners") * factor).cast("long"))
        .withColumn("listens", F.round(F.col("listens") * factor).cast("long"))
        .withColumn("week_progress", elapsed_days / 7.0)
        .drop("last_event")
    )


def load_history(
    spark: SparkSession,
    weekly_dir: Path = config.WEEKLY_DIR,
    artist_dir: Path = ARTIST_WEEKLY_DIR,
    tracks_dir: Path = config.TRACKS_DIR,
    replay_dir: Path | None = config.REPLAY_DIR,
) -> tuple[DataFrame, DataFrame, DataFrame, DataFrame]:
    """Static history for ``add_history_features``: (weekly, artist_weekly, tracks, first_seen).

    With ``replay_dir`` set, the complete replay weeks are added with the same
    batch aggregations as gold, so the second replay week has its lag features.
    """
    weekly_all = spark.read.parquet(str(weekly_dir)).select("track_key", "week", "listens", "listeners",
                                                            "days_active")
    artist_all = spark.read.parquet(str(artist_dir)).select("artist_key", "week", "artist_listeners",
                                                            "artist_tracks")
    tracks = spark.read.parquet(str(tracks_dir)).select("track_key", "artist_key")
    if replay_dir is not None and Path(replay_dir).exists():
        replay = spark.read.parquet(str(replay_dir)).select("listen_date", "user_id", "track_key", "artist_key")
        first_week, last_week = complete_weeks(replay)
        if first_week <= last_week:
            closed = (F.col("week") >= F.lit(first_week)) & (F.col("week") <= F.lit(last_week))
            gold_last = weekly_all.agg(F.max("week")).first()[0]
            new = F.col("week") > F.lit(gold_last)  # never double-count a week already in gold
            weekly_all = weekly_all.unionByName(weekly_track_agg(replay).where(closed & new))
            artist_all = artist_all.unionByName(weekly_artist_agg(replay).where(closed & new))
            # Tracks first seen in the replay need their artist for the artist-lag join.
            replay_tracks = (replay.groupBy("track_key", "artist_key").count().groupBy("track_key")
                             .agg(F.max_by("artist_key", "count").alias("artist_key")))
            tracks = tracks.unionByName(replay_tracks.join(tracks, "track_key", "left_anti"))
            print(f"history: + replay weeks {first_week}..{last_week} (gold ends {gold_last})", flush=True)
    last = weekly_all.agg(F.max("week")).first()[0]
    weekly = weekly_all.where(F.col("week") >= F.date_sub(F.lit(last), 7 * 5)).cache()
    first_seen = weekly_all.groupBy("track_key").agg(F.min("week").alias("first_week")).cache()
    artist_weekly = artist_all.where(F.col("week") >= F.date_sub(F.lit(last), 7 * 2)).cache()
    return weekly, artist_weekly, tracks.cache(), first_seen


def ensure_topic(bootstrap: str, topic: str, partitions: int = 4) -> None:
    """Create the Kafka topic if it does not exist yet.

    ``make clean-stream`` deletes the topic and the producer only re-creates it (broker auto-create)
    on its first write. Spark's Kafka source fails the query with UnknownTopicOrPartitionException
    if it subscribes first, so the streamer creates the topic itself; the call is idempotent.
    """
    from confluent_kafka.admin import AdminClient, NewTopic

    admin = AdminClient({"bootstrap.servers": bootstrap})
    if topic in admin.list_topics(timeout=10).topics:
        return
    for fut in admin.create_topics([NewTopic(topic, num_partitions=partitions, replication_factor=1)]).values():
        try:
            fut.result()
        except Exception as exc:  # created concurrently by the producer, or still being deleted
            if "TOPIC_ALREADY_EXISTS" not in str(exc):
                raise
    print(f"created Kafka topic {topic!r} ({partitions} partitions)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trigger", default="10 seconds", help="processing-time trigger interval")
    ap.add_argument("--max-offsets", type=int, default=500_000, help="maxOffsetsPerTrigger (backpressure)")
    ap.add_argument("--top", type=int, default=500, help="live tracks pushed to Redis per micro-batch")
    ap.add_argument("--stale-days", type=float, default=1.0,
                    help="drop live-board tracks not re-scored for this many days of event time (0 = keep)")
    ap.add_argument("--checkpoint", default=str(config.CHECKPOINT_DIR / "stream_features"))
    ap.add_argument("--no-replay-history", action="store_true",
                    help="history = batch gold only (week-2 lags fall back to 0)")
    args = ap.parse_args()
    problem = config.sample_isolation_problem()
    if problem:
        raise SystemExit(f"refusing to stream: {problem}")

    spark = get_spark("lbviral-stream", kafka=True)
    mlflow.set_tracking_uri(SERVICES.mlflow_uri)
    model = mlflow.spark.load_model(f"models:/{SERVICES.model_name}@{SERVICES.model_alias}")

    weekly, artist_weekly, tracks, first_seen = load_history(
        spark, replay_dir=None if args.no_replay_history else config.REPLAY_DIR)

    ensure_topic(SERVICES.kafka_bootstrap, SERVICES.kafka_topic)
    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", SERVICES.kafka_bootstrap)
        .option("subscribe", SERVICES.kafka_topic)
        .option("startingOffsets", "earliest")
        .option("maxOffsetsPerTrigger", args.max_offsets)
        .load()
    )
    events = raw.select(F.from_json(F.col("value").cast("string"), SCHEMA).alias("e")).select("e.*")
    live = live_week_counts(events)

    def score_batch(batch: DataFrame, batch_id: int) -> None:
        # The micro-batch is read by several actions below; persist it so the
        # Kafka read and the stateful aggregation are not recomputed for each.
        batch = batch.persist()
        try:
            if batch.isEmpty():
                return
            projected = project_full_week(batch).cache()
            current = projected.where(F.col("listeners") >= LABELS.min_listeners)
            names = current.select("track_key", "week", "recording_name", "artist_name", "week_progress")
            feats = add_history_features(
                current.drop("recording_name", "artist_name", "week_progress"), weekly, artist_weekly, tracks,
                first_seen,
            )
            scored = (
                with_score(model.transform(feats))
                .select("track_key", "week", "score", *FEATURE_COLS)
                .join(names, ["track_key", "week"], "left")
                .withColumn("week", F.col("week").cast("string"))
                .cache()
            )
            # Idempotent per micro-batch: a batch replayed after a crash overwrites its own folder.
            scored.write.mode("overwrite").parquet(str(config.STREAM_OUT_DIR / f"batch_id={batch_id}"))
            # Redis holds only the newest week: late listens for last week (allowed by the
            # watermark) must not overwrite a track's current-week entry.
            week = scored.agg(F.max("week")).first()[0]
            r = feature_store.client()
            prev_week = r.hget("meta:stream", "week")
            if prev_week and week and week < prev_week:
                # Only late listens for an earlier week (allowed by the watermark): they are in the
                # parquet log above, but must not write old-week scores onto the current board.
                print(f"batch {batch_id}: late listens for {week} only, live board unchanged", flush=True)
                scored.unpersist()
                projected.unpersist()
                return
            if not week:
                # No track reached the candidate threshold. Tracks of the current week that this
                # batch projected below it still leave the board; the stored week is kept.
                if prev_week:
                    low = projected.where(F.col("week").cast("string") == F.lit(prev_week)).select("track_key")
                    feature_store.publish_live(r, [], [row.track_key for row in low.toLocalIterator()], args.top)
                print(f"batch {batch_id}: no candidate tracks, live board kept", flush=True)
                scored.unpersist()
                projected.unpersist()
                return
            cur = scored.where(F.col("week") == week).withColumn("batch_id", F.lit(batch_id))
            # track_key breaks score ties, so a replayed micro-batch picks the same `top` tracks.
            top = cur.orderBy(F.desc("score"), F.asc("track_key")).limit(args.top).collect()
            # Every other track this batch touched in the newest week: re-scored below the cut, or
            # projected below the candidate threshold. Their old board entries are now stale.
            touched = projected.where(F.col("week").cast("string") == F.lit(week)).select("track_key")
            evict = [row.track_key for row in touched.toLocalIterator()]
            if prev_week and week > prev_week:
                r.delete(feature_store.LEADERBOARDS["live"])  # new week: start a fresh live board
            n = feature_store.publish_live(r, [row.asDict() for row in top], evict, args.top)
            progress = max((row.week_progress or 0.0) for row in top) if top else 0.0
            stale = feature_store.evict_stale_live(r, progress, args.stale_days / 7.0) if args.stale_days > 0 else 0
            r.hset("meta:stream", mapping={"batch_id": batch_id, "updated_tracks": n, "week": week,
                                           "week_progress": round(progress, 3), "stale_dropped": stale})
            scored.unpersist()
            projected.unpersist()
            print(f"batch {batch_id}: week {week} ({progress:.0%}), scored {n} live tracks", flush=True)
        finally:
            batch.unpersist()

    query = (
        live.writeStream.outputMode("update")
        .foreachBatch(score_batch)
        .option("checkpointLocation", args.checkpoint)
        .trigger(processingTime=args.trigger)
        .start()
    )
    query.awaitTermination()


if __name__ == "__main__":
    main()
