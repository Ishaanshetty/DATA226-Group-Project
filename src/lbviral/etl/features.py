"""Gold: track x week aggregates, history features and viral labels.

    python -m lbviral.etl.features

The feature logic is written so the *same* function scores both batch weeks
and live streaming windows: ``add_history_features`` only needs this week's
counts for a track plus the historical weekly tables.
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from lbviral import config
from lbviral.config import LABELS
from lbviral.etl.labels import future_peak, viral_condition
from lbviral.spark import get_spark

ARTIST_WEEKLY_DIR = config.DATA_DIR / "gold" / "artist_week_agg"


def with_week(df: DataFrame, date_col: str = "listen_date") -> DataFrame:
    """ISO week start (Monday) as a DATE."""
    return df.withColumn("week", F.to_date(F.date_trunc("week", F.col(date_col))))


def weekly_track_agg(silver: DataFrame) -> DataFrame:
    """track_key x ISO week: plays, exact unique listeners and active days."""
    return (
        with_week(silver)
        .groupBy("track_key", "week")
        .agg(
            F.count("*").alias("listens"),
            F.countDistinct("user_id").alias("listeners"),
            F.countDistinct("listen_date").alias("days_active"),
        )
    )


def weekly_artist_agg(silver: DataFrame) -> DataFrame:
    return (
        with_week(silver)
        .groupBy("artist_key", "week")
        .agg(
            F.countDistinct("user_id").alias("artist_listeners"),
            F.countDistinct("track_key").alias("artist_tracks"),
        )
    )


def track_dim(silver: DataFrame) -> DataFrame:
    """One display row per track_key (most common spelling wins)."""
    counts = silver.groupBy("track_key", "artist_key", "recording_name", "artist_name").count()
    best = counts.groupBy("track_key").agg(
        F.max_by(F.struct("artist_key", "recording_name", "artist_name"), "count").alias("b")
    )
    return best.select("track_key", "b.artist_key", "b.recording_name", "b.artist_name")


def add_history_features(
    current: DataFrame,
    weekly: DataFrame,
    artist_weekly: DataFrame,
    tracks: DataFrame,
    first_seen: DataFrame | None = None,
) -> DataFrame:
    """current: (track_key, week, listens, listeners, days_active) -> model features.

    Only weeks *before* ``week`` are joined (lags shift history forward by 1-3 weeks), so
    later weeks in ``weekly`` cannot leak into the features (see test_features).

    ``first_seen`` (track_key, first_week) defaults to the min week in ``weekly``;
    the streaming job passes it explicitly because it only keeps recent weeks.
    """
    lags = None
    for h in (1, 2, 3):
        lag = weekly.select(
            "track_key",
            F.date_add("week", 7 * h).alias("week"),
            F.col("listeners").alias(f"listeners_lag{h}"),
        )
        lags = lag if lags is None else lags.join(lag, ["track_key", "week"], "full")

    if first_seen is None:
        first_seen = weekly.groupBy("track_key").agg(F.min("week").alias("first_week"))
    artist_lag = artist_weekly.select(
        "artist_key",
        F.date_add("week", 7).alias("week"),
        F.col("artist_listeners").alias("artist_listeners_lag1"),
        F.col("artist_tracks").alias("artist_tracks_lag1"),
    )

    df = (
        current.join(lags, ["track_key", "week"], "left")
        .join(first_seen, "track_key", "left")
        .join(tracks.select("track_key", "artist_key"), "track_key", "left")
        .join(artist_lag, ["artist_key", "week"], "left")
        .fillna(0, subset=["listeners_lag1", "listeners_lag2", "listeners_lag3",
                           "artist_listeners_lag1", "artist_tracks_lag1"])
    )
    l0, l1, l2 = F.col("listeners"), F.col("listeners_lag1"), F.col("listeners_lag2")
    g1 = (l0 - l1) / (l1 + 1)
    g_prev = (l1 - l2) / (l2 + 1)
    return (
        df.withColumn("listens_per_listener", F.col("listens") / F.greatest(l0, F.lit(1)))
        .withColumn("growth_1w", g1)
        .withColumn("growth_2w", (l0 - l2) / (l2 + 1))
        .withColumn("accel", g1 - g_prev)
        .withColumn(
            "track_age_weeks",
            F.greatest(F.lit(0), F.floor(F.datediff("week", F.coalesce("first_week", "week")) / 7)),
        )
        .drop("first_week")
    )


def complete_weeks(silver: DataFrame) -> tuple:
    """First and last weeks fully covered by the silver data."""
    lo, hi = silver.agg(F.min("listen_date"), F.max("listen_date")).first()
    spark = silver.sparkSession
    row = spark.sql(
        f"""SELECT
              CASE WHEN dayofweek(DATE'{lo}') = 2 THEN DATE'{lo}'
                   ELSE date_add(to_date(date_trunc('week', DATE'{lo}')), 7) END AS first_week,
              CASE WHEN dayofweek(DATE'{hi}') = 1 THEN to_date(date_trunc('week', DATE'{hi}'))
                   ELSE date_sub(to_date(date_trunc('week', DATE'{hi}')), 7) END AS last_week"""
    ).first()
    return row.first_week, row.last_week


def build_gold(silver: DataFrame) -> tuple[DataFrame, DataFrame, DataFrame, DataFrame]:
    first_week, last_week = complete_weeks(silver)
    in_range = (F.col("week") >= F.lit(first_week)) & (F.col("week") <= F.lit(last_week))
    weekly = weekly_track_agg(silver).where(in_range)
    artist_weekly = weekly_artist_agg(silver).where(in_range)
    tracks = track_dim(silver)

    candidates = weekly.where(F.col("listeners") >= LABELS.min_listeners)
    feats = add_history_features(candidates, weekly, artist_weekly, tracks)

    last_labeled = F.date_sub(F.lit(last_week), 7 * LABELS.horizon_weeks)
    gold = (
        feats.join(future_peak(weekly, LABELS.horizon_weeks), ["track_key", "week"], "left")
        .withColumn("future_peak_listeners", F.coalesce("future_peak_listeners", F.lit(0)))
        .withColumn("labeled", (F.col("week") <= last_labeled).cast("int"))
        .withColumn(config.LABEL_COL, viral_condition(F.col("listeners"), F.col("future_peak_listeners")))
    )
    return gold, weekly, artist_weekly, tracks


def main() -> None:
    spark = get_spark("lbviral-gold")
    silver = spark.read.parquet(str(config.SILVER_DIR))
    gold, weekly, artist_weekly, tracks = build_gold(silver)

    weekly.write.mode("overwrite").partitionBy("week").parquet(str(config.WEEKLY_DIR))
    artist_weekly.write.mode("overwrite").parquet(str(ARTIST_WEEKLY_DIR))
    tracks.write.mode("overwrite").parquet(str(config.TRACKS_DIR))
    gold.write.mode("overwrite").partitionBy("week").parquet(str(config.GOLD_DIR))

    g = spark.read.parquet(str(config.GOLD_DIR))
    summary = g.groupBy("labeled").agg(F.count("*").alias("rows"), F.avg(config.LABEL_COL).alias("viral_rate"))
    summary.show()


if __name__ == "__main__":
    main()
