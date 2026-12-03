"""Viral label definition (kept separate so it can be unit-tested and tuned)."""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from lbviral.config import LABELS, LabelConfig


def future_peak(weekly: DataFrame, horizon_weeks: int) -> DataFrame:
    """For every (track_key, week) return the max weekly listeners in weeks t+1..t+h.

    Weeks where the track had no listens count as 0 (they simply don't join).
    """
    shifted = []
    for h in range(1, horizon_weeks + 1):
        shifted.append(
            weekly.select(
                "track_key",
                F.date_sub("week", 7 * h).alias("week"),
                F.col("listeners").alias("fut"),
            )
        )
    union = shifted[0]
    for s in shifted[1:]:
        union = union.unionByName(s)
    return union.groupBy("track_key", "week").agg(F.max("fut").alias("future_peak_listeners"))


def viral_condition(listeners: Column, future_peak_listeners: Column, cfg: LabelConfig = LABELS) -> Column:
    """1 if the future peak is >= ``growth_ratio`` x this week's listeners AND >= ``min_future_listeners``.

    The floor stops tiny tracks (5 -> 15 listeners) from counting as viral. Thresholds come from
    ``config.LabelConfig`` and are logged as ``label_*`` params on every MLflow training run.
    """
    fp = F.coalesce(future_peak_listeners, F.lit(0))
    return ((fp >= listeners * F.lit(cfg.growth_ratio)) & (fp >= F.lit(cfg.min_future_listeners))).cast("int")
