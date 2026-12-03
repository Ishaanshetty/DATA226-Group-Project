from datetime import date

from pyspark.sql import functions as F

from lbviral.config import LabelConfig
from lbviral.etl.labels import future_peak, viral_condition

W0, W1, W2, W3 = date(2026, 9, 7), date(2026, 9, 14), date(2026, 9, 21), date(2026, 9, 28)


def test_future_peak_takes_max_of_next_two_weeks(spark):
    weekly = spark.createDataFrame(
        [("a", W0, 10), ("a", W1, 25), ("a", W2, 40), ("a", W3, 99), ("b", W0, 5)],
        "track_key string, week date, listeners int",
    )
    fp = {(r.track_key, r.week): r.future_peak_listeners for r in future_peak(weekly, 2).collect()}
    assert fp[("a", W0)] == 40  # max(W1=25, W2=40); W3 is beyond the horizon
    assert fp[("a", W1)] == 99
    assert ("b", W0) not in fp  # no future listens -> missing, treated as 0 later


def test_viral_condition_requires_ratio_and_floor(spark):
    cfg = LabelConfig(min_listeners=5, growth_ratio=3.0, min_future_listeners=30, horizon_weeks=2)
    df = spark.createDataFrame(
        [(10, 30), (10, 29), (20, 59), (5, 100), (10, None)],
        "listeners int, fp int",
    )
    got = [r.v for r in df.select(viral_condition(F.col("listeners"), F.col("fp"), cfg).alias("v")).collect()]
    assert got == [1, 0, 0, 1, 0]


def test_future_peak_respects_horizon(spark):
    weekly = spark.createDataFrame(
        [("a", W0, 10), ("a", W1, 12), ("a", W2, 90)],
        "track_key string, week date, listeners int",
    )
    fp = {(r.track_key, r.week): r.future_peak_listeners for r in future_peak(weekly, 1).collect()}
    assert fp[("a", W0)] == 12  # W2's spike is two weeks out, beyond a 1-week horizon
    assert fp[("a", W1)] == 90
    assert ("a", W2) not in fp
