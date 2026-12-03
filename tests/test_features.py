from datetime import date, datetime

import pytest

from lbviral.etl.features import add_history_features, complete_weeks, weekly_track_agg
from lbviral.etl.silver import to_silver

W = [date(2026, 9, 7), date(2026, 9, 14), date(2026, 9, 21), date(2026, 9, 28)]


def test_to_silver_dedupes_and_keys(spark):
    rows = [
        (datetime(2026, 9, 8, 10), 1, "m1", "rec-1", "Song", "Band", 1, ["art-1"], "R", date(2026, 9, 8)),
        (datetime(2026, 9, 8, 10), 1, "m1", "rec-1", "Song", "Band", 1, ["art-1"], "R", date(2026, 9, 8)),
        (datetime(2026, 9, 8, 11), 2, "m2", None, " New  Song", "Indie", None, None, None, date(2026, 9, 8)),
        (datetime(2026, 9, 8, 12), 3, "m3", None, "", "Nobody", None, None, None, date(2026, 9, 8)),
    ]
    schema = ("listened_at timestamp, user_id long, recording_msid string, recording_mbid string, "
              "recording_name string, artist_name string, artist_credit_id long, "
              "artist_credit_mbids array<string>, release_name string, listen_date date")
    out = {r.user_id: r for r in to_silver(spark.createDataFrame(rows, schema)).collect()}
    assert len(out) == 2  # duplicate and empty-title rows removed
    assert out[1].track_key == "rec-1" and out[1].artist_key == "art-1"
    assert out[2].track_key.startswith("t:") and out[2].artist_key == "a:indie"


def test_weekly_agg_and_history_features(spark):
    weekly = spark.createDataFrame(
        [("x", W[0], 4, 2, 1), ("x", W[1], 10, 5, 3), ("x", W[2], 30, 20, 5), ("y", W[2], 8, 6, 2)],
        "track_key string, week date, listens long, listeners long, days_active long",
    )
    artist_weekly = spark.createDataFrame([("A", W[1], 50, 3)],
                                          "artist_key string, week date, artist_listeners long, artist_tracks long")
    tracks = spark.createDataFrame([("x", "A"), ("y", "B")], "track_key string, artist_key string")
    current = weekly.where(weekly.week == W[2])
    f = {r.track_key: r for r in add_history_features(current, weekly, artist_weekly, tracks).collect()}
    x = f["x"]
    assert (x.listeners_lag1, x.listeners_lag2, x.listeners_lag3) == (5, 2, 0)
    assert x.growth_1w == pytest.approx((20 - 5) / 6)
    assert x.growth_2w == pytest.approx((20 - 2) / 3)
    assert x.accel == pytest.approx((20 - 5) / 6 - (5 - 2) / 3)
    assert x.track_age_weeks == 2
    assert x.artist_listeners_lag1 == 50 and x.artist_tracks_lag1 == 3
    assert x.listens_per_listener == pytest.approx(1.5)
    y = f["y"]
    assert y.track_age_weeks == 0 and y.listeners_lag1 == 0 and y.artist_listeners_lag1 == 0


def test_weekly_track_agg_counts_unique_listeners(spark):
    silver = spark.createDataFrame(
        [("x", 1, date(2026, 9, 8)), ("x", 1, date(2026, 9, 9)), ("x", 2, date(2026, 9, 13))],
        "track_key string, user_id long, listen_date date",
    )
    r = weekly_track_agg(silver).collect()[0]
    assert (r.week, r.listens, r.listeners, r.days_active) == (date(2026, 9, 7), 3, 2, 3)


def test_complete_weeks_trims_partial_edges(spark):
    silver = spark.createDataFrame([(date(2026, 9, 9),), (date(2026, 10, 1),)], "listen_date date")
    first, last = complete_weeks(silver)
    assert first == date(2026, 9, 14)  # data starts on a Wednesday -> next Monday
    assert last == date(2026, 9, 21)  # data ends on a Thursday -> previous full week


def test_history_features_ignore_future_weeks(spark):
    """Leakage guard: adding later weeks to the history must not change this week's features."""
    rows = [("x", W[0], 4, 2, 1), ("x", W[1], 10, 5, 3), ("x", W[2], 30, 20, 5)]
    schema = "track_key string, week date, listens long, listeners long, days_active long"
    artist_weekly = spark.createDataFrame([], "artist_key string, week date, artist_listeners long, artist_tracks long")
    tracks = spark.createDataFrame([("x", "A")], "track_key string, artist_key string")
    past = spark.createDataFrame(rows, schema)
    with_future = spark.createDataFrame(rows + [("x", W[3], 900, 400, 7)], schema)
    current = past.where(past.week == W[2])
    a = add_history_features(current, past, artist_weekly, tracks).first().asDict()
    b = add_history_features(current, with_future, artist_weekly, tracks).first().asDict()
    assert a == b


def test_build_gold_labels_and_unlabeled_tail(spark):
    """Labels look 2 weeks ahead; the last 2 complete weeks have no full future and are unlabeled."""
    from lbviral.config import LABEL_COL, LABELS
    from lbviral.etl.features import build_gold

    weeks = [date(2026, 9, 7), date(2026, 9, 14), date(2026, 9, 21), date(2026, 9, 28), date(2026, 10, 5)]
    users = {weeks[0]: 5, weeks[1]: 5, weeks[2]: 5, weeks[3]: 30, weeks[4]: 30}
    rows = [("x", "A", "Song", "Band", u, wk) for wk, n in users.items() for u in range(n)]
    rows.append(("x", "A", "Song", "Band", 0, date(2026, 10, 11)))  # data ends on a Sunday
    silver = spark.createDataFrame(
        rows, "track_key string, artist_key string, recording_name string, artist_name string, "
              "user_id long, listen_date date")
    gold, *_ = build_gold(silver)
    g = {r.week: r for r in gold.collect()}
    assert LABELS.horizon_weeks == 2 and LABELS.growth_ratio == 3.0 and LABELS.min_future_listeners == 30
    assert [g[w].labeled for w in weeks] == [1, 1, 1, 0, 0]
    assert g[weeks[0]][LABEL_COL] == 0  # future peak 5: no growth
    assert g[weeks[1]][LABEL_COL] == 1  # 5 -> 30 within two weeks
    assert g[weeks[2]][LABEL_COL] == 1  # 5 -> 30 next week
