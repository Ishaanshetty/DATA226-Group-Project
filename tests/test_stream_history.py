from datetime import date, timedelta

from lbviral.etl.features import add_history_features
from lbviral.streaming.stream_features import load_history

GOLD_WEEK = date(2026, 10, 26)
W1, W2 = date(2026, 11, 2), date(2026, 11, 9)


def _write(spark, tmp_path):
    spark.createDataFrame([("x", GOLD_WEEK, 6, 4, 2)],
                          "track_key string, week date, listens long, listeners long, days_active long",
                          ).write.parquet(str(tmp_path / "weekly"))
    spark.createDataFrame([("A", GOLD_WEEK, 40, 2)],
                          "artist_key string, week date, artist_listeners long, artist_tracks long",
                          ).write.parquet(str(tmp_path / "artist"))
    spark.createDataFrame([("x", "A")], "track_key string, artist_key string").write.parquet(
        str(tmp_path / "tracks"))
    # Replay: week 1 complete (Mon 11-02 .. Sun 11-08), week 2 partial (Mon 11-09 .. Wed 11-11).
    rows = [(d, u, "x", "A") for u in range(12) for d in (W1, W1 + timedelta(days=6))]
    rows += [(W1 + timedelta(days=1), 100, "y", "B"), (W2 + timedelta(days=2), 1, "x", "A")]
    spark.createDataFrame(rows, "listen_date date, user_id long, track_key string, artist_key string").write.parquet(
        str(tmp_path / "replay"))


def _features(spark, tmp_path, replay):
    weekly, artist_weekly, tracks, first_seen = load_history(
        spark, tmp_path / "weekly", tmp_path / "artist", tmp_path / "tracks",
        tmp_path / "replay" if replay else None)
    current = spark.createDataFrame([("x", W2, 50, 30, 3), ("y", W2, 9, 9, 2)],
                                    "track_key string, week date, listens long, listeners long, days_active long")
    rows = add_history_features(current, weekly, artist_weekly, tracks, first_seen).collect()
    return {r.track_key: r for r in rows}, weekly


def test_second_replay_week_gets_real_lags(spark, tmp_path):
    _write(spark, tmp_path)
    f, weekly = _features(spark, tmp_path, replay=True)
    x = f["x"]
    assert (x.listeners_lag1, x.listeners_lag2) == (12, 4)  # week-1 replay listeners, then gold
    assert x.artist_listeners_lag1 == 12 and x.track_age_weeks == 2
    assert f["y"].track_age_weeks == 1 and f["y"].listeners_lag1 == 1  # new in replay week 1
    # the partial second replay week never enters the history
    assert weekly.where(weekly.week == W2).count() == 0

    old, _ = _features(spark, tmp_path, replay=False)
    assert old["x"].listeners_lag1 == 0 and old["x"].artist_listeners_lag1 == 0  # the bug this fixes


def test_load_history_without_replay_dir(spark, tmp_path):
    _write(spark, tmp_path)
    weekly, *_ = load_history(spark, tmp_path / "weekly", tmp_path / "artist", tmp_path / "tracks",
                              tmp_path / "missing")
    assert weekly.count() == 1
