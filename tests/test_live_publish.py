"""The live leaderboard must not keep a score that a later micro-batch lowered."""

import fakeredis

from lbviral.serving import feature_store

W = "2026-10-19"


def row(key, score):
    return {"track_key": key, "score": score, "week": W, "listeners": 10, "batch_id": 0}


def board(r):
    return [(m["track_key"], m["score"]) for m in feature_store.leaderboard(r, "live", k=10)]


def test_falling_score_leaves_the_board():
    r = fakeredis.FakeRedis(decode_responses=True)
    # batch 1: A leads
    feature_store.publish_live(r, [row("A", 0.9), row("B", 0.6)], ["A", "B"], top=2)
    # batch 2: A drops to 0.1 and falls below the cut of 2; B and C are the new top 2
    feature_store.publish_live(r, [row("B", 0.6), row("C", 0.55)], ["A", "B", "C"], top=2)
    assert board(r) == [("B", 0.6), ("C", 0.55)]


def test_evicted_track_can_still_be_looked_up():
    # The UI drill-down searches name_index, then calls /track: an evicted live-only track must not 404.
    r = fakeredis.FakeRedis(decode_responses=True)
    a = {**row("A", 0.9), "recording_name": "Song", "artist_name": "Band"}
    feature_store.publish_live(r, [a], ["A"], top=1)
    feature_store.publish_live(r, [row("B", 0.6)], ["A", "B"], top=1)
    assert board(r) == [("B", 0.6)]
    assert feature_store.get_track(r, "A") is not None


def test_untouched_tracks_stay_and_board_is_capped():
    r = fakeredis.FakeRedis(decode_responses=True)
    feature_store.publish_live(r, [row("A", 0.9), row("B", 0.6)], ["A", "B"], top=2)
    # batch 2 only touched C, which beats B: A stays (not re-scored), B is pushed past the cap
    feature_store.publish_live(r, [row("C", 0.7)], ["C"], top=2)
    assert board(r) == [("A", 0.9), ("C", 0.7)]


def test_replaying_a_batch_is_idempotent():
    r = fakeredis.FakeRedis(decode_responses=True)
    batch = ([row("A", 0.9), row("B", 0.6)], ["A", "B", "X"])
    feature_store.publish_live(r, *batch, top=2)
    first = board(r)
    feature_store.publish_live(r, *batch, top=2)
    assert board(r) == first == [("A", 0.9), ("B", 0.6)]


def test_many_evictions_are_chunked():
    r = fakeredis.FakeRedis(decode_responses=True)
    feature_store.publish_live(r, [row(f"t{i}", i / 20000) for i in range(12000)], [], top=20000)
    feature_store.publish_live(r, [row("top", 1.0)], [f"t{i}" for i in range(12000)], top=500, chunk=5000)
    assert r.zcard(feature_store.LEADERBOARDS["live"]) == 1


def stored(r, key, score, progress):
    feature_store.write_tracks(r, [{**row(key, score), "week_progress": progress}], source="live")


def test_stale_projection_leaves_the_board():
    r = fakeredis.FakeRedis(decode_responses=True)
    stored(r, "early", 0.95, 1 / 7)   # scored on day 1 (x7 projection), never seen again
    stored(r, "fresh", 0.50, 4 / 7)   # re-scored this batch, day 4
    stored(r, "recent", 0.40, 3.5 / 7)  # half a day behind: kept
    dropped = feature_store.evict_stale_live(r, progress=4 / 7, max_lag=1 / 7)
    assert dropped == 1
    assert board(r) == [("fresh", 0.5), ("recent", 0.4)]


def test_expired_record_is_dropped_from_the_board():
    r = fakeredis.FakeRedis(decode_responses=True)
    stored(r, "gone", 0.9, 4 / 7)
    r.delete("live:gone")  # TTL expired
    assert feature_store.evict_stale_live(r, progress=4 / 7, max_lag=1 / 7) == 1
    assert r.zcard(feature_store.LEADERBOARDS["live"]) == 0
