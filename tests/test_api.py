import os

import fakeredis
import pytest
from fastapi.testclient import TestClient

os.environ["LB_SKIP_MODEL_LOAD"] = "1"

from lbviral.serving import feature_store, main  # noqa: E402
from lbviral.serving.schemas import TrackFeatures  # noqa: E402


@pytest.fixture()
def client(monkeypatch):
    r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(feature_store, "client", lambda: r)
    feature_store.write_tracks(r, [
        {"track_key": "k1", "score": 0.9, "recording_name": "Hit", "artist_name": "Star", "listeners": 40,
         "growth_1w": 2.5, "week": "2026-11-02", "history": [{"week": "2026-10-26", "listeners": 12}]},
        {"track_key": "k2", "score": 0.1, "recording_name": "Quiet", "artist_name": "Nobody", "listeners": 6},
    ], source="batch")
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["redis"] is True and body["model_loaded"] is False


def test_leaderboard_sorted(client):
    rows = client.get("/leaderboard", params={"k": 5}).json()
    assert [r["track_key"] for r in rows] == ["k1", "k2"]
    assert rows[0]["recording_name"] == "Hit" and rows[0]["listeners"] == 40


def test_track_and_search(client):
    t = client.get("/track/k1").json()
    assert t["history"][0]["listeners"] == 12
    assert client.get("/track/nope").status_code == 404
    hits = client.get("/search", params={"q": "star"}).json()
    assert hits[0]["track_key"] == "k1"


def test_predict_unavailable_without_model(client):
    r = client.post("/predict", json={"tracks": [{"listeners": 10, "listens": 12}]})
    assert r.status_code == 503


def test_feature_completion():
    d = TrackFeatures(listeners=20, listens=30, listeners_lag1=5, listeners_lag2=2).completed()
    assert d["listens_per_listener"] == 1.5
    assert d["growth_1w"] == pytest.approx(15 / 6)
    assert d["accel"] == pytest.approx(15 / 6 - 3 / 3)


def test_live_scores_do_not_clobber_batch(client):
    r = feature_store.client()
    feature_store.write_tracks(r, [
        {"track_key": "k1", "score": 0.5, "recording_name": "Hit", "artist_name": "Star", "listeners": 99,
         "week": "2026-11-09", "week_progress": 0.4},
        {"track_key": "k3", "score": 0.7, "recording_name": "New", "artist_name": "Fresh", "listeners": 8,
         "week": "2026-11-09", "week_progress": 0.4},
    ], source="live")
    batch = client.get("/leaderboard", params={"source": "batch"}).json()
    assert batch[0]["track_key"] == "k1" and batch[0]["listeners"] == 40 and batch[0]["source"] == "batch"
    live = client.get("/leaderboard", params={"source": "live"}).json()
    assert [x["track_key"] for x in live] == ["k3", "k1"] and live[0]["week_progress"] == 0.4
    assert 0 < r.ttl("live:k3") <= feature_store.LIVE_TTL_S and r.ttl("leaderboard:live") > 0
    assert r.ttl("track:k1") == -1  # batch records do not expire
    t = client.get("/track/k1").json()
    assert t["listeners"] == "40" and t["live"]["score"] == "0.5" and t["history"]
    assert client.get("/track/k3").json()["source"] == "live"  # live-only track is still found


def test_expired_live_record_is_skipped(client):
    r = feature_store.client()
    feature_store.write_tracks(r, [{"track_key": "k9", "score": 0.3}], source="live")
    r.delete("live:k9")  # as if its TTL ran out while the board survived
    assert client.get("/leaderboard", params={"source": "live"}).json() == []
