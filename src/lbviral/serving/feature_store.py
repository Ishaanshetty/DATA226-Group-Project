"""Redis layout shared by the batch scorer, the streaming job and the API.

Key-value NoSQL design (Week 13): one denormalised record per track per source,
read by key with no joins, so the API answers in a single round trip.

    track:{key}        HASH  batch: names, latest features, score, week, updated_at
    live:{key}         HASH  streaming: same fields + week_progress, batch_id; TTL LIVE_TTL_S
    hist:{key}         STR   JSON list [{"week": "2026-10-05", "listeners": 12}, ...] (batch)
    leaderboard:batch  ZSET  track_key -> score from the last batch scoring run
    leaderboard:live   ZSET  track_key -> score for the current live week; TTL LIVE_TTL_S
    name_index         HASH  "<lowercase artist - title>\t<key>" -> key  (HSCAN MATCH search)
    meta:model         HASH  model version, metrics, scored week
    meta:stream        HASH  last micro-batch id, live week, week progress

Batch and live rows live under different prefixes so a streaming update never
overwrites the features shown on the weekly batch leaderboard. Live keys expire
(default 48 h, ``LB_LIVE_TTL_SECONDS``), so a stopped stream does not leave stale
"live" scores behind; every micro-batch refreshes the TTL. Batch keys have no
TTL: batch scoring rebuilds ``leaderboard:batch`` each run.

Scores are model outputs for ranking. They are not calibrated probabilities
(training uses class weights and negative downsampling).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable

import redis

from lbviral.config import SERVICES

LEADERBOARDS = {"batch": "leaderboard:batch", "live": "leaderboard:live"}
PREFIX = {"batch": "track", "live": "live"}
LIVE_TTL_S = int(os.environ.get("LB_LIVE_TTL_SECONDS", str(48 * 3600)))
LIVE_FIELDS = ("score", "week", "week_progress", "listeners", "growth_1w", "batch_id", "updated_at")


def client() -> redis.Redis:
    return redis.Redis(host=SERVICES.redis_host, port=SERVICES.redis_port, db=SERVICES.redis_db,
                       decode_responses=True)


def _clean(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return round(v, 6)
    return str(v) if not isinstance(v, int) else v


def write_tracks(r: redis.Redis, rows: Iterable[dict], source: str, batch_size: int = 1000) -> int:
    """rows need track_key, score and any features / names to store."""
    board = LEADERBOARDS[source]
    ttl = LIVE_TTL_S if source == "live" else None
    n = 0
    pipe = r.pipeline(transaction=False)
    now = int(time.time())
    for row in rows:
        key = row["track_key"]
        hkey = f"{PREFIX[source]}:{key}"
        fields = {k: _clean(v) for k, v in row.items() if k != "history"}
        fields.update(source=source, updated_at=now)
        pipe.delete(hkey)  # replace the record, do not merge with stale fields
        pipe.hset(hkey, mapping=fields)
        if ttl:
            pipe.expire(hkey, ttl)
        pipe.zadd(board, {key: float(row["score"])})
        if row.get("recording_name"):
            label = f"{row.get('artist_name', '')} - {row['recording_name']}".lower()
            pipe.hset("name_index", f"{label}\t{key}", key)
        if row.get("history") is not None:
            pipe.set(f"hist:{key}", json.dumps(row["history"]))
        n += 1
        if n % batch_size == 0:
            pipe.execute()
    if ttl and n:
        pipe.expire(board, ttl)
    pipe.execute()
    return n


def publish_live(r: redis.Redis, top_rows: list[dict], evict_keys: Iterable[str], top: int,
                 chunk: int = 5000) -> int:
    """Publish one micro-batch to the live leaderboard without leaving stale scores behind.

    ``top_rows`` are the best ``top`` re-scored tracks of the newest week; they are written
    as usual. ``evict_keys`` are the other tracks this micro-batch re-scored (they fell below
    the cut, or below the candidate threshold): a sorted set only changes when written to,
    so without removing them their old, higher score would stay on the board. Their
    ``live:{key}`` records are kept (the name index still points at them, and /track must
    not 404 during a drill-down); they expire with the live TTL. Finally the board is capped
    at ``top`` members. Every command sets a final value (ZADD, ZREM, ZREMRANGEBYRANK), so
    replaying the same micro-batch after a crash gives the same board.
    """
    n = write_tracks(r, top_rows, source="live")
    keep = {row["track_key"] for row in top_rows}
    evict = [k for k in evict_keys if k not in keep]
    board = LEADERBOARDS["live"]
    pipe = r.pipeline(transaction=False)
    for i in range(0, len(evict), chunk):
        pipe.zrem(board, *evict[i:i + chunk])
    pipe.zremrangebyrank(board, 0, -(top + 1))  # keep only the `top` highest scores
    pipe.execute()
    return n


def evict_stale_live(r: redis.Redis, progress: float, max_lag: float) -> int:
    """Drop live-board tracks whose score was last refreshed more than ``max_lag`` of a week ago.

    A live score is a partial week scaled up to a full week (up to 7x on the first day). A track
    that gets no new listens is never re-scored, so its early, inflated projection would stay on
    the board all week. ``progress`` is the current week progress (0..1); each record stores the
    progress at which it was scored. Records that already expired are dropped as well. The
    board holds at most ``--top`` members, so this is a few hundred pipelined HGETs.
    """
    board = LEADERBOARDS["live"]
    keys = r.zrange(board, 0, -1)
    if not keys:
        return 0
    pipe = r.pipeline(transaction=False)
    for k in keys:
        pipe.hget(f"{PREFIX['live']}:{k}", "week_progress")
    stale = [k for k, wp in zip(keys, pipe.execute(), strict=True)
             if wp in (None, "") or progress - float(wp) > max_lag + 1e-9]
    if stale:
        r.zrem(board, *stale)
    return len(stale)


def leaderboard(r: redis.Redis, source: str = "batch", k: int = 20) -> list[dict]:
    keys = r.zrevrange(LEADERBOARDS[source], 0, k - 1, withscores=True)
    pipe = r.pipeline(transaction=False)
    for key, _ in keys:
        pipe.hgetall(f"{PREFIX[source]}:{key}")
    # Skip members whose record has expired (live) so the board never shows blank rows.
    return [{**h, "track_key": key, "score": s}
            for (key, s), h in zip(keys, pipe.execute(), strict=False) if h]


def get_track(r: redis.Redis, key: str) -> dict | None:
    """Batch record (with history) if the track was batch-scored, else the live record.

    When both exist, the live score and progress are attached under ``live``.
    """
    batch, live = r.hgetall(f"track:{key}"), r.hgetall(f"live:{key}")
    h = batch or live
    if not h:
        return None
    if batch and live:
        h["live"] = {k: live[k] for k in LIVE_FIELDS if k in live}
    hist = r.get(f"hist:{key}")
    h["history"] = json.loads(hist) if hist else []
    h["track_key"] = key
    return h


def search(r: redis.Redis, query: str, limit: int = 20) -> list[dict]:
    pattern = "*" + "".join(f"[{c}]" if c in "*?[]\\" else c for c in query.lower()) + "*"
    out: list[dict] = []
    for field, key in r.hscan_iter("name_index", match=pattern, count=5000):
        artist_title = field.split("\t")[0]
        out.append({"track_key": key, "label": artist_title})
        if len(out) >= limit:
            break
    return out
