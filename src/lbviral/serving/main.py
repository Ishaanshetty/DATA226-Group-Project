"""FastAPI service for viral-track predictions.

    uvicorn lbviral.serving.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query

from lbviral.serving import feature_store
from lbviral.serving.model_loader import ModelService
from lbviral.serving.schemas import PredictRequest, PredictResponse, TrackSummary

logging.basicConfig(level=logging.INFO)
models = ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.environ.get("LB_SKIP_MODEL_LOAD") != "1":
        # Load in the background so /health answers while Spark + MLflow warm up.
        threading.Thread(target=models.load, daemon=True).start()
    app.state.redis = feature_store.client()
    yield


app = FastAPI(title="ListenBrainz Viral Track Forecast", version="1.0", lifespan=lifespan)


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _summary(h: dict) -> TrackSummary:
    return TrackSummary(
        track_key=h["track_key"],
        score=float(h.get("score") or 0.0),
        recording_name=h.get("recording_name") or None,
        artist_name=h.get("artist_name") or None,
        listeners=_num(h.get("listeners")),
        growth_1w=_num(h.get("growth_1w")),
        week=h.get("week") or None,
        week_progress=_num(h.get("week_progress")),
        source=h.get("source") or None,
    )


@app.get("/health")
def health() -> dict:
    try:
        redis_ok = bool(app.state.redis.ping())
    except Exception:
        redis_ok = False
    return {"status": "ok", "model_loaded": models.ready, "model_version": models.version,
            "model_error": None if models.ready else models.error, "redis": redis_ok}


@app.get("/model")
def model_info() -> dict:
    meta = app.state.redis.hgetall("meta:model")
    return {"loaded_version": models.version, **meta, "stream": app.state.redis.hgetall("meta:stream")}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """Score feature rows with the champion. Scores rank tracks; they are not calibrated probabilities."""
    if not models.ready:
        raise HTTPException(503, detail=f"model not loaded: {models.error}")
    probs = models.predict([t.completed() for t in req.tracks])
    return PredictResponse(model_version=models.version, probabilities=probs)


@app.get("/leaderboard", response_model=list[TrackSummary])
def leaderboard(source: Literal["batch", "live"] = "batch", k: int = Query(20, ge=1, le=500)):
    """Top-k tracks by score: ``batch`` = last weekly scoring run, ``live`` = current streaming week."""
    return [_summary(h) for h in feature_store.leaderboard(app.state.redis, source, k)]


@app.get("/search")
def search(q: str = Query(..., min_length=2, max_length=100), limit: int = Query(20, ge=1, le=100)):
    return feature_store.search(app.state.redis, q, limit)


@app.get("/track/{track_key}")
def track(track_key: str) -> dict:
    h = feature_store.get_track(app.state.redis, track_key)
    if h is None:
        raise HTTPException(404, detail="unknown track")
    return h
