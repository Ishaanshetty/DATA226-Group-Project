from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class TrackFeatures(BaseModel):
    """Features for one track-week (see docs/architecture.md for definitions)."""

    listeners: float = Field(..., ge=0, description="unique listeners this week")
    listens: float = Field(..., ge=0)
    listens_per_listener: float | None = None
    days_active: float = Field(1, ge=0, le=7)
    listeners_lag1: float = Field(0, ge=0)
    listeners_lag2: float = Field(0, ge=0)
    listeners_lag3: float = Field(0, ge=0)
    growth_1w: float | None = None
    growth_2w: float | None = None
    accel: float | None = None
    track_age_weeks: float = Field(0, ge=0)
    artist_listeners_lag1: float = Field(0, ge=0)
    artist_tracks_lag1: float = Field(0, ge=0)

    def completed(self) -> dict:
        """Derive the ratio features from the raw counts when not supplied."""
        d = self.model_dump()
        l0, l1, l2 = d["listeners"], d["listeners_lag1"], d["listeners_lag2"]
        if d["listens_per_listener"] is None:
            d["listens_per_listener"] = d["listens"] / max(l0, 1)
        if d["growth_1w"] is None:
            d["growth_1w"] = (l0 - l1) / (l1 + 1)
        if d["growth_2w"] is None:
            d["growth_2w"] = (l0 - l2) / (l2 + 1)
        if d["accel"] is None:
            d["accel"] = d["growth_1w"] - (l1 - l2) / (l2 + 1)
        return d


class PredictRequest(BaseModel):
    tracks: list[TrackFeatures] = Field(..., min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version: str | None
    probabilities: list[float] = Field(
        ..., description="positive-class model scores in [0, 1], one per input row. For ranking only: they are "
                         "not calibrated probabilities (class weights and negative downsampling in training).")


class TrackSummary(BaseModel):
    track_key: str
    score: float = Field(..., description="uncalibrated model score; compare tracks by rank, not as a probability")
    recording_name: str | None = None
    artist_name: str | None = None
    listeners: float | None = None
    growth_1w: float | None = None
    week: str | None = None
    week_progress: float | None = Field(None, description="live only: share of the week observed so far")
    source: str | None = None
