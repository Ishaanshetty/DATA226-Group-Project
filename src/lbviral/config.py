"""Central configuration. Every path, threshold and service URL lives here.

Values can be overridden with environment variables so the same code runs
on a laptop, inside Docker Compose, in Airflow and in CI.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


DATA_DIR = Path(_env("LB_DATA_DIR", str(Path(__file__).resolve().parents[2] / "data")))

# ---------------------------------------------------------------- source dump
MIRROR_HOST = _env("LB_MIRROR_HOST", "data.metabrainz.org")
DUMP_NAME = _env("LB_DUMP_NAME", "listenbrainz-dump-2789-20261115-000003-full")
SPARK_DUMP_PATH = _env(
    "LB_SPARK_DUMP_PATH",
    f"/pub/musicbrainz/listenbrainz/fullexport/{DUMP_NAME}/"
    f"{DUMP_NAME.replace('listenbrainz-dump', 'listenbrainz-spark-dump')}.tar",
)
# How many days of the most recent listens to pull (~6 months).
WINDOW_DAYS = int(_env("LB_WINDOW_DAYS", "183"))
# The final N days of the window are held out and replayed through Kafka.
REPLAY_DAYS = int(_env("LB_REPLAY_DAYS", "14"))

# ---------------------------------------------------------------- lake layout
RAW_DIR = DATA_DIR / "raw"  # parquet files exactly as downloaded
BRONZE_DIR = DATA_DIR / "bronze" / "listens"  # typed, partitioned by listen_date
SILVER_DIR = DATA_DIR / "silver" / "listens"  # cleaned, deduped, with track_key
REPLAY_DIR = DATA_DIR / "silver" / "replay"  # held-out tail for streaming
WEEKLY_DIR = DATA_DIR / "gold" / "track_week_agg"  # track x week aggregates
GOLD_DIR = DATA_DIR / "gold" / "track_week_features"  # features + labels
TRACKS_DIR = DATA_DIR / "gold" / "tracks"  # track_key -> display names
PREDICTIONS_DIR = DATA_DIR / "gold" / "predictions"
STREAM_OUT_DIR = DATA_DIR / "stream" / "live_track_windows"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"


# ---------------------------------------------------------------- labelling
@dataclass(frozen=True)
class LabelConfig:
    # A track-week is a candidate if it had at least this many listeners.
    min_listeners: int = int(_env("LB_MIN_LISTENERS", "5"))
    # "Viral" = peak weekly listeners over the next `horizon_weeks` weeks is at
    # least `growth_ratio` x this week's AND at least `min_future_listeners`.
    growth_ratio: float = float(_env("LB_GROWTH_RATIO", "3.0"))
    min_future_listeners: int = int(_env("LB_MIN_FUTURE_LISTENERS", "30"))
    horizon_weeks: int = int(_env("LB_HORIZON_WEEKS", "2"))


LABELS = LabelConfig()

FEATURE_COLS: list[str] = [
    "listeners",
    "listens",
    "listens_per_listener",
    "days_active",
    "listeners_lag1",
    "listeners_lag2",
    "listeners_lag3",
    "growth_1w",
    "growth_2w",
    "accel",
    "track_age_weeks",
    "artist_listeners_lag1",
    "artist_tracks_lag1",
]
LABEL_COL = "viral"


# ---------------------------------------------------------------- services
@dataclass(frozen=True)
class Services:
    mlflow_uri: str = _env("MLFLOW_TRACKING_URI", "http://localhost:5001")
    experiment: str = _env("LB_EXPERIMENT", "viral-track-forecast")
    model_name: str = _env("LB_MODEL_NAME", "viral_track")
    model_alias: str = _env("LB_MODEL_ALIAS", "champion")
    kafka_bootstrap: str = _env("KAFKA_BOOTSTRAP", "localhost:9094")
    kafka_topic: str = _env("LB_KAFKA_TOPIC", "listens")
    redis_host: str = _env("REDIS_HOST", "localhost")
    redis_port: int = int(_env("REDIS_PORT", "6379"))
    # Logical Redis database. `make sample` uses 1 so synthetic runs never touch the demo board in 0.
    redis_db: int = int(_env("REDIS_DB", "0"))
    api_url: str = _env("LB_API_URL", "http://localhost:8000")


SERVICES = Services()

# ---------------------------------------------------------------- sample sandbox
# `make sample` sets LB_SAMPLE=1 together with its own data folder, model name and Redis DB.
REAL_MODEL_NAME = "viral_track"
SAMPLE_RUN = _env("LB_SAMPLE", "0").strip().lower() in ("1", "true", "yes")


def sample_isolation_problem(
    extra_paths: tuple = (),
    *,
    sample_flag: bool | None = None,
    data_dir: Path | None = None,
    model_name: str | None = None,
    redis_db: int | None = None,
) -> str | None:
    """Why a synthetic-data run would touch the real pipeline, or None if it is safe.

    A run counts as synthetic when LB_SAMPLE=1, or when the data folder or any given path
    (e.g. ``--gold``) lies under a folder named exactly ``_sample``. Such a run must not use the real
    registered model name or Redis database 0, which hold the demo's champion and boards.
    Keyword arguments override the module settings (for tests).
    """
    flag = SAMPLE_RUN if sample_flag is None else sample_flag
    paths = (DATA_DIR if data_dir is None else data_dir, *extra_paths)
    # A whole path component named _sample (data/_sample/...), so folders like my_samples do not match.
    if not (flag or any("_sample" in Path(str(p)).parts for p in paths)):
        return None
    if (SERVICES.model_name if model_name is None else model_name) == REAL_MODEL_NAME:
        return f"synthetic data must not use the real model name {REAL_MODEL_NAME!r}"
    if (SERVICES.redis_db if redis_db is None else redis_db) == 0:
        return "synthetic data must not write Redis database 0 (the demo's boards)"
    return None


SPARK_DRIVER_MEMORY = _env("SPARK_DRIVER_MEMORY", "8g")
SPARK_SHUFFLE_PARTITIONS = _env("SPARK_SHUFFLE_PARTITIONS", "64")
KAFKA_SPARK_PACKAGE = "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3"

