# Architecture

## Question

Given a track's listening activity on ListenBrainz up to week *t*, will its weekly unique
listeners at least **triple** (and reach ≥ 30) in weeks *t+1..t+2*? This is an early-warning
"viral" signal computed from open listening data, not from streaming-platform charts.

## Data flow

```
ListenBrainz spark dump (~245 GB .tar of time-ordered parquet files)
   │  HTTP Range requests: index tar headers, read parquet footers,
   │  download only files covering the last 183 days            [ingest]
   ▼
data/raw/parquet/*.parquet  +  manifest.json
   ▼  Spark
bronze/listens      typed listens, partitioned by listen_date    [etl.bronze]
   ▼
silver/listens      dedupe, drop bad rows, track_key/artist_key  [etl.silver]
silver/replay       last 14 days (Monday-aligned), held out for streaming
   ▼
gold/track_week_agg       track × ISO week: listens, listeners, days_active
gold/artist_week_agg      artist × week: listeners, distinct tracks
gold/tracks               display names
gold/track_week_features  features + viral label                 [etl.features]
   ▼  Spark ML + MLflow
model-selection run: logreg / random forest / GBT, time-split
registered model viral_track, alias @champion (only if test AUC-PR improves under the same label definition; otherwise @challenger)
   ▼
batch_score → Redis (leaderboard:batch, track:{key}, hist:{key})

silver/replay → Kafka topic "listens" (event-time replay, default 2000× speed)
   ▼  Spark Structured Streaming
weekly event-time windows (Monday aligned) + 1-day watermark
foreachBatch: same feature function as training → champion model → Redis leaderboard:live
   ▼
FastAPI  (/leaderboard, /track/{key}, /search, /predict, /model, /health)
   ▼
Streamlit dashboard
```

Orchestration: Airflow DAGs `lbviral_ingest → lbviral_etl → lbviral_train → lbviral_score`,
chained with Airflow Datasets (data-aware scheduling).

## Why the spark dump + range requests

The listens dump is one archive sorted by user, so taking "the last six months" would mean
downloading the whole archive. The spark dump (~245 GB) is different: its parquet members are ordered by `listened_at`
(0.parquet is 2005, the last file is the dump date). `ingest/remote_tar.py` walks the tar
headers with Range requests, binary-searches the members by their `listened_at` range (parquet footer statistics, or the first and last
row groups when a file has no statistics),
and downloads only the members inside the window.

## Keys

- `track_key`: MusicBrainz `recording_mbid` when the listen is mapped. Otherwise `t:` + a hash of
  the normalized "artist :: title". New releases are often unmapped at first, which is exactly
  when they can go viral, so we keep them.
- `artist_key`: first artist MBID, else `a:` + normalized artist name.

## Features (one row per track-week with ≥ 5 listeners)

| feature | meaning |
|---|---|
| listeners, listens, days_active | this week's unique users, plays, active days |
| listens_per_listener | replay intensity |
| listeners_lag1..3 | unique listeners 1–3 weeks earlier (0 if absent) |
| growth_1w, growth_2w | (l0 − lag) / (lag + 1) |
| accel | growth_1w minus the previous week's growth |
| track_age_weeks | weeks since first seen in the window |
| artist_listeners_lag1, artist_tracks_lag1 | artist's reach last week |

All features are computable from "this week's counts + history", so the streaming job reuses
`add_history_features` unchanged, so batch and live features share one implementation. The live counts
still differ from batch: listeners are approximate distinct counts, and a partial week is scaled up to a
full week (see Known limitations).

## Label

`viral = 1` if `max(listeners[t+1], listeners[t+2]) ≥ 3 × listeners[t]` **and** `≥ 30`.
Thresholds are set in `config.LabelConfig` (and via environment variables) and are logged with
every MLflow run. Weeks without two full future weeks are marked `labeled = 0` and are only scored.

## Evaluation

- Strictly time-ordered split: train → validation (model selection within a run) → test. Promotion to
  `@champion` compares test AUC-PR across runs, so the test weeks are not fully untouched.
- Primary metric: AUC-PR, because positives are rare. Also ROC-AUC, and precision and recall at K = 20, 100 and 1000 per week.
- Baseline: rank by `growth_1w`. The model's lift over it is logged as `test_lift_over_baseline_auc_pr`.

## Known limitations

- `track_age_weeks` is truncated at the start of the window.
- Streaming uses `approx_count_distinct` for listeners (HyperLogLog, Spark's default relative error of up to 5%);
  batch uses exact counts.
- Early in a week, live counts are scaled up from a partial week, which is noisy for small tracks: one real
  listener on day 1 counts as 7.
- ListenBrainz users skew towards enthusiasts, so "viral on ListenBrainz" ≠ viral on mainstream platforms.
