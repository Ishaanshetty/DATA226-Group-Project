# ListenBrainz Viral Track Forecast

DATA 226 group project. We predict which tracks are about to **go viral**, meaning their weekly unique
listeners at least triple within two weeks. The predictions come from six months of open
[ListenBrainz](https://listenbrainz.org) listening history. The project covers batch and streaming
big-data processing, model training, deployment, a UI, and reproducible pipelines.

| Requirement | How it is met |
|---|---|
| 1. Data collection & processing | Range-request ingestion of the ListenBrainz spark dump (≈6 months, ≈19 GB of parquet), PySpark bronze/silver/gold ETL with AQE, Kafka + Spark Structured Streaming replay |
| 2. ML model building | Spark ML pipelines (logistic regression, random forest, GBT), time-ordered split, AUC-PR / precision@K, naive growth baseline |
| 3. Model deployment | FastAPI serving the MLflow `@champion` model plus a Redis feature/prediction store |
| 4. Frontend | Streamlit dashboard: live and weekly leaderboards, track drill-down |
| 5. Reproducibility | MLflow tracking + Model Registry + `MLproject`, Airflow DAGs chained by Datasets, pinned Docker images, CI |

Architecture and design decisions: [docs/architecture.md](docs/architecture.md).
Git workflow: [docs/team_and_workflow.md](docs/team_and_workflow.md).

The repository was created on 2026-11-29, and the code developed so far was imported on 2026-12-02. From then on,
every change goes through an issue, a pull request with a teammate's review, and CI. The report and slide
deck are kept separately.

## Quick start (synthetic data, about 5 minutes)

Requires Docker Desktop with **≥ 8 GB memory**.

```bash
cp .env.example .env          # lower SPARK_DRIVER_MEMORY to 4g if Docker has 8 GB
make build
make up                       # redis, kafka, mlflow, airflow, api, ui
make sample                   # synthetic listens -> features -> train -> score (isolated: data/_sample, Redis db 1, so the UI does not show it)
make test                     # unit tests (needs the dev venv below)
```

The sample run checks the pipeline end to end without the 20 GB download. Its model is logged to the
`viral-track-sample` experiment in MLflow. It does not create the `viral_track@champion` model or the real replay data,
so the dashboard stays empty until the full run below.

Then open:

- Streamlit: http://localhost:8501
- API docs: http://localhost:8000/docs
- MLflow: http://localhost:5001
- Airflow: http://localhost:8080 (user `admin`, password in `airflow/standalone_admin_password.txt`, created on first `make up`)
- Spark UI during a job: http://localhost:4040

## Full run on real ListenBrainz data

```bash
make plan        # which dump files cover the last LB_WINDOW_DAYS (no download)
make ingest      # download them (≈19 GB for six months; resumable)
make etl         # bronze -> silver -> gold
make train       # model selection, MLflow logging, champion promotion
make score       # publish latest-week predictions to Redis
make stream      # live replay of the held-out final 14 days
```

On real data the streaming job needs more memory than a default Docker VM gives it. Run it on the host
instead: `make streamer-host` in one terminal and `PRODUCER_ARGS="--speedup 3000" make producer` in another.

If Docker's memory is too small for six months of data, run the Spark steps on the host instead:
`make etl LOCAL=1` (and likewise `train`, `score`). This needs the dev venv below and Java 17. The
services keep running in Docker.

Or trigger `lbviral_ingest` in Airflow. The ETL, train and score DAGs then run one after another
through Airflow Datasets.

Reproduce training from a clean checkout with MLflow Projects (needs Java 17 and
`MLFLOW_TRACKING_URI`; it logs a run but never moves `@champion`):

```bash
mlflow run . -e train --experiment-name viral-track-forecast                       # embargoed split (default)
mlflow run . -e train --experiment-name viral-track-forecast -P embargo_weeks=0    # original split without the gap
```

Training leaves a 2-week embargo (the label horizon) between train, validation and test, so no
label used for training or model selection is computed from listener counts in a later part.

For a fresh streaming demo, run `make stream-stop clean-stream` first. To show recovery, stop the
`streamer` container mid-replay and start it again: the checkpoint resumes without double counting.

## Development

```bash
python3.11 -m venv .venv && . .venv/bin/activate   # Java 17 required for PySpark
pip install -r requirements-dev.txt
make test lint
```

## Layout

```
src/lbviral/ingest     tar index + footer-based window selection + download
src/lbviral/etl        bronze, silver, gold features, labels
src/lbviral/ml         training, evaluation, registry, batch scoring
src/lbviral/streaming  Kafka producer, Structured Streaming scorer
src/lbviral/serving    FastAPI app, model loader, Redis feature store
ui/                    Streamlit dashboard
dags/                  Airflow DAGs
tests/                 unit + end-to-end smoke tests
docs/                  architecture and Git workflow
deliverables/results/scripts/   one-off analyses on the real data (see below)
```

## Analysis scripts

`deliverables/results/scripts/` holds the analyses behind the results in our report (kept separately). They
read the real-data gold table and the MLflow runs, so they need a completed full run. Run them from the repo
root with the dev venv; most docstrings give the exact command.

| Script | What it does |
|---|---|
| `eval_models.py` | Post-hoc evaluation of the champion and each model family (precision/recall at K, PR curves) |
| `relabel_gold.py` | Copies gold with the label recomputed for another growth ratio (e.g. 2× and 5×), for threshold sensitivity |
| `spike_investigation.py` | Investigates why the weeks of 2026-07-13 and 07-20 have unusually many positives |
| `spike_mapping_check.py` | Follow-up: checks whether the spike comes from listeners moving between mapped and unmapped track keys (a MusicBrainz-mapping effect) |
| `case_studies.py` | Picks example tracks the model flagged early, and false positives, with their listener trajectories |
| `build_metrics.py` | Combines the evaluation outputs with an MLflow export and a gold summary into one `metrics.json`. The last two inputs were exported by hand and are not produced by any script yet |
| `make_figures.py` | Draws the result figures from `metrics.json` and the evaluation outputs (needs `matplotlib`) |

Data: ListenBrainz dumps are released under CC0 by the MetaBrainz Foundation.
