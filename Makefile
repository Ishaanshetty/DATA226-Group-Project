COMPOSE = docker compose
# Jobs run in the `runner` container by default. To use the host's RAM instead:
#   make etl LOCAL=1      (needs .venv with requirements-dev.txt and Java 17)
ifdef LOCAL
# LOCAL=1 does not read .env: export SPARK_DRIVER_MEMORY / SPARK_SHUFFLE_PARTITIONS yourself
# (the real-data ETL used 12g / 200). SPARK_EVENT_LOG_DIR=$(PWD)/data/spark-events keeps
# the Spark UI (AQE plans) for the Spark History Server after a job ends.
RUN = PYTHONPATH=src MLFLOW_TRACKING_URI=http://localhost:5001 KAFKA_BOOTSTRAP=localhost:9094
PY = .venv/bin/python
else
RUN = $(COMPOSE) run --rm runner
PY = python
endif

.PHONY: up down build logs ingest plan etl train score pipeline stream stream-stop streamer-host producer test lint dag-check sample clean-stream

build:            ## build all images
	$(COMPOSE) build
up:               ## start redis, kafka, mlflow, airflow, api, ui
	$(COMPOSE) up -d redis kafka mlflow airflow api ui
down:
	$(COMPOSE) --profile jobs --profile stream down
logs:
	$(COMPOSE) logs -f --tail=100

plan:             ## show which dump files cover the window (no download)
	$(RUN) $(PY) -m lbviral.ingest.download --dry-run
ingest:           ## download the last LB_WINDOW_DAYS of listens
	$(RUN) $(PY) -m lbviral.ingest.download --workers 4
etl:              ## bronze -> silver -> gold
	$(RUN) $(PY) -m lbviral.etl.bronze
	$(RUN) $(PY) -m lbviral.etl.silver
	$(RUN) $(PY) -m lbviral.etl.features
train:            ## train, log to MLflow, register champion if better
	$(RUN) $(PY) -m lbviral.ml.train $(TRAIN_ARGS)
score:            ## batch-score latest week -> Redis
	$(RUN) $(PY) -m lbviral.ml.batch_score
	$(COMPOSE) restart api
pipeline: ingest etl train score

stream:           ## replay held-out listens through Kafka and score them live
	$(COMPOSE) --profile stream up -d streamer producer
stream-stop:
	$(COMPOSE) --profile stream stop streamer producer
# Real data: the streamer is OOM-killed in a 7.7 GB Docker VM, so run it on the host
# (terminal 1: make streamer-host) and start only the producer in Docker (terminal 2:
# PRODUCER_ARGS="--speedup 3000" make producer). Stop with Ctrl-C + make stream-stop.
streamer-host:    ## streaming job on the host (needs .venv + Java 17); Kafka/Redis/MLflow stay in Docker. STREAM_ARGS="--max-offsets N"
	PYTHONPATH=src MLFLOW_TRACKING_URI=http://localhost:5001 KAFKA_BOOTSTRAP=localhost:9094 \
	  SPARK_DRIVER_MEMORY=$(or $(SPARK_DRIVER_MEMORY),8g) .venv/bin/python -m lbviral.streaming.stream_features $(STREAM_ARGS)
producer:         ## only the Kafka replay producer (PRODUCER_ARGS="--speedup 3000 --max-events N")
	$(COMPOSE) --profile stream up -d producer
clean-stream:     ## forget stream state for a fresh demo (run after stream-stop)
	rm -rf data/checkpoints/stream_features data/stream
	-$(COMPOSE) exec -T kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --delete --topic listens
	-$(COMPOSE) exec -T redis redis-cli del leaderboard:live meta:stream
	-$(COMPOSE) exec -T redis sh -c "redis-cli --scan --pattern 'live:*' | xargs -r redis-cli del"

# Live demo shortcuts (all logic in scripts/demo.sh). Order: demo-setup (terminal 2) ->
# demo-streamer (terminal 1, leave running) -> demo-producer (terminal 2) -> demo-stop.
.PHONY: demo-setup demo-streamer demo-producer demo-check demo-stop
demo-setup:       ## start services, check batch board + HEADSHOT, reset the stream
	@bash scripts/demo.sh setup
demo-streamer:    ## terminal 1: streaming job on the host
	@bash scripts/demo.sh streamer
demo-producer:    ## terminal 2: start the replay (8M events, 700x) and open the dashboard
	@bash scripts/demo.sh producer
demo-check:       ## is the API up, batch board loaded, HEADSHOT findable?
	@bash scripts/demo.sh check
demo-stop:        ## stop the replay and pause containers (keeps Redis data; Ctrl-C terminal 1 too)
	@bash scripts/demo.sh stop

# `make sample` is fully isolated from the real pipeline: its own data folder (data/_sample),
# MLflow experiment and registered model, and Redis database 1. It can never overwrite the real
# silver/gold/replay data, viral_track@champion, or the demo leaderboards in Redis database 0.
# (So the API/UI, which read database 0, do not show the sample leaderboard.)
SAMPLE_VARS = LB_SAMPLE=1 LB_EXPERIMENT=viral-track-sample LB_MODEL_NAME=viral_track_sample REDIS_DB=1
ifdef LOCAL
SAMPLE_RUN = env LB_DATA_DIR="$(CURDIR)/data/_sample" $(SAMPLE_VARS) $(RUN)
else
SAMPLE_RUN = $(COMPOSE) run --rm -e LB_DATA_DIR=/opt/lbviral/data/_sample $(addprefix -e ,$(SAMPLE_VARS)) runner
endif
sample:           ## run the whole pipeline on a small synthetic dataset (isolated: data/_sample, viral_track_sample, Redis db 1)
	$(SAMPLE_RUN) $(PY) -m lbviral.sample_data
	$(SAMPLE_RUN) $(PY) -m lbviral.etl.features
	$(SAMPLE_RUN) $(PY) -m lbviral.ml.train --quick --val-weeks 1 --test-weeks 1
	$(SAMPLE_RUN) $(PY) -m lbviral.ml.batch_score

# Use the project venv when it exists (host), plain tools otherwise (CI).
BIN = $(if $(wildcard .venv/bin/pytest),.venv/bin/,)
test:             ## unit tests (local venv with requirements-dev.txt and Java 17)
	PYTHONPATH=src $(BIN)pytest -q
lint:
	$(BIN)ruff check src tests dags ui
dag-check:        ## parse the DAGs inside the running Airflow container (no import errors, 4 DAGs)
	$(COMPOSE) exec -T airflow python -c "from airflow.models import DagBag; \
	b = DagBag('/opt/lbviral/dags', include_examples=False); \
	assert not b.import_errors, b.import_errors; assert len(b.dags) == 4, b.dag_ids; print(sorted(b.dag_ids))"
