#!/usr/bin/env bash
# Live demo helper. Run through make from the project folder:
#   make demo-setup      terminal 2, ~25 min before: start services, check them, reset the stream
#   make demo-streamer   terminal 1: streaming job on the host (leave running)
#   make demo-producer   terminal 2, ~10 min before the demo: start the Kafka replay, open the dashboard
#   make demo-check      any time: is the API up, is the batch board loaded, can we find HEADSHOT?
#   make demo-stop       after: stop the replay and pause the containers (keeps Redis data)
set -u
cd "$(dirname "$0")/.."

COMPOSE="docker compose"
API="http://localhost:8000"
HEADSHOT_KEY="t:e1d002168b1efe5559a4c1619db66834"

say()  { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
ok()   { printf '  \033[32mOK\033[0m    %s\n' "$*"; }
bad()  { printf '  \033[31mFAIL\033[0m  %s\n' "$*"; }

wait_for() {  # wait_for <description> <seconds> <command...>
  local what=$1 secs=$2; shift 2
  printf '  waiting for %s ' "$what"
  for _ in $(seq "$secs"); do
    if "$@" >/dev/null 2>&1; then printf '\n'; ok "$what"; return 0; fi
    printf '.'; sleep 1
  done
  printf '\n'; bad "$what did not come up within ${secs}s"; return 1
}

check() {
  local failed=0 body
  say "Checking the demo state"
  if curl -sf "$API/health" >/dev/null; then ok "API is up"; else bad "API not reachable: run 'make demo-setup'"; return 1; fi

  body=$(curl -s "$API/model")
  if python3 -c 'import json,sys; m=json.load(sys.stdin); sys.exit(0 if m.get("version") or m.get("scored_week") else 1)' <<<"$body" 2>/dev/null; then
    ok "model: $(python3 -c 'import json,sys; m=json.load(sys.stdin); print("version", m.get("version"), "| scored week", m.get("scored_week"))' <<<"$body")"
  else bad "no model info from /model"; failed=1; fi

  body=$(curl -s "$API/leaderboard?source=batch&k=3")
  if python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin) else 1)' <<<"$body" 2>/dev/null; then
    ok "batch leaderboard loaded"
  else
    bad "batch leaderboard is EMPTY. Fix (takes a few minutes):"
    echo "        export SPARK_DRIVER_MEMORY=12g SPARK_SHUFFLE_PARTITIONS=200 && make score LOCAL=1"
    failed=1
  fi

  if curl -sf "$API/track/$HEADSHOT_KEY" >/dev/null; then ok "HEADSHOT lookup works"; else bad "HEADSHOT not found in the batch scores: re-run batch scoring: export SPARK_DRIVER_MEMORY=12g SPARK_SHUFFLE_PARTITIONS=200 && make score LOCAL=1"; failed=1; fi
  return $failed
}

case "${1:-}" in
  setup)
    say "Starting services (redis, kafka, mlflow, airflow, api, ui)"
    $COMPOSE up -d redis kafka mlflow airflow api ui || { bad "docker compose up failed. Is Docker Desktop running?"; exit 1; }
    wait_for "API"   120 curl -sf "$API/health"
    wait_for "Kafka" 120 $COMPOSE exec -T kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --list

    check; checked=$?

    say "Resetting the stream (keeps the batch leaderboard)"
    make -s stream-stop clean-stream >/dev/null 2>&1; ok "stream state cleared"


    say "Next"
    echo "  Terminal 1:  make demo-streamer     (wait for 'batch 0: scored ...')"
    echo "  Terminal 2:  make demo-producer     (~10 min before the demo)"
    [ "$checked" -eq 0 ] || echo "  Fix the FAIL lines above first."
    ;;

  streamer)
    say "Streaming job on the host. Leave this terminal running; Ctrl-C to stop."
    SPARK_DRIVER_MEMORY=8g SPARK_SHUFFLE_PARTITIONS=64 exec make streamer-host
    ;;

  producer)
    say "Starting the Kafka replay: 8M events at 700x (~6 days of week 2026-11-02, ~12 min to consume)"
    PRODUCER_ARGS="--speedup 700 --max-events 8000000" $COMPOSE --profile stream up -d producer || exit 1
    ok "producer started; the first scored batch appears in ~67 s"
    if command -v open >/dev/null; then opener=open; elif command -v xdg-open >/dev/null; then opener=xdg-open; else opener=""; fi
    if [ -n "$opener" ] && $opener "http://localhost:8501" >/dev/null 2>&1; then
      ok "opened the dashboard: go to the Live tab and turn on auto-refresh"
    else
      ok "open http://localhost:8501, go to the Live tab and turn on auto-refresh"
    fi
    ;;

  check)
    check
    ;;

  stop)
    say "Stopping the replay producer"
    $COMPOSE --profile stream stop streamer producer >/dev/null 2>&1; ok "producer stopped"
    echo "  Press Ctrl-C in terminal 1 to stop the streaming job."
    say "Pausing all project containers (data kept; do NOT use 'make down')"
    $COMPOSE stop >/dev/null 2>&1; ok "containers stopped. To run again: make demo-setup"
    ;;

  *)
    echo "usage: make demo-setup | demo-streamer | demo-producer | demo-check | demo-stop"; exit 2
    ;;
esac
