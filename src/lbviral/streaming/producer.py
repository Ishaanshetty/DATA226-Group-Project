"""Replay the held-out tail of listens into Kafka in event-time order.

    python -m lbviral.streaming.producer --speedup 2000

With --speedup 2000, one real second carries ~33 minutes of listening, so the
14-day replay finishes in ~10 minutes - good for a live demo. On real data the
streaming job sustains ~11k events/s, i.e. about --speedup 700; faster replays
build a Kafka backlog that the job drains at maxOffsetsPerTrigger per batch.

Messages are keyed by track_key, so all listens of a track hash to the same
partition (per-track order is kept). The producer is idempotent (acks=all, no
duplicates on broker retries); the event time travels in the JSON payload and is
what the streaming job windows on.
"""

from __future__ import annotations

import argparse
import json
import time

import pyarrow.dataset as ds
from confluent_kafka import Producer

from lbviral import config
from lbviral.config import SERVICES

COLS = ["listened_at", "user_id", "track_key", "artist_key", "recording_name", "artist_name"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speedup", type=float, default=2000.0)
    ap.add_argument("--max-events", type=int, default=0, help="0 = all")
    ap.add_argument("--source", default=str(config.REPLAY_DIR))
    args = ap.parse_args()

    producer = Producer({"bootstrap.servers": SERVICES.kafka_bootstrap, "linger.ms": 50,
                         "compression.type": "zstd", "enable.idempotence": True})
    failed = 0

    def on_delivery(err, _msg) -> None:
        nonlocal failed
        if err is not None:
            failed += 1

    dataset = ds.dataset(args.source, format="parquet")
    t_wall0 = time.time()
    t_event0 = None
    sent = 0
    # Silver wrote the replay ordered by listened_at; batches preserve that order.
    for batch in dataset.to_batches(columns=COLS, batch_size=50_000):
        for rec in batch.to_pylist():
            ts = rec["listened_at"].timestamp()
            if t_event0 is None:
                t_event0 = ts
            lag = (ts - t_event0) / args.speedup - (time.time() - t_wall0)
            if lag > 0:
                time.sleep(lag)
            rec["listened_at"] = rec["listened_at"].isoformat()
            value = json.dumps(rec)
            while True:
                try:
                    producer.produce(SERVICES.kafka_topic, key=rec["track_key"], value=value,
                                     on_delivery=on_delivery)
                    break
                except BufferError:  # local queue full at high replay rates: drain, then retry
                    producer.poll(0.5)
            sent += 1
            if sent % 10_000 == 0:
                producer.poll(0)
                print(f"sent {sent:,} events (event time {rec['listened_at']})", flush=True)
            if args.max_events and sent >= args.max_events:
                break
        if args.max_events and sent >= args.max_events:
            break
    producer.flush()
    print(f"done: {sent:,} events, {failed:,} delivery failures")


if __name__ == "__main__":
    main()
