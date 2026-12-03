"""Generate a small synthetic *silver* dataset with planted viral tracks.

    python -m lbviral.sample_data [--tracks 3000 --users 4000 --weeks 14]

Used by `make sample` and the smoke tests to exercise features -> train ->
score end to end in minutes, without downloading the real dump. Viral tracks
ramp up for two weeks before they burst, so the signal is learnable.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from lbviral import config

# Viral tracks ramp up for two weeks (the learnable early signal), then burst.
RAMP = {-2: 1.5, -1: 2.2, 0: 8.0, 1: 12.0}


def generate(tracks: int, users: int, weeks: int, seed: int = 7, start: date = date(2026, 6, 1)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = start - timedelta(days=start.weekday())  # Monday
    base = rng.gamma(shape=1.2, scale=4.0, size=tracks)
    debut = rng.integers(0, weeks // 2, size=tracks)
    viral = rng.random(tracks) < 0.06
    spike_week = rng.integers(3, weeks - 1, size=tracks)
    rows = []
    for t in range(tracks):
        artist = t // 4
        for w in range(debut[t], weeks):
            lam = base[t]
            if viral[t]:
                lam *= RAMP.get(w - spike_week[t], 10.0 if w > spike_week[t] else 1.0)
            n_listeners = rng.poisson(lam)
            if n_listeners == 0:
                continue
            listeners = rng.choice(users, size=min(n_listeners, users), replace=False)
            for u in listeners:
                for _ in range(1 + rng.poisson(0.5)):
                    ts = datetime.combine(start + timedelta(weeks=int(w)), datetime.min.time()) + timedelta(
                        seconds=int(rng.integers(0, 7 * 86400)))
                    rows.append((ts, int(u), f"track-{t:05d}", f"artist-{artist:04d}",
                                 f"Song {t}", f"Artist {artist}"))
    df = pd.DataFrame(rows, columns=["listened_at", "user_id", "track_key", "artist_key",
                                     "recording_name", "artist_name"])
    df["listen_date"] = df["listened_at"].dt.date
    return df.drop_duplicates(["user_id", "listened_at", "track_key"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=int, default=3000)
    ap.add_argument("--users", type=int, default=4000)
    ap.add_argument("--weeks", type=int, default=14)
    args = ap.parse_args()

    from lbviral.spark import get_spark

    pdf = generate(args.tracks, args.users, args.weeks)
    spark = get_spark("lbviral-sample")
    df = spark.createDataFrame(pdf)
    replay_start = pdf["listen_date"].max() - timedelta(days=13)
    replay_start -= timedelta(days=replay_start.weekday())
    from pyspark.sql import functions as F

    df.where(F.col("listen_date") < F.lit(replay_start)).write.mode("overwrite").partitionBy(
        "listen_date").parquet(str(config.SILVER_DIR))
    df.where(F.col("listen_date") >= F.lit(replay_start)).orderBy("listened_at").write.mode(
        "overwrite").parquet(str(config.REPLAY_DIR))
    print(f"synthetic listens: {len(pdf):,} (replay from {replay_start})")


if __name__ == "__main__":
    main()
