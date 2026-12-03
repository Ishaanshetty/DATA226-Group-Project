"""Score the most recent complete week with the champion model and publish to Redis.

    python -m lbviral.ml.batch_score [--top 20000]
"""

from __future__ import annotations

import argparse

import mlflow
import mlflow.spark
from mlflow.tracking import MlflowClient
from pyspark.sql import Window
from pyspark.sql import functions as F

from lbviral import config
from lbviral.config import FEATURE_COLS, SERVICES
from lbviral.ml.evaluate import with_score
from lbviral.serving import feature_store
from lbviral.spark import get_spark

HISTORY_WEEKS = 12


def champion_uri() -> str:
    return f"models:/{SERVICES.model_name}@{SERVICES.model_alias}"


def publish_model_meta(r) -> None:
    client = MlflowClient(tracking_uri=SERVICES.mlflow_uri)
    mv = client.get_model_version_by_alias(SERVICES.model_name, SERVICES.model_alias)
    run = client.get_run(mv.run_id)
    meta = {"version": mv.version, "run_id": mv.run_id, "best_model": run.data.params.get("best_model", "")}
    meta.update({k: round(v, 5) for k, v in run.data.metrics.items() if k.startswith(("test_", "baseline_test_"))})
    r.hset("meta:model", mapping=meta)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=20000, help="tracks to publish to Redis")
    args = ap.parse_args()
    problem = config.sample_isolation_problem()
    if problem:
        raise SystemExit(f"refusing to batch-score: {problem}")

    spark = get_spark("lbviral-score")
    mlflow.set_tracking_uri(SERVICES.mlflow_uri)
    model = mlflow.spark.load_model(champion_uri())

    gold = spark.read.parquet(str(config.GOLD_DIR))
    latest = gold.agg(F.max("week")).first()[0]
    current = gold.where(F.col("week") == F.lit(latest))
    scored = with_score(model.transform(current)).select("track_key", "week", "score", *FEATURE_COLS)
    scored.write.mode("overwrite").parquet(str(config.PREDICTIONS_DIR / f"week={latest}"))

    tracks = spark.read.parquet(str(config.TRACKS_DIR))
    weekly = spark.read.parquet(str(config.WEEKLY_DIR))
    top = scored.orderBy(F.desc("score")).limit(args.top)

    w = Window.partitionBy("track_key").orderBy(F.desc("week"))
    hist = (
        weekly.join(top.select("track_key"), "track_key")
        .withColumn("rk", F.row_number().over(w))
        .where(F.col("rk") <= HISTORY_WEEKS)
        .groupBy("track_key")
        .agg(F.sort_array(F.collect_list(F.struct(F.col("week").cast("string").alias("week"), "listeners")))
             .alias("history"))
    )
    out = top.join(tracks, "track_key", "left").join(hist, "track_key", "left").withColumn(
        "week", F.col("week").cast("string")
    )

    r = feature_store.client()
    r.delete(feature_store.LEADERBOARDS["batch"])
    rows = (row.asDict(recursive=True) for row in out.toLocalIterator())
    n = feature_store.write_tracks(r, rows, source="batch")
    publish_model_meta(r)
    r.hset("meta:model", "scored_week", str(latest))
    print(f"published {n} tracks for week {latest}")


if __name__ == "__main__":
    main()
