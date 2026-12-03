"""Post-hoc evaluation of the 3.0 champion and of each model family, for the report.

    PYTHONPATH=src MLFLOW_TRACKING_URI=http://localhost:5001 .venv/bin/python \
        deliverables/results/scripts/eval_models.py OUT_DIR

Writes (OUT_DIR):
  scored_all.parquet       champion score for every gold row (+ replay-extended labels for 10-19 / 10-26)
  family_test_scores.parquet  test-week scores of LR / RF / GBT refit on train+val (best val config each)
  weekly_listeners.parquet weekly listeners per track: gold track_week_agg + the held-out replay weeks
  family_metrics.json      Spark-evaluator metrics per family on the test weeks
"""

import json
import sys
from pathlib import Path

import mlflow
import mlflow.spark
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.sql import functions as F

from lbviral import config
from lbviral.config import FEATURE_COLS, LABEL_COL, LABELS, SERVICES
from lbviral.etl.features import with_week
from lbviral.etl.labels import future_peak, viral_condition
from lbviral.ml.evaluate import metrics, with_score
from lbviral.ml.train import SEED, add_weights, make_pipeline, time_split
from lbviral.spark import get_spark

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
spark = get_spark("lbviral-eval")
mlflow.set_tracking_uri(SERVICES.mlflow_uri)

gold_all = spark.read.parquet(str(config.GOLD_DIR)).withColumn("week", F.col("week").cast("date"))

# ---- weekly listeners incl. the held-out replay weeks (2026-11-02, 11-09)
weekly = spark.read.parquet(str(config.WEEKLY_DIR)).withColumn("week", F.col("week").cast("date"))
replay = with_week(spark.read.parquet(str(config.REPLAY_DIR)).withColumn("listen_date", F.to_date("listened_at")))
replay_weekly = replay.groupBy("track_key", "week").agg(
    F.count("*").alias("listens"), F.countDistinct("user_id").alias("listeners"),
    F.countDistinct("listen_date").alias("days_active"))
weekly_ext = weekly.select("track_key", "week", "listens", "listeners", "days_active").unionByName(replay_weekly)
weekly_ext.write.mode("overwrite").parquet(str(out / "weekly_listeners.parquet"))
weekly_ext = spark.read.parquet(str(out / "weekly_listeners.parquet"))
print("replay weeks:", [r.week for r in replay_weekly.select("week").distinct().orderBy("week").collect()])

# replay-extended label for the weeks gold leaves unlabeled
fp_ext = future_peak(weekly_ext, LABELS.horizon_weeks).withColumnRenamed("future_peak_listeners", "fp_ext")
gold_ext = (
    gold_all.join(fp_ext, ["track_key", "week"], "left")
    .withColumn("viral_ext", viral_condition(F.col("listeners"), F.col("fp_ext")))
    .withColumn("fp_ext", F.coalesce("fp_ext", F.lit(0)))
)

# ---- champion scores everywhere
champion = mlflow.spark.load_model(f"models:/{SERVICES.model_name}@{SERVICES.model_alias}")
scored = with_score(champion.transform(gold_ext)).select(
    "track_key", "artist_key", "week", "score", LABEL_COL, "viral_ext", "labeled", "future_peak_listeners",
    "fp_ext", *FEATURE_COLS)
scored.write.mode("overwrite").parquet(str(out / "scored_all.parquet"))

# out-of-time check on the replay-extended weeks (never used for training or selection)
ext = spark.read.parquet(str(out / "scored_all.parquet")).where("labeled = 0").withColumn(LABEL_COL, F.col("viral_ext"))
ext_weeks = [r.week for r in ext.select("week").distinct().orderBy("week").collect()]
extra = {"replay_extended_weeks": [str(w) for w in ext_weeks]}
for wk in ext_weeks:
    sub = ext.where(F.col("week") == F.lit(wk))
    extra[str(wk)] = {**metrics(sub, prefix="model_"), **metrics(sub.withColumn("score", F.col("growth_1w")),
                                                                    prefix="baseline_")}

# ---- per family test metrics (best val config of each, refit on train+val like the champion)
gold = gold_all.where("labeled = 1")
train, val, test, _, info = time_split(gold, 2, 2, embargo_weeks=0)  # the champion's original split
train = train.sampleBy(LABEL_COL, {0: 0.5, 1: 1.0}, seed=SEED)
fit_df = add_weights(train.unionByName(val)).cache()
test = test.cache()
common = dict(featuresCol="features", labelCol=LABEL_COL, weightCol="weight")
families = {
    "logreg": LogisticRegression(**common, regParam=0.01, elasticNetParam=0.0),
    "random_forest": RandomForestClassifier(**common, numTrees=100, maxDepth=10, seed=SEED),
    "gbt": GBTClassifier(**common, maxIter=60, maxDepth=4, stepSize=0.1, seed=SEED),
}
fam_metrics = {"split": info}
cols = test.select("track_key", "week", LABEL_COL, "growth_1w", "listeners")
for name, est in families.items():
    s = with_score(make_pipeline(est).fit(fit_df).transform(test))
    fam_metrics[name] = metrics(s, prefix="test_")
    cols = cols.join(s.select("track_key", "week", F.col("score").alias(f"score_{name}")), ["track_key", "week"])
    print(name, fam_metrics[name], flush=True)
base_val = metrics(val.withColumn("score", F.col("growth_1w")), prefix="baseline_val_")
fam_metrics["baseline_val"] = base_val
fam_metrics["replay_extended"] = extra
cols.write.mode("overwrite").parquet(str(out / "family_test_scores.parquet"))
(out / "family_metrics.json").write_text(json.dumps(fam_metrics, indent=2, default=str))
print(json.dumps(fam_metrics, indent=2, default=str))
