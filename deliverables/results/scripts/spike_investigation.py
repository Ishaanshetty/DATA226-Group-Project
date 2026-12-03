"""Why do label weeks 2026-07-13 and 07-20 have 2-3x the usual number of positives?

    PYTHONPATH=src .venv/bin/python deliverables/results/scripts/spike_investigation.py OUT_DIR

For each labelled week t, take its positive tracks and look at who listened to them in
the label horizon (t+1, t+2): how many distinct users, how concentrated, how many are
brand-new users, and how platform-wide activity moved.
"""

import json
import sys
from pathlib import Path

from pyspark.sql import Window
from pyspark.sql import functions as F

from lbviral import config
from lbviral.etl.features import with_week
from lbviral.spark import get_spark

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
spark = get_spark("lbviral-spike")
silver = with_week(spark.read.parquet(str(config.SILVER_DIR)))
gold = spark.read.parquet(str(config.GOLD_DIR)).where("labeled = 1")

# ---- platform activity per week
user_first = silver.groupBy("user_id").agg(F.min("week").alias("first_week"))
weekly_users = silver.groupBy("week", "user_id").agg(F.count("*").alias("n")).join(user_first, "user_id")
platform = weekly_users.groupBy("week").agg(
    F.sum("n").alias("listens"),
    F.count("*").alias("active_users"),
    F.sum((F.col("first_week") == F.col("week")).cast("int")).alias("new_users"),
    F.expr("percentile_approx(n, 0.5)").alias("median_listens_per_user"),
    F.max("n").alias("max_listens_one_user"),
).orderBy("week")
platform_pd = platform.toPandas()
platform_pd.to_csv(out_dir / "platform_weekly.csv", index=False)

# ---- who listened to week-t positives during t+1..t+2
pos = gold.where("viral = 1").select("track_key", F.col("week").cast("date").alias("label_week"))
pairs = (
    silver.select("user_id", "track_key", "week")
    .join(F.broadcast(pos), "track_key")
    .where((F.col("week") > F.col("label_week")) & (F.col("week") <= F.date_add("label_week", 14)))
    .select("label_week", "track_key", "user_id").distinct()
    .join(user_first, "user_id")
    .cache()
)
per_user = pairs.groupBy("label_week", "user_id", "first_week").agg(F.countDistinct("track_key").alias("k"))
w = Window.partitionBy("label_week").orderBy(F.desc("k"))
ranked = per_user.withColumn("rk", F.row_number().over(w))
summary = ranked.groupBy("label_week").agg(
    F.countDistinct("user_id").alias("distinct_users"),
    F.sum("k").alias("user_track_pairs"),
    (F.sum(F.when(F.col("rk") <= 10, F.col("k"))) / F.sum("k")).alias("share_pairs_top10_users"),
    (F.sum(F.when(F.col("rk") <= 50, F.col("k"))) / F.sum("k")).alias("share_pairs_top50_users"),
    F.sum((F.col("k") >= 20).cast("int")).alias("users_on_20plus_positive_tracks"),
    (F.sum(F.when(F.col("first_week") > F.col("label_week"), F.col("k"))) / F.sum("k")).alias(
        "share_pairs_from_new_users"),
).orderBy("label_week")
summary_pd = summary.toPandas()
n_pos = gold.where("viral = 1").groupBy(F.col("week").cast("date").alias("label_week")).count().toPandas()
summary_pd = summary_pd.merge(n_pos.rename(columns={"count": "positives"}), on="label_week")
summary_pd.to_csv(out_dir / "spike_weekly_positive_audience.csv", index=False)

# ---- the heaviest contributors in the spike weeks
spike = ["2026-07-13", "2026-07-20"]
top_users = (
    ranked.where(F.col("label_week").cast("string").isin(spike) & (F.col("rk") <= 15))
    .orderBy("label_week", "rk").drop("user_id").toPandas()  # rank only: no third-party user IDs in the repo
)
top_users.to_csv(out_dir / "spike_top_users.csv", index=False)

# per-track: share of a spike-positive track's horizon listeners that are "cohort" users (k >= 20)
cohort = per_user.where("k >= 20").select("label_week", "user_id", F.lit(1).alias("cohort"))
track_share = (
    pairs.join(cohort, ["label_week", "user_id"], "left")
    .groupBy("label_week", "track_key")
    .agg(F.count("*").alias("horizon_listeners"), F.sum(F.coalesce("cohort", F.lit(0))).alias("cohort_listeners"))
    .withColumn("cohort_share", F.col("cohort_listeners") / F.col("horizon_listeners"))
)
ts = track_share.groupBy("label_week").agg(
    F.avg("cohort_share").alias("mean_cohort_share"),
    F.avg((F.col("cohort_share") >= 0.5).cast("int")).alias("frac_tracks_cohort_majority"),
).orderBy("label_week").toPandas()
ts.to_csv(out_dir / "spike_cohort_share.csv", index=False)

# would the positives survive if the cohort were removed? recount listeners without cohort users
g_spike = gold.where("viral = 1").select("track_key", F.col("week").cast("date").alias("label_week"), "listeners")
no_cohort = (
    track_share.join(g_spike, ["label_week", "track_key"])
    .withColumn("still_viral", ((F.col("horizon_listeners") - F.col("cohort_listeners")) >= 30).cast("int"))
    .groupBy("label_week").agg(F.sum("still_viral").alias("positives_meeting_30_without_cohort"))
    .orderBy("label_week").toPandas()
)
no_cohort.to_csv(out_dir / "spike_without_cohort.csv", index=False)

print(platform_pd.to_string())
print(summary_pd.to_string())
print(top_users.to_string())
print(ts.to_string())
print(no_cohort.to_string())
json.dump({"spike_weeks": spike}, open(out_dir / "spike_meta.json", "w"))
