"""Follow-up to spike_investigation: is the 07-27 / 08-03 surge a MusicBrainz-mapping artifact?

Daily share of listens whose track_key is an unmapped hash ("t:"), and for the spike-positive
unmapped tracks, whether a mapped twin (same artist + title) lost listeners at the same time.
"""

import sys
from pathlib import Path

from pyspark.sql import functions as F

from lbviral import config
from lbviral.spark import get_spark

out = Path(sys.argv[1])
spark = get_spark("lbviral-spike-mapping")
silver = spark.read.parquet(str(config.SILVER_DIR))
daily = silver.groupBy("listen_date").agg(
    F.count("*").alias("listens"),
    F.avg(F.col("track_key").startswith("t:").cast("int")).alias("unmapped_share"),
).orderBy("listen_date").toPandas()
daily.to_csv(out / "daily_unmapped_share.csv", index=False)
print(daily.to_string())

gold = spark.read.parquet(str(config.GOLD_DIR)).where("labeled = 1 AND viral = 1")
spike_pos = gold.where(F.col("week").isin("2026-07-13", "2026-07-20")).select("track_key").distinct()
names = spark.read.parquet(str(config.TRACKS_DIR))
norm = F.lower(F.concat_ws(" :: ", "artist_name", "recording_name"))
sp_names = spike_pos.join(names, "track_key").select("track_key", norm.alias("nm"))
twins = names.select(F.col("track_key").alias("twin_key"), norm.alias("nm")).join(sp_names, "nm").where(
    "twin_key != track_key")
weekly = spark.read.parquet(str(config.WEEKLY_DIR))
pairs = twins.select("track_key", "twin_key")
keys = pairs.select(F.col("track_key").alias("k")).union(pairs.select(F.col("twin_key").alias("k"))).distinct()
w = weekly.join(keys.withColumnRenamed("k", "track_key"), "track_key").where(
    (F.col("week") >= "2026-06-29") & (F.col("week") <= "2026-08-24"))
mine = w.join(pairs.select("track_key").distinct(), "track_key").groupBy("week").agg(
    F.sum("listeners").alias("spike_keys_listeners"))
twin = w.join(pairs.select(F.col("twin_key").alias("track_key")).distinct(), "track_key").groupBy("week").agg(
    F.sum("listeners").alias("twin_keys_listeners"))
res = mine.join(twin, "week", "full").orderBy("week").toPandas()
res.to_csv(out / "spike_twin_keys.csv", index=False)
print("spike positives with a same-name twin key:", pairs.select("track_key").distinct().count(),
      "of", spike_pos.count())
print(res.to_string())
