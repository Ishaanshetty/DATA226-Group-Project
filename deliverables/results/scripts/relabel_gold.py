"""Write a copy of gold/track_week_features with the viral label recomputed for another growth ratio.

    PYTHONPATH=src .venv/bin/python deliverables/results/scripts/relabel_gold.py 2.0 5.0

Equivalent to rebuilding gold with LB_GROWTH_RATIO=<r>: the label only depends on
`listeners` and `future_peak_listeners`, which gold already stores, and every
feature is label-independent. Writing to data/gold_sensitivity/g<r>/ keeps the
production gold (3.0) untouched, so it always matches the champion.
"""

import sys
from dataclasses import replace

from pyspark.sql import functions as F

from lbviral import config
from lbviral.config import LABELS
from lbviral.etl.labels import viral_condition
from lbviral.spark import get_spark

spark = get_spark("lbviral-relabel")
gold = spark.read.parquet(str(config.GOLD_DIR))
for r in map(float, sys.argv[1:]):
    cfg = replace(LABELS, growth_ratio=r)
    out = config.DATA_DIR / "gold_sensitivity" / f"g{r}" / "track_week_features"
    (gold.withColumn(config.LABEL_COL, viral_condition(F.col("listeners"), F.col("future_peak_listeners"), cfg))
     .write.mode("overwrite").partitionBy("week").parquet(str(out)))
    g = spark.read.parquet(str(out)).where("labeled = 1")
    print(r, out, g.agg(F.sum(config.LABEL_COL), F.avg(config.LABEL_COL)).first())
