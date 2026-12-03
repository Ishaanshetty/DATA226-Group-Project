"""Evaluation helpers for an imbalanced, time-ordered ranking problem.

AUC-PR / AUC-ROC come from Spark ML's ``BinaryClassificationEvaluator`` (Week 8).
Precision@K and recall@K are computed per week (the leaderboard is weekly) and
averaged over the evaluated weeks. With a ~0.08 % base rate a week has ~100-200
positives among ~150k candidates, so P@20 has a resolution of 0.05 per week:
read small-K numbers together with recall@K at larger K.
"""

from __future__ import annotations

from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from lbviral.config import LABEL_COL


def with_score(pred: DataFrame) -> DataFrame:
    """Add ``score`` = P(viral) from the model's ``probability`` vector (class 1)."""
    return pred.withColumn("score", vector_to_array("probability").getItem(1))


def auc(df: DataFrame, score_col: str, metric: str) -> float:
    ev = BinaryClassificationEvaluator(labelCol=LABEL_COL, rawPredictionCol=score_col, metricName=metric)
    return float(ev.evaluate(df.withColumn(score_col, F.col(score_col).cast("double"))))


def _top_k(df: DataFrame, score_col: str, k: int) -> DataFrame:
    # Ties at the cut-off are broken arbitrarily by row_number().
    w = Window.partitionBy("week").orderBy(F.desc(score_col))
    return df.withColumn("rk", F.row_number().over(w)).where(F.col("rk") <= k)


def precision_at_k(df: DataFrame, score_col: str, k: int) -> float:
    """Mean over weeks of the viral rate among the week's top-k scored tracks."""
    weekly = _top_k(df, score_col, k).groupBy("week").agg(F.avg(LABEL_COL).alias("p"))
    return float(weekly.agg(F.avg("p")).first()[0] or 0.0)


def recall_at_k(df: DataFrame, score_col: str, k: int) -> float:
    """Mean over weeks (with at least one positive) of the share of the week's virals found in its top k."""
    hits = _top_k(df, score_col, k).groupBy("week").agg(F.sum(LABEL_COL).alias("hits"))
    pos = df.groupBy("week").agg(F.sum(LABEL_COL).alias("pos")).where(F.col("pos") > 0)
    weekly = pos.join(hits, "week", "left").select((F.coalesce("hits", F.lit(0)) / F.col("pos")).alias("r"))
    return float(weekly.agg(F.avg("r")).first()[0] or 0.0)


def metrics(
    df: DataFrame, score_col: str = "score", prefix: str = "", ks: tuple[int, ...] = (20, 100, 1000)
) -> dict:
    out = {
        f"{prefix}auc_pr": auc(df, score_col, "areaUnderPR"),
        f"{prefix}auc_roc": auc(df, score_col, "areaUnderROC"),
        f"{prefix}base_rate": float(df.agg(F.avg(LABEL_COL)).first()[0] or 0.0),
    }
    for k in ks:
        out[f"{prefix}precision_at_{k}"] = precision_at_k(df, score_col, k)
        out[f"{prefix}recall_at_{k}"] = recall_at_k(df, score_col, k)
    return out
