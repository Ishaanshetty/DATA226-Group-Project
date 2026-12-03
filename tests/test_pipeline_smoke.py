"""End-to-end smoke test on synthetic data: gold features -> trained model beats chance."""

from pyspark.sql import functions as F

from lbviral.config import LABEL_COL
from lbviral.etl.features import build_gold
from lbviral.ml.evaluate import metrics, with_score
from lbviral.ml.train import add_weights, candidate_grid, make_pipeline, time_split
from lbviral.sample_data import generate


def test_synthetic_pipeline_learns_signal(spark):
    pdf = generate(tracks=1500, users=4000, weeks=14, seed=3)
    silver = spark.createDataFrame(pdf)
    gold, *_ = build_gold(silver)
    labeled = gold.where(F.col("labeled") == 1).cache()
    assert labeled.agg(F.sum(LABEL_COL)).first()[0] > 0

    train, _, test, refit_extra, _ = time_split(labeled, 1, 2)
    _, est, _ = next(c for c in candidate_grid(quick=True) if c[0] == "random_forest")
    model = make_pipeline(est).fit(add_weights(train.unionByName(refit_extra)))
    m = metrics(with_score(model.transform(test)), ks=(10,))
    assert m["auc_roc"] > 0.75
    assert m["auc_pr"] > 3 * m["base_rate"]  # clear lift over random ranking
