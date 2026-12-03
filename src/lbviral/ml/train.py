"""Train and compare viral-track classifiers with Spark ML, tracked in MLflow.

    python -m lbviral.ml.train [--neg-frac 0.3] [--quick]

Split is strictly by time: train on early weeks, pick the model on the next
validation weeks, report final numbers on the last (unseen) test weeks. An
embargo of ``horizon_weeks`` separates the parts, so no label used for training
or selection is computed from listener counts inside a later part.

Tuning follows the Week 8 pattern (ParamGridBuilder grid + an Evaluator picks
the best params), but the selection loop is written out by hand instead of
using CrossValidator / TrainValidationSplit: both of those split rows at
random, which would mix future weeks into training. Each candidate is a nested
MLflow run (the Week 9 "one run per candidate" pattern).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import mlflow
import mlflow.spark
import pyspark
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import Imputer, StandardScaler, VectorAssembler
from pyspark.ml.tuning import ParamGridBuilder
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from lbviral import config
from lbviral.config import FEATURE_COLS, LABEL_COL, LABELS, SERVICES
from lbviral.ml.evaluate import metrics, with_score
from lbviral.ml.register import register_if_better
from lbviral.spark import get_spark

SEED = 42
# Upper bound on the positive-class weight (logged as a param with every run).
POS_WEIGHT_CAP = 50.0


def time_split(
    gold: DataFrame, val_weeks: int, test_weeks: int, embargo_weeks: int = LABELS.horizon_weeks,
) -> tuple[DataFrame, DataFrame, DataFrame, DataFrame, dict]:
    """Split labelled gold by week: train < gap < validation < gap < test, no shuffling.

    The label of week t is computed from listener counts in weeks t+1 .. t+horizon. Without
    a gap, the labels of the last train weeks would be computed from validation-week counts
    and the labels of the last validation weeks from test-week counts, so the model would be
    selected and refit on outcomes from the period it is graded on. ``embargo_weeks`` (default:
    the label horizon) drops that many weeks before validation and before test.

    Returns ``(train, val, test, refit_extra, info)``. ``refit_extra`` holds every week after
    train whose label still ends before the test weeks (the train->val gap plus validation);
    the final model is refit on ``train + refit_extra``. ``embargo_weeks=0`` restores the
    original back-to-back split.
    """
    weeks = [r.week for r in gold.select("week").distinct().orderBy("week").collect()]
    if any((b - a).days != 7 for a, b in zip(weeks, weeks[1:], strict=False)):
        raise ValueError("labelled gold weeks are not contiguous; the index-based embargo would be wrong")
    g = embargo_weeks
    if len(weeks) < val_weeks + test_weeks + 2 * g + 2:
        raise ValueError(f"need at least {val_weeks + test_weeks + 2 * g + 2} labeled weeks, have {len(weeks)}")
    test_start = weeks[-test_weeks]
    val_end = weeks[-(test_weeks + g) - 1]  # its label window ends just before test_start
    val_start = weeks[-(test_weeks + g + val_weeks)]
    train_end = weeks[-(test_weeks + g + val_weeks + g) - 1]  # its label window ends before val_start
    week = F.col("week")
    train = gold.where(week <= F.lit(train_end))
    val = gold.where((week >= F.lit(val_start)) & (week <= F.lit(val_end)))
    refit_extra = gold.where((week > F.lit(train_end)) & (week <= F.lit(val_end)))
    test = gold.where(week >= F.lit(test_start))
    # Keys deliberately differ from the CLI/MLproject params (val_weeks, test_weeks): `mlflow run`
    # logs those as params first, and MLflow refuses to change a param's value inside a run.
    info = {"train_range": f"{weeks[0]}..{train_end}", "val_range": f"{val_start}..{val_end}",
            "test_range": f"{test_start}..{weeks[-1]}", "embargo_weeks_n": g}
    return train, val, test, refit_extra, info


def add_weights(df: DataFrame) -> DataFrame:
    """Up-weight the rare positive class to balance the loss (used via ``weightCol``).

    Weight = negatives / positives, capped at ``POS_WEIGHT_CAP``. With a 0.08 % base
    rate the cap always binds, so every positive row counts 50x.
    """
    pos_rate = df.agg(F.avg(LABEL_COL)).first()[0] or 0.5
    w_pos = min((1 - pos_rate) / max(pos_rate, 1e-6), POS_WEIGHT_CAP)
    return df.withColumn("weight", F.when(F.col(LABEL_COL) == 1, F.lit(w_pos)).otherwise(F.lit(1.0)))


def make_pipeline(estimator) -> Pipeline:
    """Imputer (Estimator) -> VectorAssembler (Transformer) -> StandardScaler (Estimator) -> classifier.

    ``Pipeline.fit`` returns one ``PipelineModel`` (a Transformer), so the exact same
    preprocessing runs in training, batch scoring, streaming and the API.
    """
    imputed = [f"{c}_imp" for c in FEATURE_COLS]
    stages = [
        Imputer(inputCols=FEATURE_COLS, outputCols=imputed, strategy="median"),
        VectorAssembler(inputCols=imputed, outputCol="raw_features", handleInvalid="keep"),
        StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
        estimator,
    ]
    return Pipeline(stages=stages)


GRIDS: dict[str, tuple[type, dict[str, list]]] = {
    "logreg": (LogisticRegression, {"regParam": [0.0, 0.01], "elasticNetParam": [0.0]}),
    "random_forest": (RandomForestClassifier, {"numTrees": [100], "maxDepth": [6, 10], "seed": [SEED]}),
    "gbt": (GBTClassifier, {"maxIter": [60], "maxDepth": [4, 6], "stepSize": [0.1], "seed": [SEED]}),
}


def candidate_grid(quick: bool) -> list[tuple[str, object, dict]]:
    """(family, configured estimator, params) for every point of each family's ParamGridBuilder grid."""
    common = dict(featuresCol="features", labelCol=LABEL_COL, weightCol="weight")
    out = []
    for name, (cls, grid) in GRIDS.items():
        template = cls(**common)
        builder = ParamGridBuilder()
        for param_name, values in grid.items():
            builder = builder.addGrid(template.getParam(param_name), values)
        param_maps = builder.build()
        if quick:
            param_maps = param_maps[:1]
        for pm in param_maps:
            params = {p.name: v for p, v in pm.items()}
            # Build a fresh estimator from the names (Estimator.copy(pm) ignores Params owned by another uid).
            out.append((name, cls(**common, **params), params))
    return out


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def feature_importance(model: PipelineModel) -> dict[str, float]:
    est = model.stages[-1]
    if hasattr(est, "featureImportances"):
        vals = est.featureImportances.toArray()
    elif hasattr(est, "coefficients"):
        vals = [abs(v) for v in est.coefficients.toArray()]
    else:
        return {}
    return dict(sorted(zip(FEATURE_COLS, map(float, vals), strict=False), key=lambda kv: -kv[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--neg-frac", type=float, default=1.0, help="fraction of negatives kept in TRAIN only")
    ap.add_argument("--val-weeks", type=int, default=2)
    ap.add_argument("--test-weeks", type=int, default=2)
    ap.add_argument("--embargo-weeks", type=int, default=LABELS.horizon_weeks,
                    help="weeks dropped before validation and before test (0 = no gap, the original split)")
    ap.add_argument("--quick", action="store_true", help="one config per model family")
    ap.add_argument("--gold", default=str(config.GOLD_DIR))
    ap.add_argument("--run-name", default="model-selection")
    ap.add_argument("--tag", action="append", default=[], metavar="KEY=VALUE", help="extra MLflow run tag")
    ap.add_argument("--no-register", action="store_true",
                    help="log the model but skip the registry (e.g. label-sensitivity runs)")
    args = ap.parse_args()

    spark = get_spark("lbviral-train")
    mlflow.set_tracking_uri(SERVICES.mlflow_uri)
    # Under `mlflow run` the run already exists (MLFLOW_RUN_ID) in the experiment chosen with
    # --experiment-name; switching experiments here would make start_run() fail.
    if not os.environ.get("MLFLOW_RUN_ID"):
        mlflow.set_experiment(SERVICES.experiment)

    gold = spark.read.parquet(args.gold).where(F.col("labeled") == 1).cache()
    train, val, test, refit_extra, split_info = time_split(gold, args.val_weeks, args.test_weeks, args.embargo_weeks)
    if args.neg_frac < 1.0:
        # Same downsampling for every week the final model is fit on (val itself stays whole for selection).
        train = train.sampleBy(LABEL_COL, {0: args.neg_frac, 1: 1.0}, seed=SEED)
        refit_extra = refit_extra.sampleBy(LABEL_COL, {0: args.neg_frac, 1: 1.0}, seed=SEED)
    train_base = train.cache()
    train = add_weights(train_base)
    val, test = val.cache(), test.cache()

    with mlflow.start_run(run_name=args.run_name):
        extra_tags = dict(t.split("=", 1) for t in args.tag)
        mlflow.set_tags({
            "git_commit": git_commit(), "dump": config.DUMP_NAME, "gold": args.gold,
            "python_version": platform.python_version(), "pyspark_version": pyspark.__version__,
            "mlflow_version": mlflow.__version__,
            "spark_shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
            **extra_tags,
        })
        mlflow.log_params({
            **split_info,
            "split": "time-ordered (train < gap < val < gap < test weeks)",
            "val_weeks_n": args.val_weeks,
            "test_weeks_n": args.test_weeks,
            "seed": SEED,
            "quick": args.quick,
            "selection_metric": "val_auc_pr",
            "pos_weight_cap": POS_WEIGHT_CAP,
            "neg_frac": args.neg_frac,
            "label_growth_ratio": LABELS.growth_ratio,
            "label_min_future_listeners": LABELS.min_future_listeners,
            "label_min_listeners": LABELS.min_listeners,
            "label_horizon_weeks": LABELS.horizon_weeks,
            "features": ",".join(FEATURE_COLS),
        })
        mlflow.log_metrics({"rows_train": train.count(), "rows_val": val.count(), "rows_test": test.count()})

        # Naive baseline: rank by last week's growth. The model must beat this.
        base = metrics(test.withColumn("score", F.col("growth_1w")), prefix="baseline_test_")
        mlflow.log_metrics(base)

        best = None
        leaderboard = []  # one row per candidate, logged as an artifact of the parent run
        for name, est, params in candidate_grid(args.quick):
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_params({"model": name, **params})
                model = make_pipeline(est).fit(train)
                m = metrics(with_score(model.transform(val)), prefix="val_")
                mlflow.log_metrics(m)
                leaderboard.append({"model": name, **params, **m})
                print(f"{name} {params} val_auc_pr={m['val_auc_pr']:.4f}")
                if best is None or m["val_auc_pr"] > best[3]["val_auc_pr"]:
                    best = (name, est, params, m)

        name, est, params, val_m = best
        # Refit the winner on every week whose label ends before the test weeks (train, the
        # train->val gap and val; negatives downsampled by --neg-frac throughout),
        # then evaluate once on the held-out test weeks.
        final = make_pipeline(est).fit(add_weights(train_base.unionByName(refit_extra)))
        test_scored = with_score(final.transform(test))
        test_m = metrics(test_scored, prefix="test_")
        mlflow.log_params({"best_model": name, **{f"best_{k}": v for k, v in params.items()}})
        mlflow.log_metrics({**{f"best_{k}": v for k, v in val_m.items()}, **test_m})
        mlflow.log_metric("test_lift_over_baseline_auc_pr", test_m["test_auc_pr"] - base["baseline_test_auc_pr"])
        # AUC-PR of a random ranking equals the base rate, so this ratio is the "x times random" figure.
        if test_m["test_base_rate"] > 0:
            mlflow.log_metric("test_auc_pr_over_base_rate", test_m["test_auc_pr"] / test_m["test_base_rate"])

        with tempfile.TemporaryDirectory() as tmp:
            fi = feature_importance(final)
            Path(tmp, "feature_importance.json").write_text(json.dumps(fi, indent=2))
            mlflow.log_artifact(str(Path(tmp, "feature_importance.json")))
            Path(tmp, "candidates.json").write_text(json.dumps(leaderboard, indent=2, default=str))
            mlflow.log_artifact(str(Path(tmp, "candidates.json")))
        # The input example lets MLflow infer the model signature (13 feature columns in, class out)
        # and write serving_input_example.json for `mlflow models serve`.
        example = test.select(*FEATURE_COLS).limit(5).toPandas()
        info = mlflow.spark.log_model(final, artifact_path="model", input_example=example)
        print(json.dumps({"best": name, **test_m, **base}, indent=2, default=str))

    sample_problem = config.sample_isolation_problem((args.gold,))
    if args.no_register or sample_problem:
        why = "--no-register" if args.no_register else f"registry skipped: {sample_problem}"
        print(f"{why}: model logged at {info.model_uri}, registry untouched")
    else:
        register_if_better(info.model_uri, test_m["test_auc_pr"], tags={
            "best_model": name,
            "test_weeks": split_info["test_range"],
            "embargo_weeks": split_info["embargo_weeks_n"],
            "label_growth_ratio": LABELS.growth_ratio,
            "label_min_future_listeners": LABELS.min_future_listeners,
        })


if __name__ == "__main__":
    main()
