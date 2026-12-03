"""Assemble deliverables/results/metrics.json from the MLflow dump, eval outputs and spike CSVs."""

import json
import sys
from pathlib import Path

import pandas as pd

res, scratch = Path(sys.argv[1]), Path(sys.argv[2])
ml = json.loads((scratch / "mlflow_dump.json").read_text())
gs = json.loads((scratch / "gold_stats.json").read_text())
fam = json.loads((scratch / "eval" / "family_metrics.json").read_text())
cases = json.loads((scratch / "eval" / "case_studies.json").read_text())
runs = ml["runs"]


def parent(name):
    return next((k, v) for k, v in runs.items() if v["name"] == name and v["parent"] is None)


def strip(m, prefix):
    return {k[len(prefix):]: v for k, v in m.items() if k.startswith(prefix)}


main_id, main = parent("model-selection")
children = [v for v in runs.values() if v["parent"] == main_id]
candidates = [{"model": c["params"]["model"], **{k: v for k, v in c["params"].items() if k != "model"},
               **strip(c["metrics"], "val_"), "run_id": rid}
              for rid, c in runs.items() if c["parent"] == main_id]
m = main["metrics"]
sens = {}
for ratio, name in (("2.0", "sensitivity-growth-2.0"), ("3.0", "model-selection"), ("5.0", "sensitivity-growth-5.0")):
    rid, r = parent(name)
    sens[ratio] = {"run_id": rid, "best_model": r["params"]["best_model"],
                   "positives_labelled": gs["grid"]["30"][ratio],
                   **{k: r["metrics"][k] for k in ("test_auc_pr", "test_auc_roc", "test_base_rate",
                                                   "test_precision_at_20", "test_precision_at_100",
                                                   "baseline_test_auc_pr", "baseline_test_auc_roc",
                                                   "best_val_auc_pr", "test_lift_over_baseline_auc_pr")},
                   "registered": ratio == "3.0"}
    sens[ratio]["auc_pr_over_base_rate"] = sens[ratio]["test_auc_pr"] / sens[ratio]["test_base_rate"]

wp = [w for w in gs["weekly"]]
spike_weeks = ["2026-07-13", "2026-07-20"]
others = pd.Series([w["positives"] for w in wp if w["week"] not in spike_weeks])
aud = pd.read_csv(res / "spike" / "spike_weekly_positive_audience.csv")
twins = pd.read_csv(res / "spike" / "spike_twin_keys.csv")
daily = pd.read_csv(res / "spike" / "daily_unmapped_share.csv")
d = daily.set_index("listen_date")["unmapped_share"]
plat = pd.read_csv(res / "spike" / "platform_weekly.csv")

out = {
    "data_scale": {
        "raw_parquet_files": 118, "raw_gb": 20, "window": "2026-05-16..2026-11-15",
        "bronze_rows": 254287619, "silver_rows_excl_replay": 235396135, "replay_rows": 18891484,
        "gold_rows_all": gs["rows_all"], "gold_rows_labelled": gs["rows_labelled"],
        "gold_tracks_all": gs["tracks_all"], "gold_tracks_labelled": gs["tracks_labelled"],
        "gold_weeks_all": 24, "gold_weeks_labelled": 22,
        "positives_labelled": gs["grid"]["30"]["3.0"],
        "positive_rate_labelled": gs["grid"]["30"]["3.0"] / gs["rows_labelled"],
        "active_users_per_week_range": [int(plat.active_users[1:].min()), int(plat.active_users.max())],
    },
    "label": {"growth_ratio": 3.0, "min_future_listeners": 30, "min_listeners": 5, "horizon_weeks": 2},
    # Runs before the embargo fix logged the ranges as train_weeks/val_weeks/test_weeks; later runs
    # log train_range/val_range/test_range (the *_weeks names are the CLI's integer params).
    "split": {f"{k}_weeks": main["params"].get(f"{k}_range", main["params"].get(f"{k}_weeks"))
              for k in ("train", "val", "test")} | {
        "embargo_weeks": int(main["params"].get("embargo_weeks_n", 0)),
        "rows_train_after_neg_downsample": m["rows_train"], "rows_val": m["rows_val"], "rows_test": m["rows_test"],
        "neg_frac": float(main["params"]["neg_frac"])},
    "candidates_val": candidates,
    "models_test": {k: strip(fam[k], "test_") | {"test_auc_pr": fam[k]["test_auc_pr"]}
                    for k in ("logreg", "random_forest", "gbt")},
    "models_test_note": "post-hoc: best val config of each family refit on train+val and scored on the test weeks "
                        "(deliverables/results/scripts/eval_models.py). Selection used val only.",
    "baseline": strip(m, "baseline_") | {"val_auc_pr": fam["baseline_val"]["baseline_val_auc_pr"],
                                         "val_auc_roc": fam["baseline_val"]["baseline_val_auc_roc"]},
    "champion": {
        "registered_model": "viral_track", "alias": "champion", "version": ml["champion"]["version"],
        "run_id": ml["champion"]["run_id"], "model_uri": ml["champion"]["source"],
        "best_model": main["params"]["best_model"],
        "best_params": {k[5:]: v for k, v in main["params"].items() if k.startswith("best_")},
        "train_seconds": round((main["end"] - main["start"]) / 1000),
        **{k: v for k, v in m.items() if k.startswith(("test_", "best_val_"))},
        "test_auc_pr_over_base_rate": m["test_auc_pr"] / m["test_base_rate"],
        "test_auc_pr_over_baseline": m["test_auc_pr"] / m["baseline_test_auc_pr"],
        "feature_importance": ml["fi"],
    },
    "replay_extended_eval": fam["replay_extended"],
    "topk_by_week_out_of_sample": cases["topk_by_week"],
    "threshold_grid": gs["grid"],
    "sensitivity": sens,
    "weekly_positives": wp,
    "spike": {
        "weeks": spike_weeks, "positives": {w["week"]: w["positives"] for w in wp if w["week"] in spike_weeks},
        "median_positives_other_weeks": float(others.median()), "mean_positives_other_weeks": float(others.mean()),
        "distinct_positive_tracks_in_spike_weeks": 399, "tracks_positive_in_both_weeks": 175,
        "peak_week_of_spike_positives": {"2026-07-20": 17, "2026-07-27": 358, "2026-08-03": 199},
        "spike_positive_audience_users": aud.set_index(aud.label_week.astype(str))["distinct_users"]
        .loc[spike_weeks].to_dict(),
        "median_positive_audience_users_other_weeks": float(
            aud[~aud.label_week.astype(str).isin(spike_weeks)]["distinct_users"].median()),
        "share_pairs_top10_users": aud.set_index(aud.label_week.astype(str))["share_pairs_top10_users"]
        .loc[spike_weeks].to_dict(),
        "unmapped_share_mean_0701_0727": float(d.loc["2026-07-01":"2026-07-27"].mean()),
        "unmapped_share_mean_0728_0831": float(d.loc["2026-07-28":"2026-08-31"].mean()),
        "unmapped_share_step_date": "2026-07-28",
        "spike_positives_with_same_name_twin_key": 201,
        "twin_analysis_weekly_listeners": twins.astype({"week": str}).to_dict("records"),
        "mbid_mapped_share_spike_positives": 0.653, "mbid_mapped_share_other_positives": 0.868,
        "new_track_share_spike_positives": 0.019, "new_track_share_other_positives": 0.118,
        "platform_weekly": plat.astype({"week": str}).to_dict("records"),
    },
    "case_studies": {k: cases[k] for k in ("hits", "false_positives", "biggest_virals")},
}
stream_path = res / "stream_observed.json"
if stream_path.exists():
    out["streaming"] = json.loads(stream_path.read_text())
(res / "metrics.json").write_text(json.dumps(out, indent=1, default=str))
print("wrote", res / "metrics.json")
