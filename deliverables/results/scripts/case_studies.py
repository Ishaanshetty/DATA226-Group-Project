"""Case studies from the champion's out-of-sample scores (test weeks + replay-extended weeks).

    .venv/bin/python deliverables/results/scripts/case_studies.py RESULTS_DIR EVAL_DIR
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

res, ev = Path(sys.argv[1]), Path(sys.argv[2])
root = Path(__file__).resolve().parents[3]
s = pd.read_parquet(ev / "scored_all.parquet")
s["week"] = pd.to_datetime(s["week"]).dt.strftime("%Y-%m-%d")
tracks = ds.dataset(root / "data/gold/tracks", format="parquet").to_table(
    columns=["track_key", "recording_name", "artist_name"]).to_pandas()
oos_weeks = ["2026-10-05", "2026-10-12", "2026-10-19", "2026-10-26"]  # test + replay-extended
s = s[s.week.isin(oos_weeks)].copy()
s["y"] = s["viral"].where(s["labeled"] == 1, s["viral_ext"])
s["fp"] = s["future_peak_listeners"].where(s["labeled"] == 1, s["fp_ext"])
s["rank"] = s.groupby("week")["score"].rank(ascending=False, method="first").astype(int)
s["n_week"] = s.groupby("week")["score"].transform("size")
s["pct"] = s["rank"] / s["n_week"]
s = s.merge(tracks, on="track_key", how="left")
cols = ["week", "artist_name", "recording_name", "track_key", "score", "rank", "n_week", "listeners", "listeners_lag1",
        "growth_1w", "track_age_weeks", "fp", "y"]

# per-week top-k recall / precision, for context
summary = []
for w, d in s.groupby("week"):
    pos = d["y"].sum()
    row = {"week": w, "rows": len(d), "positives": int(pos)}
    for k in (20, 100, 500, 1000, 5000):
        top = d.nsmallest(k, "rank")
        row[f"prec@{k}"] = round(top["y"].mean(), 5)
        row[f"recall@{k}"] = round(top["y"].sum() / pos, 4) if pos else None
    summary.append(row)
summary = pd.DataFrame(summary)
print(summary.to_string())

hits = s[s.y == 1].nsmallest(12, "rank")[cols]
fps = s[s.y == 0].nsmallest(10, "rank")[cols]
misses = s[s.y == 1].nlargest(8, "fp")[cols]  # the biggest virals, wherever the model ranked them
pd.set_option("display.width", 250)
print("HITS\n", hits.to_string())
print("FALSE POSITIVES\n", fps.to_string())
print("BIG VIRALS (miss check)\n", misses.to_string())

# trajectories for the top 2 hits and the top false positive
wl = pd.read_parquet(ev / "weekly_listeners.parquet")
wl["week"] = pd.to_datetime(wl["week"]).dt.strftime("%Y-%m-%d")
traj = []
picks = pd.concat([hits.head(1), hits[hits.track_age_weeks >= 3].head(2), fps.head(1)])
for _, c in picks.iterrows():
    h = wl[wl.track_key == c.track_key].sort_values("week")[["week", "listeners"]]
    traj.append({**{k: (v.item() if hasattr(v, "item") else v) for k, v in c.items()}, "flag_week": c.week,
                 "kind": "hit" if c.y == 1 else "false_positive", "history": h.to_dict("records")})
(res / "case_trajectories.json").write_text(json.dumps(traj, indent=1, default=str))
out = {"topk_by_week": summary.to_dict("records"), "hits": hits.to_dict("records"),
       "false_positives": fps.to_dict("records"), "biggest_virals": misses.to_dict("records")}
(ev / "case_studies.json").write_text(json.dumps(out, indent=1, default=str))
