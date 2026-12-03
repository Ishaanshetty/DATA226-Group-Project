"""Build report/deck figures from metrics.json and the eval outputs.

    .venv/bin/python deliverables/results/scripts/make_figures.py RESULTS_DIR EVAL_DIR
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

res, ev = Path(sys.argv[1]), Path(sys.argv[2])
fig_dir = res / "figures"
fig_dir.mkdir(exist_ok=True)
M = json.loads((res / "metrics.json").read_text())

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
GRAY, INK, MUTED = "#8a8984", "#0b0b0b", "#52514e"
FAM = {"logreg": ("Logistic regression", AQUA), "random_forest": ("Random forest", BLUE), "gbt": ("GBT", VIOLET)}
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.labelsize": 13,
    "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ecebe6",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def save(fig, name):
    fig.savefig(fig_dir / name)
    plt.close(fig)
    print("wrote", fig_dir / name)


# 1. PR curves on the test weeks
fs = pd.read_parquet(ev / "family_test_scores.parquet")
y = fs["viral"].to_numpy()
fig, ax = plt.subplots(figsize=(8, 5.5))
for key, (label, color) in FAM.items():
    p, r, _ = precision_recall_curve(y, fs[f"score_{key}"])
    p, r = p[:-1], r[:-1]  # drop sklearn's artificial (recall 0, precision 1) endpoint
    ap = M["models_test"][key]["test_auc_pr"]
    ax.plot(r, p, color=color, lw=2, label=f"{label}  (AUC-PR {ap:.4f})")
p, r, _ = precision_recall_curve(y, fs["growth_1w"])
p, r = p[:-1], r[:-1]
ax.plot(r, p, color=ORANGE, lw=2, ls="--", label=f"Baseline: growth_1w  (AUC-PR {M['baseline']['test_auc_pr']:.4f})")
ax.axhline(y.mean(), color=GRAY, lw=1.2, ls=":", label=f"Random (base rate {y.mean():.5f})")
ax.set_yscale("log")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision (log scale)")
ax.set_title(f"Precision-recall on held-out test weeks ({M['split']['test_weeks']})")
ax.legend(loc="upper right", fontsize=11)
save(fig, "pr_curves_test.png")

# 2. metrics bar chart, model families vs baseline
names = ["Baseline\ngrowth_1w"] + [FAM[k][0].replace(" ", "\n", 1) for k in FAM]
vals = [M["baseline"]["test_auc_pr"]] + [M["models_test"][k]["test_auc_pr"] for k in FAM]
colors = [ORANGE] + [FAM[k][1] for k in FAM]
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(names, vals, color=colors, width=0.6)
ax.axhline(M["baseline"]["test_base_rate"], color=GRAY, ls=":", lw=1.2)
ax.text(-0.45, M["baseline"]["test_base_rate"] * 0.75, "random", color=MUTED, va="top", ha="left", fontsize=11)
for b, v in zip(bars, vals, strict=False):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}\n({v / M['baseline']['test_base_rate']:.1f}x random)",
            ha="center", va="bottom", fontsize=11, color=INK)
ax.set_ylabel("Test AUC-PR")
ax.set_ylim(0, max(vals) * 1.3)
ax.set_title("Test AUC-PR: model families vs naive baseline")
save(fig, "metrics_bar_test.png")

# 3. feature importance (champion RF)
fi = M["champion"]["feature_importance"]
items = sorted(fi.items(), key=lambda kv: kv[1])
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh([k for k, _ in items], [v for _, v in items], color=BLUE, height=0.6)
for i, (_, v) in enumerate(items):
    ax.text(v, i, f" {v:.3f}", va="center", fontsize=11, color=INK)
ax.set_xlabel("Random-forest feature importance")
ax.set_title("What the champion model uses")
ax.grid(axis="y", visible=False)
save(fig, "feature_importance.png")

# 4. weekly positives over time (spike)
wk = pd.DataFrame(M["weekly_positives"])
wk["week"] = pd.to_datetime(wk["week"])
fig, ax = plt.subplots(figsize=(10, 5))
spike = wk["week"].dt.strftime("%Y-%m-%d").isin(M["spike"]["weeks"])
ax.bar(wk["week"], wk["positives"], width=5, color=np.where(spike, ORANGE, BLUE))
ax.axhline(M["spike"]["median_positives_other_weeks"], color=GRAY, ls=":", lw=1.2)
ax.text(pd.Timestamp("2026-08-24"), 200,
        f"median of other weeks: {M['spike']['median_positives_other_weeks']:.0f}", color=MUTED, fontsize=11)
for _, row in wk[spike].iterrows():
    ax.text(row["week"], row["positives"] + 4, f"{row['positives']}", ha="center", fontsize=11, color=INK)
for lbl, start in (("val", M["split"]["val_weeks"][:10]), ("test", M["split"]["test_weeks"][:10])):
    ax.axvline(pd.Timestamp(start) - pd.Timedelta(days=3.5), color=MUTED, lw=1, ls="--")
    ax.text(pd.Timestamp(start), ax.get_ylim()[1] * 0.95, lbl, color=MUTED, fontsize=11)
ax.set_ylabel("Viral track-weeks (label 3x / 30)")
ax.set_title("Weekly positives: the 07-13 / 07-20 spike")
save(fig, "weekly_positives.png")

# 5. threshold sensitivity
s = M["threshold_grid"]
ratios = ["2.0", "3.0", "5.0"]
fig, ax = plt.subplots(figsize=(8, 5))
xs = np.arange(len(ratios))
for i, (mf, color) in enumerate((("20", AQUA), ("30", BLUE), ("50", VIOLET))):
    v = [s[mf][r] for r in ratios]
    b = ax.bar(xs + (i - 1) * 0.26, v, width=0.24, color=color, label=f">= {mf} future listeners")
    for bb, vv in zip(b, v, strict=False):
        ax.text(bb.get_x() + bb.get_width() / 2, vv, f"{vv:,}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(xs, [f">= {r[0]}x growth" for r in ratios])
ax.set_yscale("log")
ax.set_ylabel("Positives in labelled gold (log)")
ax.set_title("Label threshold sensitivity")
ax.legend(fontsize=11)
save(fig, "threshold_sensitivity_counts.png")

sens = M["sensitivity"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
r_ = [k for k in ("2.0", "3.0", "5.0") if k in sens]
axs[0].bar(r_, [sens[k]["test_auc_pr"] for k in r_], color=BLUE, width=0.5, label="model")
axs[0].bar(r_, [sens[k]["baseline_test_auc_pr"] for k in r_], color=ORANGE, width=0.25, label="baseline")
axs[0].set_title("Test AUC-PR by growth ratio")
axs[0].legend(fontsize=11)
axs[1].bar(r_, [sens[k]["test_auc_pr"] / sens[k]["test_base_rate"] for k in r_], color=BLUE, width=0.5)
axs[1].set_title("AUC-PR / base rate (lift over random)")
for a in axs:
    a.set_xlabel("growth ratio (min future listeners 30)")
save(fig, "threshold_sensitivity_models.png")

# 6. case-study trajectories
cs = json.loads((res / "case_trajectories.json").read_text())
for i, c in enumerate(cs):
    fw = pd.Timestamp(c["flag_week"])
    grid = pd.DataFrame({"week": pd.date_range(fw - pd.Timedelta(weeks=6), fw + pd.Timedelta(weeks=3), freq="7D")})
    t = pd.DataFrame(c["history"])
    t["week"] = pd.to_datetime(t["week"])
    t = grid.merge(t, on="week", how="left").fillna({"listeners": 0})
    t = t[t.week <= pd.Timestamp("2026-11-09")]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(t["week"], t["listeners"], color=BLUE, lw=2, marker="o", ms=6)
    ax.axvline(fw, color=ORANGE, lw=1.5, ls="--")
    ax.annotate(f"flagged week {c['flag_week']}\nscore {c['score']:.2f} (rank {c['rank']} of {c['n_week']:,})",
                xy=(fw, t.loc[t.week == fw, "listeners"].max()), xytext=(10, 30), textcoords="offset points",
                fontsize=11, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.axvspan(fw + pd.Timedelta(days=3.5), fw + pd.Timedelta(days=17.5), color=ORANGE, alpha=0.08)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.2)
    ax.text(fw + pd.Timedelta(days=10.5), ax.get_ylim()[1] * 0.98, "label horizon\n(t+1, t+2)", ha="center",
            va="top", fontsize=10, color=MUTED)
    ax.axhline(30, color=GRAY, ls=":", lw=1)
    ax.set_xticks(t["week"], t["week"].dt.strftime("%m-%d"))
    kind = "Hit" if c["kind"] == "hit" else "False positive"
    ax.set_xlabel(f"{kind}: future peak {c['fp']} listeners vs {c['listeners']} in flagged week (dotted: 30)")
    ax.set_ylabel("Weekly unique listeners")
    ax.set_title(f"{c['artist_name']} - {c['recording_name']}"[:70])
    save(fig, f"case_study_{i + 1}.png")
