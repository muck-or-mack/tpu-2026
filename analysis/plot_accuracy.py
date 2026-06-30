"""Best vs final checkpoint accuracy per run, from the eval JSONs in
tpu-2026/results. Visualises the over-training story: several runs collapse to
0% by the final checkpoint, so best-checkpoint selection is essential, not
cosmetic. Saves vector PDF + PNG + the plotted points as CSV to analysis/figs/.
Run from MAS_Coursework: .venv/bin/python analysis/plot_accuracy.py
"""
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "analysis/figs"
os.makedirs(OUT, exist_ok=True)


def load(substr):
    fs = glob.glob(f"tpu-2026/results/**/*{substr}*.json", recursive=True)
    if not fs:
        raise FileNotFoundError(substr)
    d = json.load(open(sorted(fs)[0]))
    ci = d.get("confidence_intervals", {}).get("accuracy", {})
    return d["accuracy"], ci.get("lower"), ci.get("upper")


base_acc, _, _ = load("true-baseline")

# top to bottom, ordered by best-checkpoint accuracy
RUNS = [
    ("improvement-2",  "improvement-2-5h-best",          "improvement-2-5h_step-11685"),
    ("improvement-1",  "improvement-1-5h-best",          "improvement-1-5h_step-14842"),
    ("metamath",       "metamath-gsm8k-level-5h-best",   "metamath-gsm8k-level-5h_step-9965"),
    ("improvement-3",  "improvement-3-5h-rerun-2-best",  "improvement-3-5h-rerun-2_step-10844"),
    ("iterations",     "iterations-5h-rerun-2-best",     "iterations-5h-rerun-2_step-26416"),
    ("baseline",       "baseline-5h-best",               "baseline-5h_step-39478"),
]

ys = list(range(len(RUNS)))[::-1]
fig, ax = plt.subplots(figsize=(6.4, 3.3))
rows = []
for y, (label, best_sub, final_sub) in zip(ys, RUNS):
    b, blo, bhi = load(best_sub)
    f, _, _ = load(final_sub)
    rows.append((label, b, blo, bhi, f))
    ax.plot([f, b], [y, y], color="0.65", lw=1.5, zorder=1)
    ax.scatter([f], [y], facecolor="white", edgecolor="tab:red", linewidth=1.5,
               s=60, zorder=3, label="final checkpoint" if y == ys[0] else None)
    ax.errorbar([b], [y], xerr=[[b - blo], [bhi - b]], fmt="o", color="tab:green",
                ms=7, capsize=3, zorder=3,
                label="best checkpoint [95% CI]" if y == ys[0] else None)

ax.axvline(base_acc, color="0.3", ls="--", lw=1)
ax.text(base_acc + 0.4, ys[0] + 0.45, f"base {base_acc:.1f}%", fontsize=8, color="0.3")
ax.set_yticks(ys)
ax.set_yticklabels([r[0] for r in rows])
ax.set_ylim(-0.6, len(RUNS) - 0.2)
ax.set_xlabel("GSM8K accuracy (%)")
ax.set_xlim(-2, 63)
ax.set_title("best vs final checkpoint accuracy")
ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUT}/accuracy_best_vs_final.pdf")
fig.savefig(f"{OUT}/accuracy_best_vs_final.png", dpi=150)

with open(f"{OUT}/accuracy_best_vs_final.csv", "w", newline="") as fcsv:
    w = csv.writer(fcsv)
    w.writerow(["run", "best_acc", "best_ci_lo", "best_ci_hi", "final_acc"])
    for r in rows:
        w.writerow(r)

print("wrote", f"{OUT}/accuracy_best_vs_final.pdf (+png, +csv)")
