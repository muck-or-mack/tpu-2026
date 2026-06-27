"""Plot the I.3 over-training comparison: eval mean reward, reference KL and
completion length vs GRPO step for the baseline and the team's variants, from the full W&B history
CSVs (tpu_logs/wandb/*__history_full.csv). Saves a vector PDF + PNG + the raw
plotted points to analysis/figs/. Run from MAS_Coursework:
    .venv/bin/python analysis/plot_i3_curves.py
"""
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "analysis/figs"
os.makedirs(OUT, exist_ok=True)

# run name prefix -> (legend label, colour)
RUNS = [
    ("baseline-5h-final",             "baseline (K=2)",          "tab:red"),
    ("improvement-1-5h-final",        "improvement-1 (LR 1e-6)", "tab:orange"),
    ("improvement-2-5h-final",        "improvement-2 (LR 1e-6)", "tab:olive"),
    ("improvement-3-5h-final",        "improvement-3 (LR 5e-7)", "tab:green"),
    ("metamath-gsm8k-level-5h-final", "metamath (+ data)",       "tab:blue"),
    ("iterations-5h-final",           "iterations (mu=2)",       "tab:purple"),
]


def series(run, col):
    files = glob.glob(f"tpu_logs/wandb/{run}*__history_full.csv")
    if not files:
        return [], []
    xs, ys = [], []
    for r in csv.DictReader(open(files[0])):
        step, val = r.get("_step"), r.get(col)
        if step and val not in (None, "", "NaN"):
            try:
                xs.append(int(float(step)))
                ys.append(float(val))
            except ValueError:
                pass
    return xs, ys


fig, (ax_r, ax_k, ax_l) = plt.subplots(3, 1, figsize=(7, 7.6), sharex=True)
for run, label, colour in RUNS:
    xr, yr = series(run, "rewards/eval/score/mean")
    if xr:
        ax_r.plot(xr, yr, color=colour, lw=1.2, label=label)
    xk, yk = series(run, "actor/eval/kl")
    if xk:
        ax_k.plot(xk, yk, color=colour, lw=1.2, label=label)
    xl, yl = series(run, "completions/eval/mean_length")
    if xl:
        ax_l.plot(xl, yl, color=colour, lw=1.2, label=label)

ax_r.axhline(0, color="grey", lw=0.5)
ax_r.set_ylabel("eval mean reward")
ax_k.set_ylabel(r"$\mathrm{KL}(\pi_\theta \,\|\, \pi_{\mathrm{ref}})$")
ax_l.set_ylabel("eval completion length")
ax_l.set_xlabel("GRPO step")
ax_r.set_title("baseline vs variants: eval reward, reference KL and completion length")
ax_k.legend(fontsize=7, ncol=2, loc="upper left")
ax_k.set_xlim(0, 15500)  # zoom: improvements end by ~14.8k; baseline/iterations tails omitted
# symlog: iterations' KL ~14-18 would otherwise squash the stable (0.2) vs over-train (1.5-2.3) band
ax_k.set_yscale("symlog", linthresh=0.5)
for ax in (ax_r, ax_k, ax_l):
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUT}/i3_curves.pdf")
fig.savefig(f"{OUT}/i3_curves.png", dpi=120)
print(f"wrote {OUT}/i3_curves.pdf (+png)")
