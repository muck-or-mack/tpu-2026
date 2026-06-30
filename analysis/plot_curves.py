"""Plot baseline-collapse and control-stability curves from the TPU TensorBoard logs.

Reads event files under tpu_logs/grpo/<run>, writes vector PDF + PNG figures and
the underlying series as CSV to analysis/figs/. Run: ../.venv/bin/python plot_curves.py
"""
import csv
import os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt

LOG = "tpu_logs/grpo"
OUT = "analysis/figs"
os.makedirs(OUT, exist_ok=True)

# Reward-profile tag names differ between the legacy baseline and the improvements.
TAGS = {
    "baseline-5h": {"len": "completions/train/mean_length", "rew": "rewards/train/score/mean",
                    "kl": "actor/train/kl", "evalck": "rewards/eval/check_answer_legacy"},
    "improvement-2": {"len": "completions/train/mean_length", "rew": "rewards/train/score/mean",
                      "kl": "actor/train/kl", "evalck": "rewards/eval/check_answer"},
}


def load(run):
    ea = EventAccumulator(f"{LOG}/{run}", size_guidance={"scalars": 0})
    ea.Reload()
    out = {}
    for key, tag in TAGS[run].items():
        s = ea.Scalars(tag)
        out[key] = ([x.step for x in s], [x.value for x in s])
    return out


def save_csv(name, columns):
    keys = list(columns)
    n = max(len(columns[k][0]) for k in keys)
    with open(f"{OUT}/{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([c for k in keys for c in (f"{k}_step", f"{k}_val")])
        for i in range(n):
            row = []
            for k in keys:
                st, vl = columns[k]
                row += [st[i] if i < len(st) else "", vl[i] if i < len(vl) else ""]
            w.writerow(row)


def savefig(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


b = load("baseline-5h")
i2 = load("improvement-2")

# Figure 1: the baseline collapse — completion length and eval reward crash together.
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(*b["len"], color="tab:blue", lw=1)
ax.set_xlim(0, 3500)
ax.set_xlabel("training step")
ax.set_ylabel("mean completion length (tokens)", color="tab:blue")
ax.tick_params(axis="y", labelcolor="tab:blue")
ax.axvline(512, color="grey", ls=":", lw=1)
ax.axvline(800, color="red", ls=":", lw=1)
ax.text(520, ax.get_ylim()[1] * 0.9, "best (512)", fontsize=8)
ax.text(810, ax.get_ylim()[1] * 0.75, "collapse (~800)", color="red", fontsize=8)
ax2 = ax.twinx()
ax2.plot(*b["evalck"], color="tab:green", lw=1)
ax2.set_ylabel("eval check_answer reward", color="tab:green")
ax2.tick_params(axis="y", labelcolor="tab:green")
ax.set_title("baseline: collapse to empty outputs (flat to step 39,478)")
savefig(fig, "baseline_collapse")
save_csv("baseline_collapse", {"len": b["len"], "evalck": b["evalck"]})

# Figure 2: I.1-style mean reward + KL over training for the baseline run.
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(*b["rew"], color="tab:blue", lw=1, label="mean reward")
ax.set_xlim(0, 3500)
ax.set_xlabel("training step")
ax.set_ylabel("mean reward", color="tab:blue")
ax.tick_params(axis="y", labelcolor="tab:blue")
ax2 = ax.twinx()
ax2.plot(*b["kl"], color="tab:orange", lw=1)
ax2.set_ylabel("KL(policy || ref)", color="tab:orange")
ax2.tick_params(axis="y", labelcolor="tab:orange")
ax.set_title("baseline: mean reward and KL over training")
savefig(fig, "baseline_reward_kl")
save_csv("baseline_reward_kl", {"rew": b["rew"], "kl": b["kl"]})

# Figure 3: stability contrast — completion length, baseline vs improvement-2.
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(*b["len"], color="tab:red", lw=1, label="baseline (collapses)")
ax.plot(*i2["len"], color="tab:green", lw=1, label="improvement-2 (stable)")
ax.set_xlim(0, 2700)
ax.set_xlabel("training step")
ax.set_ylabel("mean completion length (tokens)")
ax.set_title("baseline vs improvement-2: completion length")
ax.legend(fontsize=8)
savefig(fig, "length_baseline_vs_imp2")
save_csv("length_baseline_vs_imp2", {"baseline_len": b["len"], "imp2_len": i2["len"]})

# Figure (I.1, recommended): baseline completion length + reference KL together,
# the direct collapse mechanism (length -> 0; KL spikes then reads 0 as an artefact).
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(*b["len"], color="tab:blue", lw=1)
ax.set_xlim(0, 2000)
ax.set_xlabel("training step")
ax.set_ylabel("mean completion length (tokens)", color="tab:blue")
ax.tick_params(axis="y", labelcolor="tab:blue")
ax.axvline(512, color="grey", ls=":", lw=1)
ax.text(525, ax.get_ylim()[1] * 0.9, "best (512)", fontsize=8)
ax2 = ax.twinx()
ax2.plot(*b["kl"], color="tab:orange", lw=1)
ax2.set_ylabel("KL(policy || ref)", color="tab:orange")
ax2.tick_params(axis="y", labelcolor="tab:orange")
ax.set_title("baseline: completion length and KL (collapse to empty, flat to 39,478)")
savefig(fig, "baseline_len_kl")
save_csv("baseline_len_kl", {"len": b["len"], "kl": b["kl"]})

print("wrote:", ", ".join(sorted(os.listdir(OUT))))
