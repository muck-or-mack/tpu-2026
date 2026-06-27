"""Read-only pull of the team's W&B runs for local analysis.

Reads WANDB_API_KEY from the environment (never written anywhere). For every run
in the project it pulls config, summary, the run metadata (git commit and launch
command, from wandb-metadata.json), the downsampled history (fast, ~5000 rows)
and the FULL
un-downsampled history (run.scan_history, the true per-step trajectories), writes
them under tpu_logs/wandb/, plus a human-readable SUMMARY.txt. Run from
MAS_Coursework with the key set in your own environment:
    .venv/bin/python analysis/wandb_pull.py
Uses only wandb.Api() reads; it cannot modify the runs or the project.

The full-history pull pages through the API and can take a few minutes across all
runs. Narrow FULL_HISTORY_PATTERNS to a few run-name substrings if that is too
slow.
"""
import json
import os
import re

import pandas as pd
import wandb

ENTITY = "tjh200-university-of-cambridge"
PROJECT = "tunix"
OUT = "tpu_logs/wandb"
os.makedirs(OUT, exist_ok=True)

HEADLINE_PATTERNS = ("check_answer", "score/mean", "/kl", "mean_length", "format_exactly")
# Run-name substrings selecting which runs get a full un-downsampled history.
# Empty tuple = every run; narrow it (e.g. ("baseline-5h", "rloo")) to go faster.
FULL_HISTORY_PATTERNS = ()


def safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def headline(summary):
    out = {}
    for k, v in summary.items():
        if any(p in k for p in HEADLINE_PATTERNS) and isinstance(v, (int, float)):
            out[k] = v
    return out


def wants_full(name):
    return not FULL_HISTORY_PATTERNS or any(p in name for p in FULL_HISTORY_PATTERNS)


api = wandb.Api()
runs = list(api.runs(f"{ENTITY}/{PROJECT}"))
lines = [f"{len(runs)} runs in {ENTITY}/{PROJECT}", ""]

for r in runs:
    base = f"{OUT}/{safe(r.name)}__{r.id}"
    cfg = {k: v for k, v in r.config.items()}
    summ = {k: v for k, v in r.summary.items() if not k.startswith("_") or k in ("_step", "_runtime")}
    try:
        meta = r.metadata or {}  # parsed wandb-metadata.json: git, args, program, host
    except Exception:  # noqa: BLE001 - some runs have no metadata
        meta = {}
    git = (meta.get("git") or {}) if isinstance(meta, dict) else {}
    commit = git.get("commit")  # git SHA the run was launched at
    json.dump(cfg, open(f"{base}__config.json", "w"), indent=2, default=str)
    json.dump(summ, open(f"{base}__summary.json", "w"), indent=2, default=str)
    json.dump(meta, open(f"{base}__metadata.json", "w"), indent=2, default=str)

    nrows = 0
    try:
        hist = r.history(samples=5000)
        if hist is not None and len(hist):
            hist.to_csv(f"{base}__history.csv", index=False)
            nrows = len(hist)
    except Exception as e:  # noqa: BLE001 - report and continue
        lines.append(f"  ({r.name}: history pull failed: {e})")

    full_rows = 0
    if wants_full(r.name):
        try:
            full = pd.DataFrame(list(r.scan_history()))
            if len(full):
                full.to_csv(f"{base}__history_full.csv", index=False)
                full_rows = len(full)
        except Exception as e:  # noqa: BLE001 - report and continue
            lines.append(f"  ({r.name}: full-history pull failed: {e})")

    print(f"pulled {r.name} [{r.state}] commit={commit} downsampled={nrows} full={full_rows}")
    step = summ.get("_step")
    runtime = summ.get("_runtime")
    est = cfg.get("advantage_estimator") or cfg.get("ADVANTAGE_ESTIMATOR") or "?"
    lines.append(f"- {r.name}  [{r.state}]  id={r.id}  commit={commit}")
    lines.append(f"    created={r.created_at}  final_step={step}  runtime_s={runtime}  "
                 f"advantage_estimator={est}  history_rows={nrows}  full_rows={full_rows}")
    hl = headline(summ)
    if hl:
        lines.append("    final: " + ", ".join(f"{k}={v:.4g}" for k, v in sorted(hl.items())))

open(f"{OUT}/SUMMARY.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"\nWrote per-run config/summary/history(+full) + SUMMARY.txt to {OUT}/")
