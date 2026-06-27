"""GRPO diagnostic metrics logged per training step.

advantage_divergence_metric is a metric_fns callback for the tunix GRPOLearner.
For each group of rollouts it logs the advantage spread under every registered
estimator (grpo / rloo / drgrpo) plus the degenerate-group fraction, so a single
run shows how the estimators would weight the same rewards and how often a group
carries no learning signal.
"""
import numpy as np
from tunix.rl import function_registry

from config import NUM_GENERATIONS

_ESTIMATORS = ("grpo", "rloo", "drgrpo")


def advantage_divergence_metric(rewards, **kwargs):
    # A diagnostic must never abort a run: tunix calls metric_fns unguarded, so
    # any failure here degrades to no metric rather than killing training.
    try:
        r = np.asarray(rewards, dtype=np.float32)
        if r.size == 0 or r.size % NUM_GENERATIONS:
            return {}
        stds = r.reshape(-1, NUM_GENERATIONS).std(axis=-1)
        out = {
            "diag/degenerate_group_frac": (float(np.mean(stds < 1e-9)), np.mean),
            "diag/reward_std_mean": (float(stds.mean()), np.mean),
        }
        for name in _ESTIMATORS:
            estimator = function_registry.get_advantage_estimator(name)
            a = np.asarray(estimator(rewards=r, num_generations=NUM_GENERATIONS), dtype=np.float32)
            out[f"adv/{name}/std"] = (float(a.std()), np.mean)
            out[f"adv/{name}/absmean"] = (float(np.abs(a).mean()), np.mean)
        return out
    except Exception:
        return {}
