"""Paired statistics for comparing a method against a baseline on the same set of files."""

import numpy as np
from scipy.stats import wilcoxon


def paired_report(a, b, name="", n_boot=5000, seed=0) -> dict:
    """Compare paired per-file scores of a method (``a``) and a baseline (``b``).

    Pairs where either value is NaN are dropped. Returns a dict with the number of pairs, both means, the mean
    difference ``a - b``, its 95% bootstrap confidence interval, the Wilcoxon signed-rank p-value and the
    win / tie / loss counts (a difference within 1e-9 counts as a tie).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    valid = ~(np.isnan(a) | np.isnan(b))
    a, b = a[valid], b[valid]
    diff = a - b
    rng = np.random.default_rng(seed)
    boots = [rng.choice(diff, len(diff), replace=True).mean() for _ in range(n_boot)]
    try:
        p_value = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    except ValueError:
        p_value = 1.0
    return {
        "metric": name,
        "n": int(len(diff)),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": float(diff.mean()),
        "ci95": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
        "wilcoxon_p": float(p_value),
        "win": int((diff > 1e-9).sum()),
        "tie": int((abs(diff) <= 1e-9).sum()),
        "loss": int((diff < -1e-9).sum()),
    }
