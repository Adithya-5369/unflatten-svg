import numpy as np
from scipy.stats import wilcoxon


def paired_report(a, b, name="", n_boot=5000, seed=0):
    """a = method, b = baseline (paired). Returns mean diff, 95% bootstrap CI, Wilcoxon p, win/tie/loss."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b)); a, b = a[ok], b[ok]
    d = a - b
    rng = np.random.default_rng(seed)
    boots = [rng.choice(d, len(d), replace=True).mean() for _ in range(n_boot)]
    try: p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    except ValueError: p = 1.0
    return {"metric": name, "n": int(len(d)), "mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff": float(d.mean()),
            "ci95": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))), "wilcoxon_p": float(p),
            "win": int((d > 1e-9).sum()), "tie": int((abs(d) <= 1e-9).sum()), "loss": int((d < -1e-9).sum())}
