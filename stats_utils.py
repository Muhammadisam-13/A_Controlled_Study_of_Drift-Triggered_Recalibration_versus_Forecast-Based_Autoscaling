"""
Shared statistics helpers: paired contrasts, bootstrap CI, Wilcoxon p, paired effect size, Holm correction.

Conventions (these match the paper's "Protocol and Statistics" subsection):
  * paired by seed (all arms share load trace and noise within a seed);
  * Wilcoxon signed-rank test after rounding paired differences to 1e-10, so that float noise
    cannot break ties (violation rates are multiples of 1/60); p = 1 if every difference is zero;
  * 95% percentile bootstrap CI of the mean paired difference, 2000 resamples, fixed seed;
  * d_z = mean(diff) / sd(diff, ddof=1)  (0 if the differences have no spread);
  * Holm-Bonferroni correction within a stated family of contrasts.
"""
import numpy as np
from scipy.stats import wilcoxon

N_BOOT = 2000


def paired_contrast(a, b, boot_seed=12345):
    """a, b: arrays aligned by seed. Returns dict with mean_diff, ci_lo, ci_hi, p, dz (a minus b)."""
    diff = np.round(np.asarray(a, float) - np.asarray(b, float), 10)
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 1.0 if np.all(diff == 0) else float(wilcoxon(diff).pvalue)
    sd = diff.std(ddof=1)
    dz = float(diff.mean() / sd) if sd > 0 else 0.0
    return {"mean_diff": float(diff.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "p": p, "dz": dz}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
