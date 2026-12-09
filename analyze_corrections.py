"""
Multiple-comparison correction and effect sizes for the contrasts reported in the paper.

Three families of contrasts, each corrected separately with Holm-Bonferroni:
  part1    (9)  D-A, C-B, D-B in sudden / gradual / recurring load drift   [whole-episode violation rate]
  part2    (18) PR-PF, RR-RF, PR-PO, RR-RO, PR-S, RR-S in the three capacity-drift regimes [post-drift violation rate, CUSUM]
  ablation (30) continuous window (5/15/30) minus CUSUM for PR and RR in all four capacity regimes (24),
                plus window-5 minus the step rule S for PR and RR in the three drift regimes (6)
                [post-drift violation rate; whole-episode rate in the no-drift control]

Reads results/main_results.csv, results/capacity_results.csv, results/continuous_ablation.csv
(produced by run_experiment.py, run_capacity_experiment.py, run_continuous_ablation.py)
and writes results/holm_effect_sizes.csv.

The family definitions are in run_families(), which review scripts re-use on other seeds.
"""
import os
import numpy as np
import pandas as pd
from stats_utils import paired_contrast, holm

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results")

P1_REGIMES = ["sudden", "gradual", "recurring"]
P2_DRIFT = ["cap_sudden", "cap_gradual", "cap_recurring"]
P2_ALL = ["cap_stationary"] + P2_DRIFT
P1_CONTRASTS = [("D-A", "D", "A"), ("C-B", "C", "B"), ("D-B", "D", "B")]
P2_CONTRASTS = [("PR-PF", "PR", "PF"), ("RR-RF", "RR", "RF"), ("PR-PO", "PR", "PO"),
                ("RR-RO", "RR", "RO"), ("PR-S", "PR", "S"), ("RR-S", "RR", "S")]


def _vals(df, regime, arm, metric, extra=None):
    d = df[(df.regime == regime) & (df.arm == arm)]
    if extra is not None:
        for k, v in extra.items():
            d = d[d[k] == v]
    return d.sort_values("seed")[metric].values


def _finish(rows, family):
    out = pd.DataFrame(rows)
    out["family"] = family
    out["p_holm"] = holm(out["p"].values)
    out["significant_holm"] = out["p_holm"] < 0.05
    return out


def run_families(main, cap, abl):
    """main: Part 1 results; cap: capacity results with 'detector'; abl: ablation results with 'mode'."""
    m1 = main[main.reactive_mode == "step"] if "reactive_mode" in main else main
    r1 = []
    for regime in P1_REGIMES:
        for name, a, b in P1_CONTRASTS:
            c = paired_contrast(_vals(m1, regime, a, "slo_violation_rate"), _vals(m1, regime, b, "slo_violation_rate"))
            r1.append({"regime": regime, "contrast": name, "metric": "slo_violation_rate", **c})
    fam1 = _finish(r1, "part1")

    def cap_vals(regime, arm):
        extra = {"detector": "cusum"} if arm in ("RR", "PR") else None
        return _vals(cap, regime, arm, "post_drift_violation_rate", extra)

    r2 = []
    for regime in P2_DRIFT:
        for name, a, b in P2_CONTRASTS:
            c = paired_contrast(cap_vals(regime, a), cap_vals(regime, b))
            r2.append({"regime": regime, "contrast": name, "metric": "post_drift_violation_rate", **c})
    fam2 = _finish(r2, "part2")

    r3 = []
    for regime in P2_ALL:
        metric = "slo_violation_rate" if regime == "cap_stationary" else "post_drift_violation_rate"
        for arm in ["PR", "RR"]:
            for w in ["cont5", "cont15", "cont30"]:
                a = _vals(abl, regime, arm, metric, {"mode": w})
                b = _vals(abl, regime, arm, metric, {"mode": "cusum"})
                r3.append({"regime": regime, "contrast": f"{arm}[{w}]-{arm}[cusum]", "metric": metric,
                           **paired_contrast(a, b)})
    for regime in P2_DRIFT:
        for arm in ["PR", "RR"]:
            a = _vals(abl, regime, arm, "post_drift_violation_rate", {"mode": "cont5"})
            b = _vals(abl, regime, "S", "post_drift_violation_rate", {"mode": "none"})
            r3.append({"regime": regime, "contrast": f"{arm}[cont5]-S", "metric": "post_drift_violation_rate",
                       **paired_contrast(a, b)})
    fam3 = _finish(r3, "ablation")
    out = pd.concat([fam1, fam2, fam3], ignore_index=True)
    cols = ["family", "regime", "contrast", "metric", "mean_diff", "ci_lo", "ci_hi", "dz", "p", "p_holm", "significant_holm"]
    return out[cols].rename(columns={"p": "p_raw"})


def main():
    main_df = pd.read_csv(os.path.join(RES, "main_results.csv"))
    cap = pd.read_csv(os.path.join(RES, "capacity_results.csv"))
    abl = pd.read_csv(os.path.join(RES, "continuous_ablation.csv"))
    out = run_families(main_df, cap, abl)
    out.round(6).to_csv(os.path.join(RES, "holm_effect_sizes.csv"), index=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
    print(out.round(4).to_string(index=False))
    print("\ncontrasts per family:", out.groupby("family").size().to_dict(), "total", len(out))


if __name__ == "__main__":
    main()
