"""
Review-stage experiments (everything the first review round asked for that needed new runs).

  1. HELD-OUT SEEDS   seeds 100-129 (never used for tuning or for any reported table): Part 1, Part 2 and the
                      ablation are re-run with the unchanged configuration, and the three Holm families of
                      analyze_corrections.py are recomputed on them. Compared against the seeds 0-29 results.
  2. SWEEPS           (seeds 0-29, so the baseline value reproduces the paper's tables)
        capacity-drop size m_after      0.40 / 0.55 / 0.70 / 0.85
        sizing threshold                0.4 / 0.5 / 0.6 of the SLO   (the "50%-of-SLO" rule)
        CUSUM threshold h               4 / 6 / 8                     (incl. the no-drift control: false alarms)
        triggered re-fit window         8 / 15 / 25 observations      (incl. the no-drift control)
        replica-scaling exponent gamma  0.70 / 0.85 / 1.00 / 1.15     (latency-model misspecification, Part 1 and 2)
  3. UTILISATION-BASED HPA (arm H)  scales on measured utilisation; target 0.7 / 1.0 / 1.4 x the model-based
                      target, with and without 15% multiplicative measurement noise.

Outputs in results/:
  review_heldout_summary.csv, review_heldout_contrasts.csv, review_heldout_vs_dev.csv
  review_sweeps_summary.csv, review_sweeps_contrasts.csv, review_hpa_summary.csv, review_hpa_contrasts.csv
  review_raw_heldout_part1.csv, review_raw_heldout_part2.csv, review_raw_sweeps.csv.gz

Usage:  python run_review_experiments.py [--quick] [--workers N]
        (--quick = 4 seeds per cell, just to check the code path; do not report quick numbers)
"""
import os, sys, time, argparse, contextlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
RES = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)

import capacity_drift as cd
import simulator as sim
from drift_regimes import REGIMES
from review_sim import settings, continuous, run_cap_ext, run_part1_ext, selftest
from simulator import load_dynamics_params
from analyze_corrections import run_families
from stats_utils import paired_contrast, holm

DEV_SEEDS = list(range(0, 30))
HELDOUT_SEEDS = list(range(100, 130))
P1_MAIN = ["stationary", "sudden", "gradual", "recurring"]
P2_DRIFT = ["cap_sudden", "cap_gradual", "cap_recurring"]
BASE_ARMS = ["S", "RF", "RR", "RO", "PF", "PR", "PO", "H"]
P2_CONTRASTS = [("PR-PF", "PR", "PF"), ("RR-RF", "RR", "RF"), ("PR-PO", "PR", "PO"), ("RR-RO", "RR", "RO"),
                ("PR-S", "PR", "S"), ("RR-S", "RR", "S"), ("H-S", "H", "S"), ("H-PR", "H", "PR"),
                ("PRc5-PR", "PRc5", "PR"), ("RRc5-RR", "RRc5", "RR"), ("PRc5-S", "PRc5", "S")]
P1_CONTRASTS = [("D-A", "D", "A"), ("C-B", "C", "B"), ("D-B", "D", "B")]


def primary(df):
    """Primary metric per row: post-drift violation rate under drift, whole-episode rate in the no-drift control."""
    return np.where(df["regime"] == "cap_stationary", df["slo_violation_rate"], df["post_drift_violation_rate"])


# ------------------------------------------------------------------------------------------ held-out seeds
def heldout(seeds, tag="heldout"):
    dyn = load_dynamics_params()
    p1 = []
    for regime in P1_MAIN:
        for seed in seeds:
            for arm in "ABCD":
                p1.append(sim.run_episode(arm, regime, seed, dyn))
    p1 = pd.DataFrame(p1)
    p2 = []
    with settings():
        for regime in cd.CAP_REGIMES:
            for seed in seeds:
                for mode in ["cusum", "cont5", "cont15", "cont30"]:
                    ctx = contextlib.nullcontext() if mode == "cusum" else continuous(int(mode[4:]))
                    with ctx:
                        for arm in ["RR", "PR"]:
                            r = cd.run_cap_episode(arm, regime, seed, dyn); r["mode"] = mode; p2.append(r)
                for arm in ["S", "PF", "RF", "PO", "RO"]:
                    r = cd.run_cap_episode(arm, regime, seed, dyn); r["mode"] = "none"; p2.append(r)
    p2 = pd.DataFrame(p2)
    cap = p2[p2["mode"].isin(["none", "cusum"])].copy()
    cap["detector"] = np.where(cap["mode"] == "none", "none", "cusum")
    return p1, p2, cap


def summary_tables(p1, abl):
    rows = []
    for (regime, arm), g in p1.groupby(["regime", "arm"]):
        rows.append({"table": "part1", "regime": regime, "label": arm,
                     "violation": g.slo_violation_rate.mean(), "cost": g.cost.mean()})
    abl = abl.copy()
    abl["label"] = np.where(abl["mode"] == "none", abl.arm, abl.arm + "[" + abl["mode"] + "]")
    for (regime, label), g in abl.groupby(["regime", "label"]):
        v = g.slo_violation_rate if regime == "cap_stationary" else g.post_drift_violation_rate
        rows.append({"table": "part2_ablation", "regime": regime, "label": label,
                     "violation": v.mean(), "cost": g.cost.mean()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ sweep tasks
def build_tasks(seeds):
    tasks = []
    for v in [0.40, 0.55, 0.70, 0.85]:
        tasks.append(dict(kind="p2", exp="drop_size", value=str(v), settings=dict(cap_drop=v), regimes=P2_DRIFT, cont=True, seeds=seeds))
    for v in [0.4, 0.5, 0.6]:
        tasks.append(dict(kind="p2", exp="sizing_threshold", value=str(v), settings=dict(target_fraction=v),
                          regimes=["cap_stationary"] + P2_DRIFT, cont=True, seeds=seeds))
    for v in [4.0, 6.0, 8.0]:
        tasks.append(dict(kind="p2", exp="cusum_h", value=str(v), settings=dict(cusum_h=v),
                          regimes=["cap_stationary"] + P2_DRIFT, cont=False, seeds=seeds))
    for v in [8, 15, 25]:
        tasks.append(dict(kind="p2", exp="refit_window", value=str(v), settings=dict(refit_window=v),
                          regimes=["cap_stationary"] + P2_DRIFT, cont=False, seeds=seeds))
    for g in [0.70, 0.85, 1.00, 1.15]:
        tasks.append(dict(kind="p2", exp="gamma_part2", value=str(g), settings={}, gamma=g, regimes=P2_DRIFT, cont=True, seeds=seeds))
        tasks.append(dict(kind="p1", exp="gamma_part1", value=str(g), gamma=g, regimes=["sudden", "gradual", "recurring"], seeds=seeds))
    tasks.append(dict(kind="hpa", exp="hpa", value="grid", regimes=["cap_stationary"] + P2_DRIFT, seeds=seeds))
    return tasks


def run_task(task):
    dyn = load_dynamics_params()
    seeds = task["seeds"]; rows = []
    if task["kind"] == "p1":
        for regime in task["regimes"]:
            for seed in seeds:
                for arm in "ABCD":
                    rows.append(run_part1_ext(arm, regime, seed, dyn, gamma=task["gamma"]))
    elif task["kind"] == "p2":
        gamma = task.get("gamma", 1.0)
        with settings(**task["settings"]):
            for regime in task["regimes"]:
                for seed in seeds:
                    for arm in BASE_ARMS:
                        rows.append(run_cap_ext(arm, regime, seed, dyn, gamma=gamma))
                    if task["cont"]:
                        with continuous(5):
                            for arm in ["RR", "PR"]:
                                r = run_cap_ext(arm, regime, seed, dyn, gamma=gamma); r["arm"] = arm + "c5"; rows.append(r)
    elif task["kind"] == "hpa":
        with settings():
            import controllers
            rho_star = ((controllers.TARGET_FRACTION * controllers.SLO_THRESHOLD_MS - dyn["base_latency_ms"]) / dyn["slope_ms"]) ** (1.0 / dyn["k"])
            for regime in task["regimes"]:
                for seed in seeds:
                    for arm in BASE_ARMS:
                        rows.append(run_cap_ext(arm, regime, seed, dyn))
                    for mult in [0.7, 1.0, 1.4]:
                        for noise in [0.0, 0.15]:
                            r = run_cap_ext("H", regime, seed, dyn, hpa_target=mult * rho_star, hpa_noise=noise)
                            r["arm"] = f"H[target x{mult}, noise {noise}]"; rows.append(r)
    df = pd.DataFrame(rows)
    df.insert(0, "exp", task["exp"]); df.insert(1, "value", task["value"])
    return df


# ------------------------------------------------------------------------------------------ analysis helpers
def summarise(df, by):
    d = df.copy()
    d["primary"] = primary(d) if "cap_" in str(d["regime"].iloc[0]) else d["slo_violation_rate"]
    g = d.groupby(by + ["regime", "arm"])
    out = g.agg(primary=("primary", "mean"), whole_episode_violation=("slo_violation_rate", "mean"), cost=("cost", "mean"),
                cap_rel_error=("capacity_rel_error_post", "mean") if "capacity_rel_error_post" in d else ("cost", "mean"),
                detect_rate=("detection_lag", lambda x: x.notna().mean()),
                false_alarms=("false_detections", "mean"), n=("seed", "nunique")).reset_index()
    if "capacity_rel_error_post" not in d:
        out = out.drop(columns="cap_rel_error")
    return out


def contrasts(df, by, defs, regimes_for_family=None):
    """Paired contrasts per (by, regime), Holm-corrected within each `by` group across regimes and contrasts."""
    rows = []
    d = df.copy()
    d["primary"] = primary(d) if "cap_" in str(d["regime"].iloc[0]) else d["slo_violation_rate"]
    for key, g in d.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        fam = []
        for regime in sorted(g.regime.unique()):
            if regime == "cap_stationary":
                continue
            gr = g[g.regime == regime]
            for name, a, b in defs:
                ga, gb = gr[gr.arm == a], gr[gr.arm == b]
                if ga.empty or gb.empty:
                    continue
                c = paired_contrast(ga.sort_values("seed").primary.values, gb.sort_values("seed").primary.values)
                fam.append({**dict(zip(by, key)), "regime": regime, "contrast": name, **c})
        if fam:
            f = pd.DataFrame(fam); f["p_holm"] = holm(f["p"].values); rows.append(f)
    out = pd.concat(rows, ignore_index=True).rename(columns={"p": "p_raw"})
    out["significant_holm"] = out["p_holm"] < 0.05
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()
    t0 = time.time()
    dev_seeds = DEV_SEEDS[:4] if args.quick else DEV_SEEDS
    held = HELDOUT_SEEDS[:4] if args.quick else HELDOUT_SEEDS
    selftest(verbose=True)

    # ---- 1. held-out seeds
    p1, p2, cap = heldout(held)
    p1.to_csv(os.path.join(RES, "review_raw_heldout_part1.csv"), index=False)
    p2.to_csv(os.path.join(RES, "review_raw_heldout_part2.csv"), index=False)
    fam_held = run_families(p1, cap, p2)
    fam_held.round(6).to_csv(os.path.join(RES, "review_heldout_contrasts.csv"), index=False)
    s_held = summary_tables(p1, p2)
    s_held.round(6).to_csv(os.path.join(RES, "review_heldout_summary.csv"), index=False)
    # development-seed counterpart from the committed results (seeds 0-29)
    dev_p1 = pd.read_csv(os.path.join(RES, "main_results.csv")); dev_cap = pd.read_csv(os.path.join(RES, "capacity_results.csv"))
    dev_abl = pd.read_csv(os.path.join(RES, "continuous_ablation.csv"))
    fam_dev = run_families(dev_p1, dev_cap, dev_abl)
    cmp = fam_dev.merge(fam_held, on=["family", "regime", "contrast", "metric"], suffixes=("_dev", "_heldout"))
    cmp["same_sign"] = np.sign(cmp.mean_diff_dev) == np.sign(cmp.mean_diff_heldout)
    cmp["same_significance"] = cmp.significant_holm_dev == cmp.significant_holm_heldout
    cmp[["family", "regime", "contrast", "mean_diff_dev", "mean_diff_heldout", "dz_dev", "dz_heldout",
         "p_holm_dev", "p_holm_heldout", "significant_holm_dev", "significant_holm_heldout", "same_sign",
         "same_significance"]].round(6).to_csv(os.path.join(RES, "review_heldout_vs_dev.csv"), index=False)
    print(f"[{time.time()-t0:.0f}s] held-out done: {len(cmp)} contrasts, same sign {cmp.same_sign.sum()}, "
          f"same significance {cmp.same_significance.sum()}")

    # ---- 2/3. sweeps and HPA (parallel over configurations)
    tasks = build_tasks(dev_seeds)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        frames = list(ex.map(run_task, tasks))
    allr = pd.concat(frames, ignore_index=True)
    allr.to_csv(os.path.join(RES, "review_raw_sweeps.csv.gz"), index=False, compression="gzip")
    print(f"[{time.time()-t0:.0f}s] sweeps done: {len(allr)} episodes")

    sw2 = allr[(allr.exp.isin(["drop_size", "sizing_threshold", "cusum_h", "refit_window", "gamma_part2"]))]
    sw1 = allr[allr.exp == "gamma_part1"]
    hpa = allr[allr.exp == "hpa"]
    summ = pd.concat([summarise(sw2, ["exp", "value"]), summarise(sw1, ["exp", "value"])], ignore_index=True)
    summ.round(6).to_csv(os.path.join(RES, "review_sweeps_summary.csv"), index=False)
    con = pd.concat([contrasts(sw2, ["exp", "value"], P2_CONTRASTS), contrasts(sw1, ["exp", "value"], P1_CONTRASTS)], ignore_index=True)
    con.round(6).to_csv(os.path.join(RES, "review_sweeps_contrasts.csv"), index=False)
    summarise(hpa, ["exp"]).round(6).to_csv(os.path.join(RES, "review_hpa_summary.csv"), index=False)
    hdefs = [(f"{a}-{b}", a, b) for a in sorted(hpa.arm.unique()) if a.startswith("H[") for b in ["S", "RF", "RO", "PR", "PF"]]
    contrasts(hpa, ["exp"], hdefs).round(6).to_csv(os.path.join(RES, "review_hpa_contrasts.csv"), index=False)
    print(f"[{time.time()-t0:.0f}s] all outputs written to {RES}")


if __name__ == "__main__":
    main()
