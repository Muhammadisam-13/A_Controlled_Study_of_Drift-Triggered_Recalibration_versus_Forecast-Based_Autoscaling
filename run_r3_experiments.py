"""
Second-round review experiments (reviewer R3). Seeds 0-29, so the default setting of every sweep reproduces the
paper's tables.

  noise          latency noise level sigma (log scale) 0.25 / fitted 0.5067 / 0.75, Part 1 and Part 2.
                 Both the environment and the controllers use the new sigma (as if the service had been
                 calibrated with that noise); CUSUM keeps k = 0.5 and h = 6 in standardised units.
  scaling        replica-scaling structure of the TRUE service: the fitted model (r_eff = r), and two
                 Universal Scalability Law curves (contention a, coherency b), rescaled so r_eff(3) = 3.
                 Controllers keep planning with the fitted model. Part 1 and Part 2.
  load           constant offered load in Part 2: 10 / 20 / 30 / 40 / 80 users. With the 50%-of-SLO target
                 a replica is sized for about 8 users before the drop and 4.5 after, so 40 users needs about
                 5 replicas before and 9 after; 80 users exceeds the 10-replica limit and saturates every arm.
  visibility     utilisation HPA whose measured utilisation reveals only a fraction lambda of the capacity
                 loss: lambda = 0 (CPU does not move; identical to RF), 0.25, 0.5, 0.75, 1 (the paper's H).
  periodic       Part 1: the step rule with the same model-based re-anchor as arm D, applied every 5 or 15
                 steps with no change detector (AP5, AP15). Separates "re-anchoring" from "detection".

Outputs in results/: r3_raw.csv.gz, r3_summary.csv, r3_contrasts.csv
Usage:  python run_r3_experiments.py [--quick] [--workers N]
"""
import os, sys, time, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
RES = os.path.join(BASE, "results")

import capacity_drift as cd
from review_sim import settings, continuous, run_cap_ext, run_part1_ext, usl_reff, selftest
from simulator import load_dynamics_params
from run_review_experiments import summarise, contrasts, P2_CONTRASTS

SEEDS = list(range(30))
P1_REGIMES = ["stationary", "sudden", "gradual", "recurring"]
P2_REGIMES = ["cap_stationary", "cap_sudden", "cap_gradual", "cap_recurring"]
P2_ARMS = ["S", "RF", "RR", "RO", "PF", "PR", "PO", "H"]
SCALINGS = {"fitted": None, "usl_mild": (0.03, 0.001), "usl_strong": (0.08, 0.015)}
P1_DEFS = [("D-A", "D", "A"), ("C-B", "C", "B"), ("D-AP15", "D", "AP15"), ("D-AP5", "D", "AP5"),
           ("AP15-A", "AP15", "A"), ("AP5-A", "AP5", "A")]
VIS = [0.0, 0.25, 0.5, 0.75, 1.0]


def tasks(seeds):
    t = []
    for s in [0.25, None, 0.75]:          # None = the fitted value 0.5067
        t.append(dict(kind="p1", exp="noise", value=str(s or "fitted"), sigma=s, seeds=seeds))
        t.append(dict(kind="p2", exp="noise", value=str(s or "fitted"), sigma=s, seeds=seeds))
    for name in SCALINGS:
        t.append(dict(kind="p1", exp="scaling", value=name, scaling=name, seeds=seeds))
        t.append(dict(kind="p2", exp="scaling", value=name, scaling=name, seeds=seeds))
    for L in [10.0, 20.0, 30.0, 40.0, 80.0]:
        t.append(dict(kind="p2", exp="load", value=str(int(L)), cap_load=L, seeds=seeds))
    t.append(dict(kind="vis", exp="visibility", value="grid", seeds=seeds))
    t.append(dict(kind="p1", exp="periodic", value="default", seeds=seeds, arms=["A", "B", "C", "D", "AP5", "AP15"]))
    return t


def run_task(task):
    dyn = load_dynamics_params()
    if task.get("sigma") is not None:
        dyn = dict(dyn, log_residual_std=task["sigma"])
    reff = None
    if task.get("scaling") and SCALINGS[task["scaling"]] is not None:
        reff = usl_reff(*SCALINGS[task["scaling"]])
    rows = []
    if task["kind"] == "p1":
        arms = task.get("arms", ["A", "B", "C", "D"])
        for regime in P1_REGIMES:
            for seed in task["seeds"]:
                for arm in arms:
                    rows.append(run_part1_ext(arm, regime, seed, dyn, reff=reff))
    elif task["kind"] == "p2":
        with settings(cap_load=task.get("cap_load")):
            for regime in P2_REGIMES:
                for seed in task["seeds"]:
                    for arm in P2_ARMS:
                        rows.append(run_cap_ext(arm, regime, seed, dyn, reff=reff))
                    with continuous(5):
                        for arm in ["RR", "PR"]:
                            r = run_cap_ext(arm, regime, seed, dyn, reff=reff); r["arm"] = arm + "c5"; rows.append(r)
    elif task["kind"] == "vis":
        with settings():
            for regime in P2_REGIMES:
                for seed in task["seeds"]:
                    for arm in P2_ARMS:
                        rows.append(run_cap_ext(arm, regime, seed, dyn))
                    for lam in VIS:
                        r = run_cap_ext("H", regime, seed, dyn, hpa_visibility=lam); r["arm"] = f"H{lam:g}"; rows.append(r)
    df = pd.DataFrame(rows)
    df.insert(0, "part", "p1" if task["kind"] == "p1" else "p2")
    df.insert(1, "exp", task["exp"]); df.insert(2, "value", task["value"])
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()
    t0 = time.time()
    selftest(verbose=True)
    seeds = SEEDS[:4] if args.quick else SEEDS
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        allr = pd.concat(list(ex.map(run_task, tasks(seeds))), ignore_index=True)
    allr.to_csv(os.path.join(RES, "r3_raw.csv.gz"), index=False, compression="gzip")
    print(f"[{time.time()-t0:.0f}s] {len(allr)} episodes")

    p1, p2 = allr[allr.part == "p1"], allr[allr.part == "p2"]
    summ = pd.concat([summarise(p2, ["exp", "value"]).assign(part="p2"),
                      summarise(p1, ["exp", "value"]).assign(part="p1")], ignore_index=True)
    summ.round(6).to_csv(os.path.join(RES, "r3_summary.csv"), index=False)
    vdefs = [(f"H{l:g}-{b}", f"H{l:g}", b) for l in VIS for b in ["PR", "RR", "RO", "S", "RF"]]
    con = pd.concat([
        contrasts(p2[p2.exp != "visibility"], ["exp", "value"], P2_CONTRASTS),
        contrasts(p2[p2.exp == "visibility"], ["exp", "value"], vdefs),
        contrasts(p1, ["exp", "value"], P1_DEFS)], ignore_index=True)
    con.round(6).to_csv(os.path.join(RES, "r3_contrasts.csv"), index=False)
    print(f"[{time.time()-t0:.0f}s] outputs written to {RES}")


if __name__ == "__main__":
    main()
