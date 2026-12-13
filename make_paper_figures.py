"""
Column-width versions of two paper figures (redrawn for legibility in the second review round).

  figures/paper_fit.png       Fig. 2: recorded KIS-S P95 latency and the fitted model, four traffic patterns.
  figures/paper_costviol.png  Fig. 4: Part 1 whole-episode violation rate against cost, arms A-D, four regimes.

Inputs: data/*.csv, data/dynamics_params.json, results/main_results.csv (from run_experiment.py).
Usage:  python make_paper_figures.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})


def ema(x, a):
    out = np.empty(len(x)); out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def fit_figure():
    P = json.loads((BASE / "data" / "dynamics_params.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.45), sharey=True)
    for ax, pat in zip(axes.flat, ["ramp", "spike", "periodic", "random"]):
        d = pd.read_csv(BASE / "data" / f"{pat}.csv")
        x = ema(d.user_count.values.astype(float), P["alpha"])
        pred = P["base_latency_ms"] + P["slope_ms"] * np.maximum(x / (3 * P["capacity_per_replica"]), 0) ** P["k"]
        ax.plot(d.step, d.p95_latency_ms / 1000, color="#0072B2", lw=1.1, label="recorded P95")
        ax.plot(d.step, pred / 1000, color="#D55E00", lw=1.1, ls="--", label="fitted model")
        ax.set_title(pat, loc="left", pad=2); ax.margins(x=0.02, y=0.06)
    for ax in axes[1]: ax.set_xlabel("step", labelpad=1)
    for ax in axes[:, 0]: ax.set_ylabel("latency (s)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.subplots_adjust(hspace=0.5, wspace=0.12, top=0.86)
    fig.savefig(BASE / "figures" / "paper_fit.png"); plt.close(fig)


def costviol_figure():
    m = pd.read_csv(BASE / "results" / "main_results.csv")
    m = m[m.reactive_mode == "step"]
    cols = {"A": "#0072B2", "B": "#E69F00", "C": "#009E73", "D": "#CC79A7"}
    mk = {"A": "o", "B": "s", "C": "^", "D": "D"}
    ci = lambda v: 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.65))
    for ax, reg in zip(axes.flat, ["stationary", "sudden", "gradual", "recurring"]):
        for arm in "ABCD":
            g = m[(m.regime == reg) & (m.arm == arm)]
            ax.errorbar(g.cost.mean(), g.slo_violation_rate.mean() * 100, xerr=ci(g.cost),
                        yerr=ci(g.slo_violation_rate) * 100, fmt=mk[arm], color=cols[arm], ms=4, capsize=2,
                        elinewidth=0.8, label=arm)
        ax.set_title(reg, loc="left", pad=2); ax.margins(0.15)
    for ax in axes[1]: ax.set_xlabel("cost (replica-steps)", labelpad=1)
    for ax in axes[:, 0]: ax.set_ylabel("violations (%)")
    h, _ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, ["A step rule", "B Holt", "C Holt + ADWIN", "D step + ADWIN"], loc="upper center", ncol=2,
               frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.subplots_adjust(hspace=0.6, wspace=0.42, top=0.80)
    fig.savefig(BASE / "figures" / "paper_costviol.png"); plt.close(fig)


if __name__ == "__main__":
    fit_figure(); costviol_figure()
    print("figures/paper_fit.png, figures/paper_costviol.png written")
