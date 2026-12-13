# Changelog (review revision)

- Added held-out seeds 100-129, sweeps (drop size, sizing threshold, CUSUM h, re-fit window, replica-scaling gamma) and a utilisation-driven HPA arm (H).
- Added related-work comparison table; removed the design table and the drift-regimes figure to stay within 6 tables and 6 figures; removed the detector table (content kept in text).
- Corrected PR-S Holm p-value (0.88 to 1.0; the earlier value came from an unrounded Wilcoxon p) and the RR cont5 vs S wording (p_Holm>0.14).
- Findings that change claims: PR vs the step rule depends on the sizing threshold and is significant in sudden drift on held-out seeds; C-B in recurring drift becomes significant on held-out seeds; a utilisation HPA tracks the capacity oracle in this simulation.
- Re-added missing analyze_corrections.py (reconstructed, matches the paper's quoted numbers).

# Changelog (second review round, reviewer R3)

- New experiments (`run_r3_experiments.py`): noise levels, USL replica scaling, load levels, periodic re-anchor (AP5, AP15), HPA metric visibility.
- Paper: exact controller equations and update order; D-A framed as a triggered model-based re-anchor; H framed as a full-visibility benchmark with a visibility sweep; new Table VI; costs reported with gains; abstract and conclusion state the 55% drop, cost and boundary conditions; Figs. 2 and 4 redrawn at column width.
- Correction: the paper's description of the proportional controller (R*) did not match the code. It now states the HPA formula with utilisation computed from the capacity belief, as implemented.
- Title shortened to "A Controlled Study of Drift-Triggered Recalibration versus Forecast-Based Autoscaling".
