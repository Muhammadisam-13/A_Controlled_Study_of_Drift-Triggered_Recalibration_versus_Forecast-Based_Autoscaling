# Changelog (review revision)

- Added held-out seeds 100-129, sweeps (drop size, sizing threshold, CUSUM h, re-fit window, replica-scaling gamma) and a utilisation-driven HPA arm (H).
- Added related-work comparison table; removed the design table and the drift-regimes figure to stay within 6 tables and 6 figures; removed the detector table (content kept in text).
- Corrected PR-S Holm p-value (0.88 to 1.0; the earlier value came from an unrounded Wilcoxon p) and the RR cont5 vs S wording (p_Holm>0.14).
- Findings that change claims: PR vs the step rule depends on the sizing threshold and is significant in sudden drift on held-out seeds; C-B in recurring drift becomes significant on held-out seeds; a utilisation HPA tracks the capacity oracle in this simulation.
- Re-added missing analyze_corrections.py (reconstructed, matches the paper's quoted numbers).
