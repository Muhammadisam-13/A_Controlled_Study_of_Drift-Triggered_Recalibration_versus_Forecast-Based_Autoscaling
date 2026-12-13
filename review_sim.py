"""
Generalised environment for the review-stage experiments.

Everything here re-uses the repository's own controllers, detectors and calibrated latency model. What it adds:

  * settings(...)          temporarily changes module-level constants (capacity-drop size, sizing threshold,
                           CUSUM threshold/allowance, re-fit window) and restores them afterwards;
  * continuous(W)          the detector-free sliding-window re-fit of the ablation (same code as
                           run_continuous_ablation.py, which cannot be imported because it runs on import);
  * HPAUtil / arm "H"      a utilisation-driven HPA: it scales on MEASURED utilisation
                           (recent offered load / (ready replicas x TRUE capacity)), not on a model with a fixed
                           capacity belief; optional target and measurement noise;
  * run_cap_ext            capacity-drift episode with an optional "true" replica-scaling exponent gamma;
  * run_part1_ext          load-drift episode with the same optional gamma.

Replica-scaling sensitivity (gamma).  The latency model was fitted at 3 replicas only, so its dependence on the
replica count is an extrapolation. In the *true* environment we replace r by
        r_eff = 3 * (r / 3) ** gamma
which equals r at r = 3 (so the fit to the real data is untouched) and makes extra replicas less effective
(gamma < 1, e.g. coordination overhead) or more effective (gamma > 1). Controllers keep planning with the fitted
model (gamma = 1), so this is a test of model misspecification, not a validation of the model.

Run `python review_sim.py` to execute the self-tests: with default settings every function here must reproduce
the repository's own simulators exactly (same seeds, same numbers).
"""
import contextlib
import numpy as np
import pandas as pd

import controllers as ctl_mod
import capacity_drift as cd
import simulator as sim
from dynamics import predict_latency
from drift_regimes import build_regime, EPISODE_LEN, DRIFT_ONSET, REGIMES
from controllers import (ReactiveController, STARTUP_DELAY_STEPS, SLO_THRESHOLD_MS,
                         HPA_TOLERANCE, COOLDOWN_STEPS, MIN_REPLICAS, MAX_REPLICAS)
from simulator import load_dynamics_params, CALIB_STEPS, make_controller, _longest_run

REF_REPLICAS = 3.0   # replica count of all real KIS-S measurements


# --------------------------------------------------------------------------- settings
@contextlib.contextmanager
def settings(cap_drop=None, target_fraction=None, cusum_h=None, cusum_k=None, refit_window=None, cap_load=None):
    saved = (cd.CAP_DROP, ctl_mod.TARGET_FRACTION, cd.CUSUM_H, cd.CUSUM_K, cd.REFIT_WINDOW, dict(cd.DETECTOR), cd.CAP_LOAD)
    try:
        if cap_drop is not None: cd.CAP_DROP = cap_drop
        if target_fraction is not None: ctl_mod.TARGET_FRACTION = target_fraction
        if cusum_h is not None: cd.CUSUM_H = cusum_h
        if cusum_k is not None: cd.CUSUM_K = cusum_k
        if refit_window is not None: cd.REFIT_WINDOW = refit_window
        if cap_load is not None: cd.CAP_LOAD = cap_load
        cd.DETECTOR["name"] = "cusum"
        yield
    finally:
        cd.CAP_DROP, ctl_mod.TARGET_FRACTION, cd.CUSUM_H, cd.CUSUM_K, cd.REFIT_WINDOW = saved[:5]
        cd.DETECTOR.clear(); cd.DETECTOR.update(saved[5])
        cd.CAP_LOAD = saved[6]


_orig_observe = cd.CapacityBelief.observe


@contextlib.contextmanager
def continuous(window):
    """Detector-free re-fit: refit c_hat at every step on the last `window` observations."""
    def observe(self, t, load, latency, eff):
        a = self.dyn["alpha"]
        self.ema = load if self.ema is None else a * load + (1 - a) * self.ema
        self.obs.append((self.ema, eff, latency))
        if not self.recalibrate:
            return False
        if len(self.obs) >= cd.MIN_FIT_OBS:
            self._refit(self.obs[-window:]); self.n_adaptations += 1
        return False
    try:
        cd.CapacityBelief.observe = observe
        yield
    finally:
        cd.CapacityBelief.observe = _orig_observe


# --------------------------------------------------------------------------- environment truth
def truth_latency(ema, eff, dyn_t, gamma, reff=None):
    if reff is not None:
        return float(predict_latency(ema, float(reff(eff)), dyn_t))
    if gamma == 1.0:
        return float(predict_latency(ema, eff, dyn_t))
    return float(predict_latency(ema, REF_REPLICAS * (eff / REF_REPLICAS) ** gamma, dyn_t))


def usl_reff(a, b):
    """Universal Scalability Law throughput X(r) = r / (1 + a(r-1) + b r(r-1)), rescaled so that r_eff(3) = 3.
    a models contention, b coherency cost; with b > 0 extra replicas eventually reduce throughput."""
    X = lambda r: r / (1.0 + a * (r - 1.0) + b * r * (r - 1.0))
    return lambda r: REF_REPLICAS * X(float(r)) / X(REF_REPLICAS)


class PeriodicAnchor(ReactiveController):
    """Step rule that re-applies the model-based anchor (90th-percentile sizing on the last 15 loads, fixed
    capacity belief) every `period` steps, with no change detector. Same jump and cooldown as arm D."""

    def __init__(self, dyn, calib, period):
        ReactiveController.__init__(self, dyn, adaptive=False, calib_window=calib, mode="step")
        self.period = period

    def decide(self, t, load, latency, recent_loads, eff):
        if t >= self.period - 1 and (t + 1) % self.period == 0:
            self.lat_hist.append(latency); self.load_hist.append(load)
            self.replicas = ctl_mod.anchor_replicas(recent_loads[-ctl_mod.REFIT_WINDOW:], self.dyn)
            self.cooldown = COOLDOWN_STEPS; self.n_adaptations += 1
            return self.replicas
        return ReactiveController.decide(self, t, load, latency, recent_loads, eff)


# --------------------------------------------------------------------------- utilisation-based HPA
class HPAUtil(ReactiveController):
    """Kubernetes-HPA-style controller driven by measured utilisation.

    utilisation_t = mean of the last 3 offered loads / (ready replicas x true per-replica capacity at t)
    desired = ceil(ready * utilisation / target); act only if |ratio - 1| > 10% tolerance; 2-step cooldown.
    The default target is the utilisation at which the calibrated model predicts 50% of the SLO, i.e. the
    same provisioning target that the model-based controllers use. Because this controller reads the real
    capacity through utilisation, a capacity drop raises its utilisation directly.
    """

    def __init__(self, dyn, calib, true_caps, rho_target=None, noise_sd=0.0, noise_rng=None):
        ReactiveController.__init__(self, dyn, adaptive=False, calib_window=calib, mode="proportional")
        self.true_caps, self.noise_sd, self.noise_rng = true_caps, noise_sd, noise_rng
        if rho_target is not None:
            self.rho_star = float(rho_target)
        self.belief = None

    def decide(self, t, load, latency, recent_loads, eff):
        self.lat_hist.append(latency); self.load_hist.append(load)
        if self.cooldown > 0:
            self.cooldown -= 1
            return self.replicas
        util = float(np.mean(self.load_hist[-3:])) / (max(eff, 1) * self.true_caps[t])
        if self.noise_sd > 0:
            util *= float(np.exp(self.noise_rng.normal(0.0, self.noise_sd)))
        ratio = util / self.rho_star
        if abs(ratio - 1.0) > HPA_TOLERANCE:
            desired = int(np.ceil(eff * ratio))
            self.replicas = int(np.clip(desired, MIN_REPLICAS, MAX_REPLICAS))
            self.cooldown = COOLDOWN_STEPS
        return self.replicas


# --------------------------------------------------------------------------- Part 2 episode
def run_cap_ext(arm, regime, seed, dyn=None, gamma=1.0, hpa_target=None, hpa_noise=0.0, reff=None, hpa_visibility=1.0):
    """Same as capacity_drift.run_cap_episode, plus arm 'H' and the replica-scaling exponent gamma."""
    dyn = dyn or load_dynamics_params()
    load = cd.build_cap_load(seed)
    mult = cd.capacity_multiplier(regime)
    true_caps = dyn["capacity_per_replica"] * mult
    noise_rng = np.random.default_rng(20_000 + seed * 10 + cd.CAP_REGIMES.index(regime))
    eps = noise_rng.normal(0.0, dyn["log_residual_std"], EPISODE_LEN)
    if arm == "H":
        meas_rng = np.random.default_rng(70_000 + seed * 10 + cd.CAP_REGIMES.index(regime))
        c0 = dyn["capacity_per_replica"]
        seen_caps = c0 + hpa_visibility * (true_caps - c0)   # 1 = utilisation reveals the loss, 0 = it does not
        ctl = HPAUtil(dyn, load[:CALIB_STEPS], seen_caps, hpa_target, hpa_noise, meas_rng)
    else:
        ctl = cd.make_cap_controller(arm, dyn, load[:CALIB_STEPS], true_caps)
    initial = ctl.replicas
    decided, reps, viol, caphat = [], [], [], []
    ema = load[0]
    for t in range(EPISODE_LEN):
        ema = dyn["alpha"] * load[t] + (1 - dyn["alpha"]) * ema
        eff = initial if t - STARTUP_DELAY_STEPS < 0 else decided[t - STARTUP_DELAY_STEPS]
        d = dict(dyn); d["capacity_per_replica"] = true_caps[t]
        latency = truth_latency(ema, eff, d, gamma, reff) * float(np.exp(eps[t]))
        reps.append(eff); viol.append(latency > SLO_THRESHOLD_MS)
        decided.append(ctl.decide(t, load[t], latency, list(load[:t + 1]), eff))
        caphat.append(ctl.belief.cap_hat if getattr(ctl, "belief", None) else np.nan)
    viol = np.array(viol); onset = cd.CAP_ONSET[regime]
    post = viol[onset:] if onset is not None else None
    det = list(ctl.detection_steps)
    det_after = [x for x in det if onset is not None and x >= onset]
    caphat = np.array(caphat)
    cap_err = np.nan
    if onset is not None and not np.all(np.isnan(caphat)):
        cap_err = float(np.nanmean(np.abs(caphat[onset:] - true_caps[onset:]) / true_caps[onset:]))
    return {
        "arm": arm, "regime": regime, "seed": seed,
        "cost": int(np.sum(reps)),
        "slo_violation_rate": float(viol.mean()),
        "post_drift_violation_rate": float(post.mean()) if post is not None else np.nan,
        "longest_violation_run": int(_longest_run(post if post is not None else viol)),
        "churn": int(np.sum(np.abs(np.diff(reps)))),
        "n_detections": len(det),
        "detection_lag": (det_after[0] - onset) if det_after else np.nan,
        "false_detections": len([x for x in det if onset is not None and x < onset]) if onset is not None else len(det),
        "capacity_rel_error_post": cap_err,
    }


# --------------------------------------------------------------------------- Part 1 episode
def run_part1_ext(arm, regime, seed, dyn=None, gamma=1.0, reff=None):
    """Same as simulator.run_episode (step-rule reactive arm), plus the replica-scaling exponent gamma."""
    dyn = dyn or load_dynamics_params()
    load = build_regime(regime, seed)
    noise_rng = np.random.default_rng(10_000 + seed * 10 + REGIMES.index(regime))
    eps = noise_rng.normal(0.0, dyn["log_residual_std"], EPISODE_LEN)
    if arm.startswith("AP"):       # periodic re-anchor, e.g. "AP15"
        ctl = PeriodicAnchor(dyn, load[:CALIB_STEPS], int(arm[2:]))
    else:
        ctl = make_controller(arm, dyn, load[:CALIB_STEPS], "step")
    initial = ctl.replicas
    decided, reps, viol = [], [], []
    ema = load[0]
    for t in range(EPISODE_LEN):
        ema = dyn["alpha"] * load[t] + (1 - dyn["alpha"]) * ema
        eff = initial if t - STARTUP_DELAY_STEPS < 0 else decided[t - STARTUP_DELAY_STEPS]
        latency = truth_latency(ema, eff, dyn, gamma, reff) * float(np.exp(eps[t]))
        reps.append(eff); viol.append(latency > SLO_THRESHOLD_MS)
        decided.append(ctl.decide(t, load[t], latency, list(load[:t + 1]), eff))
    viol = np.array(viol); onset = DRIFT_ONSET[regime]
    post = viol[onset:] if onset is not None else None
    det_after = [d for d in ctl.detection_steps if onset is not None and d >= onset]
    return {
        "arm": arm, "regime": regime, "seed": seed, "reactive_mode": "step",
        "cost": int(np.sum(reps)),
        "slo_violation_rate": float(viol.mean()),
        "post_drift_violation_rate": float(post.mean()) if post is not None else np.nan,
        "longest_violation_run": int(_longest_run(post if post is not None else viol)),
        "churn": int(np.sum(np.abs(np.diff(reps)))),
        "n_adaptations": int(ctl.n_adaptations),
        "n_detections": len(ctl.detection_steps),
        "detection_lag": (det_after[0] - onset) if det_after else np.nan,
        "false_detections": len([d for d in ctl.detection_steps if onset is not None and d < onset]),
    }


# --------------------------------------------------------------------------- self-tests
def selftest(n_seeds=3, verbose=True):
    """With default settings the extended runners must equal the repository's own simulators exactly."""
    dyn = load_dynamics_params()
    # Part 2, every arm, CUSUM detector
    a, b = [], []
    with settings():
        for regime in cd.CAP_REGIMES:
            for seed in range(n_seeds):
                for arm in cd.CAP_ARMS:
                    a.append(cd.run_cap_episode(arm, regime, seed, dyn)); b.append(run_cap_ext(arm, regime, seed, dyn))
    pd.testing.assert_frame_equal(pd.DataFrame(a), pd.DataFrame(b))
    # Part 1
    a, b = [], []
    for regime in REGIMES:
        for seed in range(n_seeds):
            for arm in "ABCD":
                a.append(sim.run_episode(arm, regime, seed, dyn)); b.append(run_part1_ext(arm, regime, seed, dyn))
    A, B = pd.DataFrame(a), pd.DataFrame(b)
    pd.testing.assert_frame_equal(A[B.columns], B)
    # The utilisation HPA with the true capacity and no drift must equal the model-based proportional controller RF
    with settings():
        for seed in range(n_seeds):
            h = run_cap_ext("H", "cap_stationary", seed, dyn); rf = run_cap_ext("RF", "cap_stationary", seed, dyn)
            for k in ("cost", "slo_violation_rate", "churn"):
                assert h[k] == rf[k], (k, h[k], rf[k])
    # settings() restores everything
    assert (cd.CAP_DROP, ctl_mod.TARGET_FRACTION, cd.CUSUM_H, cd.REFIT_WINDOW, cd.CAP_LOAD) == (0.55, 0.5, 6.0, 15, 40.0)
    # a USL with no contention or coherency cost is the identity, so it must reproduce the default runs
    for seed in range(n_seeds):
        for arm in ("PR", "RR", "S"):
            x = run_cap_ext(arm, "cap_sudden", seed, dyn); y = run_cap_ext(arm, "cap_sudden", seed, dyn, reff=usl_reff(0.0, 0.0))
            assert x == y or all((x[k] == y[k]) or (x[k] != x[k] and y[k] != y[k]) for k in x), arm
    # full-visibility H is the default H; zero-visibility H equals RF under drift (same rule, fixed capacity)
    for seed in range(n_seeds):
        h0 = run_cap_ext("H", "cap_sudden", seed, dyn, hpa_visibility=0.0); rf = run_cap_ext("RF", "cap_sudden", seed, dyn)
        for k in ("cost", "slo_violation_rate", "churn"):
            assert h0[k] == rf[k], (k, h0[k], rf[k])
    if verbose:
        print(f"self-test passed: run_cap_ext == run_cap_episode, run_part1_ext == run_episode, "
              f"H == RF without drift ({n_seeds} seeds)")


if __name__ == "__main__":
    selftest()
