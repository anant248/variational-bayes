"""
ECE 566 project, Step 3: Fisher-information benchmark (Section 3.6 / 4.3)
Rahiya Rasheed and Anant Goyal

Plain idea
----------
How precisely COULD anyone measure a decay time from one 58-second recording?
For the Whittle likelihood, each periodogram value P(f) is roughly S(f) times an
Exponential(1) variable, and the Fisher information about the parameters is

    I_jk = sum over frequencies f in 4-45 Hz of  d_j log S(f) * d_k log S(f)

(derivation in the report's appendix). Inverting I gives the large-sample covariance of
an unbiased estimator (the Cramer-Rao bound). Its square root for log tau is the
"predicted single-trial SD". We compare it with what the Monte Carlo fits actually achieved
(trials_<case>.csv from Step 1, full model).

Caveat (Rahiya's point): the Cramer-Rao bound is for UNBIASED estimators. Our estimates
use a prior, so they are slightly biased and can in principle beat the bound. So we
  - report the bias next to the SD, and
  - also give a "with prior" prediction, (I + prior precision)^-1, which is the
    large-sample posterior SD the Bayesian fit should report.

The simulated trials differ in power, frequency and background (as in Step 1), and the
information depends on those, so the prediction is averaged over 2000 parameter draws from
the same trial-to-trial distribution: predicted SD = sqrt(mean of predicted variances).

Run (from a terminal, after Step 1):
    python step3_fisher.py                                   # uses results_step1_200reps/
    python step3_fisher.py --results results_step1_20reps

Outputs (in <results>/):
    fisher_single_trial.csv   per case x condition x rhythm: predicted SD (no prior / with prior),
                              Monte Carlo SD of the error, bias, RMSE, mean reported (Laplace) SD,
                              coverage of the single-trial 95% Laplace intervals
    fisher_change.csv         per case x rhythm: predicted SD of the 4-vs-4 change vs Step 1's SD
    fisher_base.csv           full Fisher-predicted SDs of all 8 parameters at the eyes-open truth
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ece566_project as m      # noqa: E402
import step1_montecarlo as s1   # noqa: E402  (for CASES, apply_changes, vary_trial)

N_DRAWS = 2000
NAMES = ["u_a", "log_tau_a", "log_V_a", "u_b", "log_tau_b", "log_V_b", "log_B", "chi"]


def pack(p):
    """Inverse of m.unpack: parameter dict -> theta vector."""
    def logit(f, band):
        q = (f - band[0]) / (band[1] - band[0])
        return np.log(q / (1 - q))
    return np.array([logit(p["f_a"], m.alpha_band), np.log(p["tau_a"]), np.log(p["V_a"]),
                     logit(p["f_b"], m.beta_band), np.log(p["tau_b"]), np.log(p["V_b"]),
                     np.log(p["B"]), p["chi"]])


def dlogS(f, theta, h=1e-5):
    """Matrix of d log S(f) / d theta_j (central differences), shape (n_freq, 8)."""
    J = np.zeros((len(f), len(theta)))
    for j in range(len(theta)):
        tp, tm = theta.copy(), theta.copy()
        tp[j] += h; tm[j] -= h
        J[:, j] = (np.log(m.model_spectrum(f, tp)) - np.log(m.model_spectrum(f, tm))) / (2 * h)
    return J


def prior_precision(theta):
    """Diagonal prior precision in theta coordinates (frequencies mapped through the logistic)."""
    d = np.zeros(8)
    for i, name, band in [(0, "f_a", m.alpha_band), (3, "f_b", m.beta_band)]:
        s = m.logistic(theta[i])
        dfdu = (band[1] - band[0]) * s * (1 - s)
        d[i] = (dfdu / m.prior[name][1]) ** 2
    for i, name in [(1, "log_tau_a"), (4, "log_tau_b"), (2, "log_V"), (5, "log_V"),
                    (6, "log_B"), (7, "chi")]:
        d[i] = 1 / m.prior[name][1] ** 2
    return np.diag(d)


def predicted_cov(f, theta):
    J = dlogS(f, theta)
    I = J.T @ J
    return np.linalg.inv(I), np.linalg.inv(I + prior_precision(theta))


def predicted_var_tau(f, p_mean, wobble, rng):
    """Mean predicted variance of log tau_a, log tau_b over the trial-to-trial distribution."""
    m.rng = rng
    v_np, v_wp = [], []
    for _ in range(N_DRAWS):
        p = s1.vary_trial(p_mean, wobble)
        c_np, c_wp = predicted_cov(f, pack(p))
        v_np.append([c_np[1, 1], c_np[4, 4]])
        v_wp.append([c_wp[1, 1], c_wp[4, 4]])
    return np.mean(v_np, 0), np.mean(v_wp, 0)


def main():
    ap = argparse.ArgumentParser(description="Step 3: Fisher-information benchmark")
    ap.add_argument("--results", default=os.path.join(HERE, "results_step1_200reps"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(os.path.join(args.results, "base_parameters.json")) as fh:
        base = {k: v for k, v in json.load(fh).items() if k in
                ["f_a", "tau_a", "V_a", "f_b", "tau_b", "V_b", "B", "chi"]}
    f, _ = m.periodogram(np.random.default_rng(0).normal(size=58001))   # same frequency grid as the simulation
    print(f"{len(f)} frequencies in {m.f_lo:.0f}-{m.f_hi:.0f} Hz (spacing {f[1] - f[0]:.4f} Hz)")

    # 1) all 8 parameters at the eyes-open truth, no trial-to-trial variation
    c_np, c_wp = predicted_cov(f, pack(base))
    tb = pd.DataFrame(dict(param=NAMES, true_value=pack(base),
                           sd_fisher=np.sqrt(np.diag(c_np)), sd_fisher_with_prior=np.sqrt(np.diag(c_wp)),
                           prior_sd=1 / np.sqrt(np.diag(prior_precision(pack(base))))))
    tb.to_csv(os.path.join(args.results, "fisher_base.csv"), index=False)
    print("\nFisher-predicted SDs at the eyes-open truth (one trial):")
    print(tb.round(4).to_string(index=False))

    # 2) single-trial comparison with the Monte Carlo fits
    rows, change_rows = [], []
    summary = pd.read_csv(os.path.join(args.results, "summary.csv"))
    for ci, (key, case) in enumerate(s1.CASES.items()):
        path = os.path.join(args.results, f"trials_{key}.csv")
        if not os.path.exists(path):
            continue
        tr = pd.read_csv(path)
        tr = tr[tr.model == "full"]
        var_pred = {}
        for closed in [0, 1]:
            p_mean = s1.apply_changes(base, case["changes"]) if closed else dict(base)
            rng = np.random.default_rng([args.seed, ci, closed])
            v_np, v_wp = predicted_var_tau(f, p_mean, case["wobble"], rng)
            var_pred[closed] = (v_np, v_wp)
            d = tr[tr.closed == closed]
            for r, (rhythm, col) in enumerate([("alpha", "a"), ("beta", "b")]):
                err = d[f"est_log_tau_{col}"] - d[f"true_log_tau_{col}"]
                sd_rep = d[f"sd_log_tau_{col}"]
                rows.append(dict(
                    case=key, label=case["label"], condition="closed" if closed else "open",
                    rhythm=rhythm, n_trials=len(d),
                    true_tau_ms=1e3 * (p_mean["tau_a"] if rhythm == "alpha" else p_mean["tau_b"]),
                    sd_fisher=np.sqrt(v_np[r]), sd_fisher_with_prior=np.sqrt(v_wp[r]),
                    sd_mc=err.std(ddof=1), bias_mc=err.mean(), rmse_mc=np.sqrt((err ** 2).mean()),
                    mean_reported_sd=np.sqrt((sd_rep ** 2).mean()),
                    coverage_95=((err.abs() / sd_rep) < 1.96).mean()))
        # 3) the 4-vs-4 change: difference of two means of 4 trials each. In the wobble case the
        #    true log tau itself varies by trial (SD = wobble), which adds wobble^2 to each trial's variance.
        w2 = case["wobble"] ** 2
        for r, rhythm in enumerate(["alpha", "beta"]):
            pred = np.sqrt((var_pred[0][0][r] + w2) / s1.N_TRIALS + (var_pred[1][0][r] + w2) / s1.N_TRIALS)
            pred_wp = np.sqrt((var_pred[0][1][r] + w2) / s1.N_TRIALS + (var_pred[1][1][r] + w2) / s1.N_TRIALS)
            srow = summary[(summary.case == key) & (summary.model == "full") & (summary.rhythm == rhythm)]
            change_rows.append(dict(case=key, label=case["label"], rhythm=rhythm,
                                    sd_change_fisher=pred, sd_change_fisher_with_prior=pred_wp,
                                    sd_change_mc=float(srow.sd.iloc[0]) if len(srow) else np.nan,
                                    bias_change_mc=float(srow.bias.iloc[0]) if len(srow) else np.nan))
        print(f"  {key}: done")

    st = pd.DataFrame(rows)
    chg = pd.DataFrame(change_rows)
    st["mc_over_fisher"] = st.sd_mc / st.sd_fisher
    chg["mc_over_fisher"] = chg.sd_change_mc / chg.sd_change_fisher
    st.to_csv(os.path.join(args.results, "fisher_single_trial.csv"), index=False)
    chg.to_csv(os.path.join(args.results, "fisher_change.csv"), index=False)

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("\nSINGLE TRIAL, full model, log tau (log units). sd_mc = SD of (estimate - truth) across fits")
        print(st.drop(columns=["label"]).round(3).to_string(index=False))
        print("\nEYES-CLOSED vs OPEN CHANGE (4 vs 4 trials), full model")
        print(chg.drop(columns=["label"]).round(3).to_string(index=False))
    print(f"\nSaved fisher_base.csv, fisher_single_trial.csv, fisher_change.csv in {args.results}")


if __name__ == "__main__":
    main()
