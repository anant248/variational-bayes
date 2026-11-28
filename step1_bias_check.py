"""
ECE 566 project, Step 1 follow-up: where does the full model's bias in the decay change come from?
Rahiya Rasheed and Anant Goyal

In the 200-repeat run the full model underestimates big alpha changes slightly
(true x2.5 -> estimated x2.32, bias -0.074 in log units). The estimate passes through
three stages, and each can pull it toward "no change":

  stage A  single-trial fit (fit_map): posterior mode of log tau, which includes the prior
           centred at 149 ms. Saved per trial in trials_<case>.csv.
  stage B  trial_summary divides the prior back out (using the Laplace SD), leaving each
           trial's own evidence about log tau.
  stage C  combine: hierarchical model across the 8 trials with a N(0, 0.7^2) prior on the
           change delta (change_sd) and trial wobble sigma.

This script redoes stages B and C from the saved single-trial fits (no refitting), checks that
it reproduces the saved results exactly, and then switches parts off one at a time:
  - "difference of means, raw"  : mean(closed) - mean(open) of the stage-A estimates
  - "difference of means, B"    : the same after dividing out the prior (stage B)
  - "combine, change_sd=0.7"    : Rahiya's method (should equal the saved estimate)
  - "combine, change_sd=100"    : same but with an essentially flat prior on the change
It also prints the single-trial bias of log tau by condition, because a bias that depends on
the true tau (e.g. + for short tau, - for long tau) turns directly into a bias in the change.

Run:  python step1_bias_check.py [--results results_step1_200reps]
Output: <results>/bias_breakdown.csv, <results>/bias_single_trial.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ece566_project as m      # noqa: E402
import step1_montecarlo as s1   # noqa: E402

COLS = {"alpha": ("a", "log_tau_a"), "beta": ("b", "log_tau_b")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "results_step1_200reps"))
    ap.add_argument("--model", default="full")
    args = ap.parse_args()

    rows, single = [], []
    for key in s1.CASES:
        tr = pd.read_csv(os.path.join(args.results, f"trials_{key}.csv"))
        rp = pd.read_csv(os.path.join(args.results, f"reps_{key}.csv"))
        tr = tr[tr.model == args.model]
        rp = rp[rp.model == args.model]
        for rhythm, (c, pname) in COLS.items():
            # single-trial bias by condition (stage A)
            for closed in [0, 1]:
                d = tr[tr.closed == closed]
                err = d[f"est_log_tau_{c}"] - d[f"true_log_tau_{c}"]
                single.append(dict(case=key, rhythm=rhythm, condition="closed" if closed else "open",
                                   true_tau_ms=1e3 * np.exp(d[f"true_log_tau_{c}"].mean()),
                                   bias_stageA=err.mean(), se=err.std(ddof=1) / np.sqrt(len(err))))
            out = {k: [] for k in ["truth", "saved", "diff_raw", "diff_B", "combine_0.7", "combine_100"]}
            for rep, g in tr.groupby("rep"):
                g = g.sort_values("trial")
                closed = g.closed.values.astype(float)
                theta_i = g[f"est_log_tau_{c}"].values
                var_i = g[f"sd_log_tau_{c}"].values ** 2
                # stage B: divide out the stage-1 prior, exactly as m.trial_summary does
                yB, vB = [], []
                for t_, v_ in zip(theta_i, var_i):
                    theta = np.zeros(8); cov = np.eye(8)
                    idx = 1 if rhythm == "alpha" else 4
                    theta[idx] = t_; cov[idx, idx] = v_
                    mu, var = m.trial_summary(theta, cov, idx, pname)
                    yB.append(mu); vB.append(var)
                yB, vB = np.array(yB), np.array(vB)
                r = rp[(rp.rep == rep) & (rp.rhythm == rhythm)].iloc[0]
                out["truth"].append(r.truth)
                out["saved"].append(r.est)
                out["diff_raw"].append(theta_i[closed == 1].mean() - theta_i[closed == 0].mean())
                out["diff_B"].append(yB[closed == 1].mean() - yB[closed == 0].mean())
                out["combine_0.7"].append(m.combine(yB, vB, closed, m.prior[pname], 0.7)[0])
                out["combine_100"].append(m.combine(yB, vB, closed, m.prior[pname], 100.0)[0])
            o = {k: np.array(v) for k, v in out.items()}
            row = dict(case=key, rhythm=rhythm, n=len(o["truth"]), true_ratio=float(np.exp(o["truth"][0])),
                       max_abs_diff_vs_saved=float(np.max(np.abs(o["combine_0.7"] - o["saved"]))))
            for k in ["saved", "diff_raw", "diff_B", "combine_0.7", "combine_100"]:
                e = o[k] - o["truth"]
                row[f"bias_{k}"] = e.mean()
                row[f"se_{k}"] = e.std(ddof=1) / np.sqrt(len(e))
            rows.append(row)

    bd = pd.DataFrame(rows)
    st = pd.DataFrame(single)
    bd.to_csv(os.path.join(args.results, "bias_breakdown.csv"), index=False)
    st.to_csv(os.path.join(args.results, "bias_single_trial.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(f"SINGLE-TRIAL BIAS of log tau ({args.model} model, stage A = posterior mode incl. prior)")
        print(st.round(3).to_string(index=False))
        print("\nBIAS OF THE ESTIMATED CHANGE, log units (se = Monte Carlo standard error)")
        cols = ["case", "rhythm", "true_ratio", "max_abs_diff_vs_saved"] + \
               [c for k in ["saved", "diff_raw", "diff_B", "combine_0.7", "combine_100"] for c in (f"bias_{k}", f"se_{k}")]
        print(bd[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
