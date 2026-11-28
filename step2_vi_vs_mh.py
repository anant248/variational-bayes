"""
ECE 566 project, Step 2: does the variational fit agree with MCMC? (Section 4.5)
Rahiya Rasheed and Anant Goyal

Plain idea
----------
For each of the 8 real trials (channel 23, eyes open 1-4, eyes closed 9-12) we get the
posterior of the model parameters three ways:
  Laplace : Gaussian centred at the posterior mode, width from the curvature (fit_map)
  VI      : best full-covariance Gaussian found by stochastic optimisation (fit_vi)
  MH      : random-walk Metropolis-Hastings, the slow "reference" answer (mh)
and compare means and SDs of log tau_alpha, log tau_beta, log B and chi.

Earlier spot check: VI's SDs for the background parameters (log B, chi) came out about
25% narrower than MH's on trial 1. Three diagnostics look for the cause:
  1. "careful VI": same algorithm with 4x the random draws per step and 2x the iterations.
     If the SDs widen, the narrowing was optimiser noise.
  2. "VI on a known Gaussian": run fit_vi on a target that IS exactly Gaussian (the Laplace
     approximation of that trial). The right answer is known, so any narrowing here is caused
     by the algorithm, not by the shape of the posterior.
  3. Shape of the MH posterior: skewness and excess kurtosis of each marginal. A Gaussian has
     0 and 0; heavy tails would make any Gaussian approximation too narrow.
MH effective sample sizes are also reported so we know the MH SDs are trustworthy.

Run (from a terminal):
    python step2_vi_vs_mh.py                 # all 8 trials, about 3-5 min with 8 workers
    python step2_vi_vs_mh.py --trials 1 9    # a subset

Outputs (in results_step2/):
    posterior_summary.csv   one row per trial x method x parameter: mean, sd
    diagnostics.csv         one row per trial x parameter: SD ratios, MH skew/kurtosis/ESS
    mh_chains.npz           MH chains thinned by 10 (for plots)
    run_info.json
"""

import argparse
import json
import os
import platform
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ece566_project as m  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

# parameters we report: name -> index in theta
PARAMS = {"log_tau_a": 1, "log_tau_b": 4, "log_B": 6, "chi": 7}


def ess(x):
    """Effective sample size of one chain (autocorrelations summed until the first negative one)."""
    x = np.asarray(x) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n] / (np.arange(n, 0, -1) * x.var())
    s = 0.0
    for k in range(1, n):
        if acf[k] < 0:
            break
        s += acf[k]
    return n / (1 + 2 * s)


def vi_on_gaussian(f, P, theta0, cov0, seed):
    """Run fit_vi with the target swapped for an exact Gaussian N(theta0, cov0).
    fit_vi looks up log_post and fit_map in the module at call time, so we swap them in
    temporarily (only inside this worker process) and put them back afterwards."""
    H = np.linalg.inv(cov0)
    orig_lp, orig_fit = m.log_post, m.fit_map
    try:
        m.log_post = lambda t, f_, P_: -0.5 * (t - theta0) @ H @ (t - theta0)
        m.fit_map = lambda f_, P_: (theta0.copy(), cov0.copy())
        m.rng = np.random.default_rng(seed)
        _, cov = m.fit_vi(f, P)
    finally:
        m.log_post, m.fit_map = orig_lp, orig_fit
    return cov


def one_trial(job):
    trial, freqs, P, seed = job
    t0 = time.time()
    out = {"trial": trial, "times": {}}

    s = time.time(); theta_l, cov_l = m.fit_map(freqs, P); out["times"]["laplace"] = time.time() - s

    m.rng = np.random.default_rng([seed, trial, 1])
    s = time.time(); mean_v, cov_v = m.fit_vi(freqs, P); out["times"]["vi"] = time.time() - s

    m.rng = np.random.default_rng([seed, trial, 2])
    s = time.time(); chain = m.mh(freqs, P, theta_l, cov_l); out["times"]["mh"] = time.time() - s

    m.rng = np.random.default_rng([seed, trial, 3])
    s = time.time(); mean_c, cov_c = m.fit_vi(freqs, P, iters=2000, n_draws=16)
    out["times"]["vi_careful"] = time.time() - s

    s = time.time(); cov_g = vi_on_gaussian(freqs, P, theta_l, cov_l, [seed, trial, 4])
    out["times"]["vi_gauss"] = time.time() - s

    out.update(theta_l=theta_l, cov_l=cov_l, mean_v=mean_v, cov_v=cov_v, chain=chain,
               mean_c=mean_c, cov_c=cov_c, cov_g=cov_g, seconds=time.time() - t0)
    return out


def report(out_dir):
    post = pd.read_csv(os.path.join(out_dir, "posterior_summary.csv"))
    dg = pd.read_csv(os.path.join(out_dir, "diagnostics.csv"))
    wide = post.pivot_table(index=["trial", "param"], columns="method", values=["mean", "sd"])
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\nPOSTERIOR MEAN and SD per trial (log units; chi has no units)")
        print(wide.round(3).to_string())
        print("\nDIAGNOSTICS per trial (SD ratios: 1.00 = same width as MH)")
        print(dg.round(2).to_string(index=False))
        print("\nAVERAGE over trials, per parameter")
        print(dg.groupby("param")[["sd_vi_over_mh", "sd_laplace_over_mh", "sd_vicareful_over_mh",
                                   "sd_vigauss_over_truth", "mean_diff_vi_mh_in_mh_sd",
                                   "mh_skew", "mh_excess_kurtosis", "mh_ess"]].mean().round(2).to_string())


def main():
    ap = argparse.ArgumentParser(description="Step 2: Laplace vs VI vs MH on the real trials")
    ap.add_argument("--trials", nargs="+", type=int, default=m.open_trials + m.closed_trials)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "results_step2"))
    ap.add_argument("--summarize-only", action="store_true", help="just print the tables from saved CSVs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.summarize_only:
        report(args.out)
        return
    workers = args.workers or min(len(args.trials), max(1, (os.cpu_count() or 2) - 1))

    t_start = time.time()
    data_file = os.path.join(HERE, m.data_file)
    print(f"Loading {data_file} ...")
    trials = m.load_channel(data_file, m.channel)
    use = m.open_trials + m.closed_trials
    pgs = [m.periodogram(trials[k - 1]) for k in use]
    freqs = pgs[0][0]
    scale = m.band_variance(*pgs[0])        # same scaling as Rahiya's Part 11 (trial 1 has variance 1)
    Ps = {k: P / scale for k, (_, P) in zip(use, pgs)}
    del trials

    jobs = [(k, freqs, Ps[k], args.seed) for k in args.trials]
    print(f"Fitting {len(jobs)} trials with {workers} workers "
          f"(Laplace, VI, MH, careful VI, VI on a known Gaussian; roughly 1-2 min per trial)...")
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(one_trial, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            results.append(r)
            el = time.time() - t_start
            print(f"  trial {r['trial']:2d} done ({r['seconds']:.0f} s: "
                  + ", ".join(f"{k} {v:.0f}s" for k, v in r["times"].items())
                  + f") | {i}/{len(jobs)}, {el / 60:.1f} min elapsed, "
                  f"about {el / i * (len(jobs) - i) / 60:.1f} min left", flush=True)
    results.sort(key=lambda r: r["trial"])

    rows, diag = [], []
    chains = {}
    for r in results:
        k = r["trial"]
        cond = "open" if k in m.open_trials else "closed"
        ch = r["chain"]
        chains[f"trial{k}"] = ch[::10]
        for name, i in PARAMS.items():
            x = ch[:, i]
            mh_mean, mh_sd = x.mean(), x.std(ddof=1)
            ests = {
                "laplace": (r["theta_l"][i], np.sqrt(r["cov_l"][i, i])),
                "vi": (r["mean_v"][i], np.sqrt(r["cov_v"][i, i])),
                "mh": (mh_mean, mh_sd),
                "vi_careful": (r["mean_c"][i], np.sqrt(r["cov_c"][i, i])),
            }
            for meth, (mu, sd) in ests.items():
                rows.append(dict(trial=k, condition=cond, method=meth, param=name, mean=mu, sd=sd))
            z = (x - mh_mean) / mh_sd
            diag.append(dict(
                trial=k, condition=cond, param=name,
                sd_vi_over_mh=ests["vi"][1] / mh_sd,
                sd_laplace_over_mh=ests["laplace"][1] / mh_sd,
                sd_vicareful_over_mh=ests["vi_careful"][1] / mh_sd,
                # VI on an exact Gaussian whose true SD is the Laplace SD: 1.0 means the optimiser is unbiased
                sd_vigauss_over_truth=np.sqrt(r["cov_g"][i, i]) / ests["laplace"][1],
                mean_diff_vi_mh_in_mh_sd=(ests["vi"][0] - mh_mean) / mh_sd,
                mh_skew=float(np.mean(z ** 3)),
                mh_excess_kurtosis=float(np.mean(z ** 4) - 3),
                mh_ess=ess(x)))

    post = pd.DataFrame(rows)
    dg = pd.DataFrame(diag)
    post.to_csv(os.path.join(args.out, "posterior_summary.csv"), index=False)
    dg.to_csv(os.path.join(args.out, "diagnostics.csv"), index=False)
    np.savez_compressed(os.path.join(args.out, "mh_chains.npz"), **chains)


    with open(os.path.join(args.out, "run_info.json"), "w") as fh:
        json.dump(dict(trials=args.trials, seed=args.seed, workers=workers, channel=m.channel,
                       vi_settings=dict(iters=1000, n_draws=4, lr=0.005),
                       vi_careful_settings=dict(iters=2000, n_draws=16, lr=0.005),
                       mh_steps=60000, mh_burn_in_fraction=1 / 6,
                       seconds_per_trial={r["trial"]: r["times"] for r in results},
                       minutes=round((time.time() - t_start) / 60, 1),
                       python=platform.python_version(), numpy=np.__version__,
                       finished=time.strftime("%Y-%m-%d %H:%M")), fh, indent=2)
    report(args.out)
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min. Results in {args.out}")


if __name__ == "__main__":
    main()
