"""
ECE 566 project, Step 1: control model + Monte Carlo study (objective i)
Rahiya Rasheed and Anant Goyal

Plain idea
----------
Make fake EEG where we KNOW the true decay times, fit it with
  (a) the full model:    alpha + beta + 1/f background  (Rahiya's fit_map), and
  (b) the control model: alpha + beta + flat white noise (background slope fixed at 0),
then score how often each one gets the eyes-closed vs eyes-open change wrong.
Both models are fitted to exactly the same fake recordings, so the comparison is fair.

Run (from a terminal, in the folder with ece566_project.py and Example_EEG.mat)
-----------------------------------------------------------------------------
    python step1_montecarlo.py --reps 20      # quick check
    python step1_montecarlo.py --reps 200     # the run for the report
Options: --cases, --workers, --seed, --skip-real, --summarize-only  (python step1_montecarlo.py -h)

Needs: numpy, scipy, pandas, and ece566_project.py whose compare() takes a `fitter` argument.

Outputs (in results_step1_<reps>reps/)
---------------------------------------
  base_parameters.json            true parameters used for the simulation (from trial 9)
  real_data_full_vs_control.csv   eyes closed vs open on the real data, both models
  reps_<case>.csv                 one row per repeat x model x rhythm (the raw results)
  trials_<case>.csv               one row per simulated trial x model (single-trial fits, for Step 3)
  summary.csv                     bias / SD / RMSE / flag rates / coverage per case, model, rhythm
  run_info.json                   settings, run time, failures
"""

import argparse
import glob
import inspect
import json
import os
import platform
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ece566_project as m  # noqa: E402  (Rahiya's script; importing it does not run Part 11)

# scipy warns "invalid value encountered in subtract" when the optimizer briefly tries a
# point where the model is undefined. It is harmless, so hide it to keep the output readable.
warnings.filterwarnings("ignore", category=RuntimeWarning, module="scipy.optimize")


# =============================================================================
# Settings
# =============================================================================
N_TRIALS = 4  # simulated trials per condition, same as the real data (4 open + 4 closed)

# How eyes-closed differs from eyes-open in each simulated case.
#   changes: parameter -> ("mul", factor) or ("add", amount), applied to the eyes-open values
#   wobble:  trial-to-trial SD of log decay time (0 = every trial in a condition has the same tau)
CASES = {
    # Experiment 1: background changes, decay fixed -> any "changed" call is a false alarm
    "none":       dict(label="nothing changed", changes={}, wobble=0.0),
    "background": dict(label="background x0.5, slope -0.2",
                       changes={"B": ("mul", 0.5), "chi": ("add", -0.2)}, wobble=0.0),
    # Experiment 2: decay changes, background fixed -> "changed" on that rhythm is a detection
    "alpha1.25":  dict(label="alpha decay x1.25", changes={"tau_a": ("mul", 1.25)}, wobble=0.0),
    "alpha1.5":   dict(label="alpha decay x1.5", changes={"tau_a": ("mul", 1.5)}, wobble=0.0),
    "alpha2.5":   dict(label="alpha decay x2.5", changes={"tau_a": ("mul", 2.5)}, wobble=0.0),
    "beta1.5":    dict(label="beta decay x1.5", changes={"tau_b": ("mul", 1.5)}, wobble=0.0),
    # Extra check: decay varies from trial to trial but the average does not change
    "wobble":     dict(label="nothing changed, decay varies by trial", changes={}, wobble=0.15),
}

# Trial-to-trial variation in the other parameters (same values as Rahiya's run_simulation)
SD_LOG_POWER = 0.3      # rhythm power
SD_F_ALPHA, SD_F_BETA = 0.2, 0.3   # Hz
SD_LOG_B, SD_CHI = 0.1, 0.1        # background level and slope


# =============================================================================
# Control model: rhythms + flat (white-noise) background
# =============================================================================
# With the slope chi fixed at 0, G(f) = B is flat, i.e. white noise. So the control
# model is the full model with its last parameter pinned to 0: 7 free parameters
# [u_a, log tau_a, log V_a, u_b, log tau_b, log V_b, log B]. The decay times sit at
# positions 1 and 4 in both models, so Rahiya's trial_summary/combine work unchanged.
# (The slope prior is evaluated at 0, which only adds a constant.)

def log_post_control(tc, f, P):
    return m.log_post(np.append(tc, 0.0), f, P)


# same three starting points as fit_map, without the slope
CONTROL_STARTS = [
    m.theta_start()[:7],
    np.array([0.5, np.log(0.12), np.log(0.3), 0.2, np.log(0.04), np.log(0.1), np.log(1 / 41)]),
    np.array([-0.5, np.log(0.07), np.log(0.03), 0.5, np.log(0.04), np.log(0.2), np.log(1 / 41)]),
]


def fit_map_control(f, P):
    """Posterior mode + Laplace covariance for the control model (mirrors fit_map)."""
    lp = lambda t: log_post_control(t, f, P)
    best = None
    for t0 in CONTROL_STARTS:
        r = minimize(lambda t: -lp(t), t0, method="L-BFGS-B", options={"maxiter": 3000})
        if best is None or r.fun < best.fun:
            best = r
    theta = best.x
    cov = np.linalg.inv(-m.hessian(lp, theta))
    return theta, cov


MODELS = {"full": m.fit_map, "control": fit_map_control}


def recorded(fitter, store):
    """Wrap a fitter so every single-trial fit is also saved (no extra fitting)."""
    def fit_and_keep(f, P):
        theta, cov = fitter(f, P)
        store.append((theta, cov))
        return theta, cov
    return fit_and_keep


# =============================================================================
# One simulated repeat: 4 open + 4 closed fake recordings, fitted by both models
# =============================================================================
def apply_changes(p, changes):
    p = dict(p)
    for name, (op, val) in changes.items():
        p[name] = p[name] * val if op == "mul" else p[name] + val
    return p


def vary_trial(p, wobble):
    """Random trial-to-trial differences, as in Rahiya's run_simulation."""
    p = dict(p)
    p["V_a"] *= np.exp(SD_LOG_POWER * m.rng.normal())
    p["V_b"] *= np.exp(SD_LOG_POWER * m.rng.normal())
    p["f_a"] += SD_F_ALPHA * m.rng.normal()
    p["f_b"] += SD_F_BETA * m.rng.normal()
    p["B"] *= np.exp(SD_LOG_B * m.rng.normal())
    p["chi"] += SD_CHI * m.rng.normal()
    p["tau_a"] *= np.exp(wobble * m.rng.normal())
    p["tau_b"] *= np.exp(wobble * m.rng.normal())
    return p


def one_repeat(case_key, rep, base, seed):
    # Each repeat gets its own random stream, so results are the same whether
    # the repeats run one after another or in parallel.
    m.rng = np.random.default_rng([seed, list(CASES).index(case_key), rep])
    case = CASES[case_key]
    closed_p = apply_changes(base, case["changes"])

    recs, truths = [], []
    for p0 in [base] * N_TRIALS + [closed_p] * N_TRIALS:   # open trials first, then closed
        p = vary_trial(p0, case["wobble"])
        recs.append(m.simulate(p))
        truths.append(p)

    pgs = [m.periodogram(x) for x in recs]
    freqs = pgs[0][0]
    scale = m.band_variance(*pgs[0])
    Ps = [P / scale for _, P in pgs]
    closed = np.r_[np.zeros(N_TRIALS), np.ones(N_TRIALS)]
    true_change = {"alpha": np.log(closed_p["tau_a"] / base["tau_a"]),
                   "beta": np.log(closed_p["tau_b"] / base["tau_b"])}

    rep_rows, trial_rows = [], []
    for model_name, fitter in MODELS.items():
        store = []
        res = m.compare(Ps, freqs, closed, fitter=recorded(fitter, store))
        for rhythm in ["alpha", "beta"]:
            est, lo, hi = res[rhythm]
            rep_rows.append(dict(case=case_key, model=model_name, rhythm=rhythm, rep=rep,
                                 truth=true_change[rhythm], est=est, lo=lo, hi=hi,
                                 decision=m.decide(lo, hi)))
        for k, ((theta, cov), p) in enumerate(zip(store, truths)):
            d = np.diag(cov)
            sd = np.sqrt(np.where(d > 0, d, np.nan))
            full = model_name == "full"
            trial_rows.append(dict(
                case=case_key, model=model_name, rep=rep, trial=k + 1, closed=int(k >= N_TRIALS),
                true_log_tau_a=np.log(p["tau_a"]), est_log_tau_a=theta[1], sd_log_tau_a=sd[1],
                true_log_tau_b=np.log(p["tau_b"]), est_log_tau_b=theta[4], sd_log_tau_b=sd[4],
                true_chi=p["chi"], est_chi=theta[7] if full else 0.0, sd_chi=sd[7] if full else np.nan))
    return rep_rows, trial_rows


def run_job(job):
    case_key, rep, base, seed = job
    try:
        return rep, one_repeat(case_key, rep, base, seed), None
    except Exception as e:  # keep going if one repeat fails; it is counted and reported
        return rep, ([], []), f"{type(e).__name__}: {e}"


# =============================================================================
# Real data and true parameters
# =============================================================================
def load_real(data_file):
    trials = m.load_channel(data_file, m.channel)
    use = m.open_trials + m.closed_trials
    pgs = [m.periodogram(trials[k - 1]) for k in use]
    freqs = pgs[0][0]
    scale = m.band_variance(*pgs[0])
    Ps = [P / scale for _, P in pgs]
    return use, freqs, Ps, scale


def base_parameters(use, freqs, Ps, scale):
    """True eyes-open parameters for the simulation: the fit to trial 9 (as in Rahiya's script)."""
    theta9, _ = m.fit_map(freqs, Ps[use.index(9)])
    base = {k: float(v) for k, v in m.unpack(theta9).items()}
    base["B"] *= scale; base["V_a"] *= scale; base["V_b"] *= scale   # back to data units
    return base


def real_data_comparison(freqs, Ps):
    closed = np.r_[np.zeros(len(m.open_trials)), np.ones(len(m.closed_trials))]
    rows = []
    for model_name, fitter in MODELS.items():
        res = m.compare(Ps, freqs, closed, fitter=fitter)
        for rhythm in ["alpha", "beta"]:
            est, lo, hi = res[rhythm]
            rows.append(dict(model=model_name, rhythm=rhythm, ratio=np.exp(est),
                             ci_low=np.exp(lo), ci_high=np.exp(hi), decision=m.decide(lo, hi)))
    return pd.DataFrame(rows)


# =============================================================================
# Summary
# =============================================================================
def summarize(out_dir):
    files = sorted(glob.glob(os.path.join(out_dir, "reps_*.csv")))
    if not files:
        print("No reps_*.csv files found in", out_dir)
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["err"] = df.est - df.truth                       # error in log tau change
    df["covered"] = (df.lo < df.truth) & (df.truth < df.hi)
    s = (df.groupby(["case", "model", "rhythm"])
           .agg(n=("rep", "size"),
                true_ratio=("truth", lambda t: np.exp(t.iloc[0])),
                est_ratio=("est", lambda e: np.exp(e.mean())),
                bias=("err", "mean"),
                sd=("est", "std"),
                rmse=("err", lambda e: np.sqrt((e ** 2).mean())),
                flagged=("decision", lambda d: (d == "changed").mean()),
                said_no_change=("decision", lambda d: (d == "no change").mean()),
                unresolved=("decision", lambda d: (d == "unresolved").mean()),
                coverage=("covered", "mean"))
           .reset_index())
    s["flagged_means"] = np.where(np.isclose(s.true_ratio, 1.0), "false alarm", "detection")
    s["label"] = s.case.map(lambda k: CASES[k]["label"] if k in CASES else k)
    order = {k: i for i, k in enumerate(CASES)}
    s = (s.assign(_c=s.case.map(order), _m=s.model.map({"full": 0, "control": 1}),
                  _r=s.rhythm.map({"alpha": 0, "beta": 1}))
           .sort_values(["_c", "_r", "_m"]).drop(columns=["_c", "_m", "_r"]))
    s.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    cols = ["label", "rhythm", "model", "n", "true_ratio", "est_ratio", "bias", "sd", "rmse",
            "flagged", "flagged_means", "said_no_change", "unresolved", "coverage"]
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("\nSUMMARY (bias, sd, rmse are in log units; ratios are eyes closed / eyes open)")
        print(s[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return s


# =============================================================================
# Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Step 1: control model + Monte Carlo study")
    ap.add_argument("--reps", type=int, default=20, help="repeats per case (20 for a check, 200 for the report)")
    ap.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES),
                    help="which cases to run (default: all)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="parallel processes (default: CPU cores - 1; use 1 if you get errors)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=None, help="path to Example_EEG.mat")
    ap.add_argument("--out", default=None, help="output folder (default: results_step1_<reps>reps)")
    ap.add_argument("--skip-real", action="store_true", help="skip the real-data full vs control comparison")
    ap.add_argument("--summarize-only", action="store_true", help="just rebuild summary.csv from saved results")
    args = ap.parse_args()

    out_dir = args.out or os.path.join(HERE, f"results_step1_{args.reps}reps")
    os.makedirs(out_dir, exist_ok=True)
    if args.summarize_only:
        summarize(out_dir)
        return

    if "fitter" not in inspect.signature(m.compare).parameters:
        sys.exit("compare() in ece566_project.py needs a `fitter` argument: "
                 "def compare(Ps, freqs, closed, fitter=fit_map, change_sd=0.7)")

    data_file = args.data or m.data_file
    if not os.path.exists(data_file) and os.path.exists(os.path.join(HERE, data_file)):
        data_file = os.path.join(HERE, data_file)

    t_start = time.time()
    print(f"Loading real data ({data_file}) and fitting trial 9 for the true parameters...")
    use, freqs, Ps, scale = load_real(data_file)
    base = base_parameters(use, freqs, Ps, scale)
    with open(os.path.join(out_dir, "base_parameters.json"), "w") as fh:
        json.dump({**base, "tau_a_ms": 1e3 * base["tau_a"], "tau_b_ms": 1e3 * base["tau_b"]}, fh, indent=2)
    print(f"  true eyes-open values: alpha {base['f_a']:.1f} Hz, tau {1e3 * base['tau_a']:.0f} ms | "
          f"beta {base['f_b']:.1f} Hz, tau {1e3 * base['tau_b']:.0f} ms | slope {base['chi']:.2f}")

    if not args.skip_real:
        print("\nREAL DATA, eyes closed vs open, full model vs control model:")
        real = real_data_comparison(freqs, Ps)
        real.to_csv(os.path.join(out_dir, "real_data_full_vs_control.csv"), index=False)
        for _, r in real.iterrows():
            print(f"  {r.model:7s} {r.rhythm:5s} decay x{r.ratio:.2f} "
                  f"(95%: x{r.ci_low:.2f} to x{r.ci_high:.2f}) -> {r.decision}")

    print(f"\nSIMULATION: {args.reps} repeats x {len(args.cases)} cases, {args.workers} worker(s)")
    pool = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    failures = []
    try:
        for key in args.cases:
            t_case = time.time()
            jobs = [(key, rep, base, args.seed) for rep in range(args.reps)]
            results = []
            step = max(1, args.reps // 10)
            it = (as_completed([pool.submit(run_job, j) for j in jobs]) if pool
                  else (run_job(j) for j in jobs))
            for i, item in enumerate(it, 1):
                rep, (rep_rows, trial_rows), err = item.result() if pool else item
                if err:
                    failures.append(dict(case=key, rep=rep, error=err))
                results.append((rep, rep_rows, trial_rows))
                if i % step == 0 or i == args.reps:
                    el = time.time() - t_case
                    print(f"  [{CASES[key]['label']}] {i}/{args.reps} done, "
                          f"{el / 60:.1f} min, about {el / i * (args.reps - i) / 60:.1f} min left in this case")
            results.sort(key=lambda r: r[0])
            pd.DataFrame([row for _, rr, _ in results for row in rr]).to_csv(
                os.path.join(out_dir, f"reps_{key}.csv"), index=False)
            pd.DataFrame([row for _, _, tr in results for row in tr]).to_csv(
                os.path.join(out_dir, f"trials_{key}.csv"), index=False)
    finally:
        if pool:
            pool.shutdown()

    summarize(out_dir)
    if failures:
        print(f"\n{len(failures)} repeat(s) failed and were skipped:")
        for f in failures[:10]:
            print("  ", f)
    with open(os.path.join(out_dir, "run_info.json"), "w") as fh:
        json.dump(dict(reps=args.reps, cases=args.cases, seed=args.seed, workers=args.workers,
                       n_trials_per_condition=N_TRIALS, minutes=round((time.time() - t_start) / 60, 1),
                       failures=failures, python=platform.python_version(), numpy=np.__version__,
                       finished=time.strftime("%Y-%m-%d %H:%M")), fh, indent=2)
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min. Results in {out_dir}")


if __name__ == "__main__":
    main()
