# ECE 566 project: did the decay time change or the background?
# Rahiya Rasheed and Anant Goyal
#
# Single channel. Each recording = alpha rhythm + beta rhythm + 1/f background.
# Each rhythm is an AR(2) with decay time tau. We fit the model spectrum to the
# periodogram with the Whittle likelihood (4-45 Hz only), get a posterior for every
# parameter, and then compare eyes open vs eyes closed.
#
# Cells are marked with "# %%" so this runs as a notebook in VS Code / Jupyter.

# %% Part 0: settings
import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.signal import lfilter, firwin, filtfilt, hilbert, decimate

data_file = "Example_EEG.mat"
fs = 1000.0                 # sampling rate (Hz)
f_lo, f_hi = 4.0, 45.0      # fitting band, inside the 1-90 Hz recording filter
channel = 23                # channel number counting from 1
open_trials = [1, 2, 3, 4]        # eyes open, counting from 1
closed_trials = [9, 10, 11, 12]   # eyes closed
rng = np.random.default_rng(0)


# %% Part 1: load data and make periodograms
def load_channel(path, ch):
    X = loadmat(path)["Xcell"][0]          # 16 trials, each 61 x ~58000
    return [x[ch - 1].astype(float) for x in X]

def periodogram(x):
    # one-sided periodogram, scaled so its average equals the spectrum
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfftfreq(n, 1 / fs)
    P = (2 / (fs * n)) * np.abs(np.fft.rfft(x)) ** 2
    keep = (f >= f_lo) & (f <= f_hi)
    return f[keep], P[keep]

def band_variance(f, P):
    # variance inside the band = area under the periodogram
    return np.sum(P) * (f[1] - f[0])


# %% Part 2: model spectrum
# AR(2) rhythm: x_t = a1 x_{t-1} + a2 x_{t-2} + noise
# poles at radius rho = exp(-1/(fs*tau)) and angle 2*pi*f0/fs
def rhythm_spectrum(f, f0, tau, V):
    w = 2 * np.pi * f0 / fs
    rho = np.exp(-1 / (fs * tau))
    a1 = 2 * rho * np.cos(w)
    a2 = -rho ** 2
    # variance of an AR(2) with unit noise, so V is the rhythm's total variance
    var_unit = (1 - a2) / ((1 + a2) * ((1 - a2) ** 2 - a1 ** 2))
    q = V / var_unit                                   # noise variance
    lam = 2 * np.pi * f / fs
    A = 1 - a1 * np.exp(-1j * lam) - a2 * np.exp(-2j * lam)
    return 2 * q / (fs * np.abs(A) ** 2)

# 1/f background: level B at 10 Hz, slope chi
def background_spectrum(f, B, chi):
    return B * (f / 10) ** (-chi)


# %% Part 3: parameters and priors
# theta = [u_a, log tau_a, log V_a, u_b, log tau_b, log V_b, log B, chi]
# u_a, u_b are the frequencies on an unbounded scale (logistic), so alpha stays in
# 7.5-13 Hz and beta in 13.5-30 Hz. The bands don't overlap, so the rhythms can't swap.
alpha_band = (7.5, 13.0)
beta_band = (13.5, 30.0)

def logistic(u):
    return 1 / (1 + np.exp(-u))

def unpack(theta):
    p = {}
    p["f_a"] = alpha_band[0] + (alpha_band[1] - alpha_band[0]) * logistic(theta[0])
    p["tau_a"] = np.exp(theta[1])
    p["V_a"] = np.exp(theta[2])
    p["f_b"] = beta_band[0] + (beta_band[1] - beta_band[0]) * logistic(theta[3])
    p["tau_b"] = np.exp(theta[4])
    p["V_b"] = np.exp(theta[5])
    p["B"] = np.exp(theta[6])
    p["chi"] = theta[7]
    return p

def model_spectrum(f, theta):
    p = unpack(theta)
    return (rhythm_spectrum(f, p["f_a"], p["tau_a"], p["V_a"])
            + rhythm_spectrum(f, p["f_b"], p["tau_b"], p["V_b"])
            + background_spectrum(f, p["B"], p["chi"]))

# Priors. Recordings are scaled so the first recording has variance 1 in the band.
#   frequencies: standard bands (convention)
#   decay times and slope: from held-out data (trials 5-8 and 13-16 on the other
#     60 channels): median of those fits, SD = 2 x their robust spread (Part 3b)
#   powers and background level: stated ranges
prior = {
    "f_a": (10.0, 1.2),             # Hz, mean and SD
    "f_b": (20.0, 3.5),
    "log_tau_a": (np.log(0.149), 0.82),   # 149 ms
    "log_tau_b": (np.log(0.041), 0.56),   # 41 ms
    "log_V": (np.log(0.10), 1.15),        # rhythm power: about 1% to 100% of the variance
    "log_B": (np.log(1 / 41), 1.0),       # level of a flat spectrum with variance 1
    "chi": (0.91, 0.76),
}

def log_prior(theta):
    p = unpack(theta)
    lp = 0
    # frequencies: normal in Hz, plus the Jacobian of the logistic transform
    for u, name in [(theta[0], "f_a"), (theta[3], "f_b")]:
        m, s = prior[name]
        s_u = logistic(u)
        lp += -0.5 * ((p[name] - m) / s) ** 2 + np.log(s_u * (1 - s_u))
    for value, name in [(theta[1], "log_tau_a"), (theta[4], "log_tau_b"),
                        (theta[2], "log_V"), (theta[5], "log_V"),
                        (theta[6], "log_B"), (theta[7], "chi")]:
        m, s = prior[name]
        lp += -0.5 * ((value - m) / s) ** 2
    return lp

def theta_start():
    # starting point at the prior centres (frequencies at the band middles)
    return np.array([0, prior["log_tau_a"][0], prior["log_V"][0],
                     0, prior["log_tau_b"][0], prior["log_V"][0],
                     prior["log_B"][0], prior["chi"][0]])


# %% Part 3b (optional): how the decay-time and slope priors were found
# Fit every held-out recording, then take the median and 2 x robust spread.
# Slow (about 480 fits), so it's off by default.
def priors_from_heldout(path, analysed_channel, heldout_trials=(5, 6, 7, 8, 13, 14, 15, 16)):
    X = loadmat(path)["Xcell"][0]
    vals = {"log_tau_a": [], "log_tau_b": [], "chi": []}
    for ch in range(1, 62):
        if ch == analysed_channel:
            continue
        for k in heldout_trials:
            f, P = periodogram(X[k - 1][ch - 1].astype(float))
            P = P / band_variance(f, P)
            theta, _ = fit_map(f, P)
            vals["log_tau_a"].append(theta[1])
            vals["log_tau_b"].append(theta[4])
            vals["chi"].append(theta[7])
    for name, v in vals.items():
        v = np.array(v)
        med = np.median(v)
        robust_sd = 1.4826 * np.median(np.abs(v - med))
        print(name, "centre", round(med, 3), "prior SD", round(2 * robust_sd, 3))
    # note: for alpha decay I only kept fits where alpha was clearly present


# %% Part 4: Whittle likelihood and log posterior
# Each P/S is about Exponential(1), so log-likelihood = -sum(log S + P/S).
def log_post(theta, f, P):
    if np.any(np.abs(theta) > 40):
        return -np.inf
    S = model_spectrum(f, theta)
    if not np.all(np.isfinite(S)) or np.any(S <= 0):
        return -np.inf
    return -np.sum(np.log(S) + P / S) + log_prior(theta)

def grad(fun, theta, h=1e-5):
    # central differences, simple and good enough for 8 parameters
    g = np.zeros(len(theta))
    for i in range(len(theta)):
        tp = theta.copy(); tm = theta.copy()
        tp[i] += h; tm[i] -= h
        g[i] = (fun(tp) - fun(tm)) / (2 * h)
    return g

def hessian(fun, theta, h=1e-3):
    n = len(theta)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            pp = theta.copy(); pp[i] += h; pp[j] += h
            pm = theta.copy(); pm[i] += h; pm[j] -= h
            mp = theta.copy(); mp[i] -= h; mp[j] += h
            mm = theta.copy(); mm[i] -= h; mm[j] -= h
            H[i, j] = H[j, i] = (fun(pp) - fun(pm) - fun(mp) + fun(mm)) / (4 * h * h)
    return H


# %% Part 5: fit one recording (posterior mode + curvature)
# The curvature at the mode gives a quick Gaussian approximation (Laplace).
def fit_map(f, P):
    lp = lambda t: log_post(t, f, P)
    starts = [theta_start(),
              np.array([0.5, np.log(0.12), np.log(0.3), 0.2, np.log(0.04), np.log(0.1), np.log(1 / 41), 0.9]),
              np.array([-0.5, np.log(0.07), np.log(0.03), 0.5, np.log(0.04), np.log(0.2), np.log(1 / 41), 0.9])]
    best = None
    for t0 in starts:   # a few starts, keep the best
        r = minimize(lambda t: -lp(t), t0, method="L-BFGS-B", options={"maxiter": 3000})
        if best is None or r.fun < best.fun:
            best = r
    theta = best.x
    cov = np.linalg.inv(-hessian(lp, theta))
    return theta, cov

def fit_check(f, P, theta):
    # P/S should average 1 in every part of the band if the model fits
    R = P / model_spectrum(f, theta)
    parts = [(4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]
    return [round(R[(f >= a) & (f < b)].mean(), 2) for a, b in parts]


# %% Part 6: variational fit (full-covariance Gaussian)
# q(theta) = N(m, L L^T). Draw theta = m + L e with e ~ N(0, I) and climb the
# evidence lower bound:  ELBO = E[log p(theta, data)] + sum(log L_ii) + const.
# Gradients:  d/dm = E[g],  d/dL = lower(E[g e^T]) + diag(1/L_ii),  g = grad log p.
# Starts from the Laplace answer, which is already close.
def fit_vi(f, P, iters=1000, n_draws=4, lr=0.005):
    lp = lambda t: log_post(t, f, P)
    m, cov0 = fit_map(f, P)
    L = np.linalg.cholesky(cov0)
    scale = np.sqrt(np.diag(cov0))        # step sizes in units of each parameter's SD
    d = len(m)
    # Adam
    am = np.zeros(d); vm = np.zeros(d); aL = np.zeros((d, d)); vL = np.zeros((d, d))
    m_hist = []; L_hist = []
    for it in range(1, iters + 1):
        gm = np.zeros(d); gL = np.zeros((d, d))
        for _ in range(n_draws):
            e = rng.normal(size=d)
            g = grad(lp, m + L @ e)
            gm += g / n_draws
            gL += np.outer(g, e) / n_draws
        gL = np.tril(gL) + np.diag(1 / np.diag(L))
        gm = gm * scale; gL = gL * scale[:, None]
        am = 0.9 * am + 0.1 * gm; vm = 0.999 * vm + 0.001 * gm ** 2
        aL = 0.9 * aL + 0.1 * gL; vL = 0.999 * vL + 0.001 * gL ** 2
        step = lr * min(1, 3 * (1 - it / iters) + 0.05)     # shrink the step near the end
        m = m + step * scale * (am / (1 - 0.9 ** it)) / (np.sqrt(vm / (1 - 0.999 ** it)) + 1e-8)
        L = L + step * scale[:, None] * (aL / (1 - 0.9 ** it)) / (np.sqrt(vL / (1 - 0.999 ** it)) + 1e-8)
        if it > iters - 300:          # average the last iterations
            m_hist.append(m.copy()); L_hist.append(L.copy())
    m = np.mean(m_hist, 0); L = np.mean(L_hist, 0)
    return m, L @ L.T


# %% Part 7: Metropolis-Hastings check (reference for the variational fit)
def mh(f, P, start, cov, n_steps=60000):
    lp = lambda t: log_post(t, f, P)
    Lp = np.linalg.cholesky(cov * 2.38 ** 2 / len(start))   # standard random-walk scaling
    x = start.copy(); lx = lp(x)
    chain = np.zeros((n_steps, len(start))); accepted = 0
    for t in range(n_steps):
        y = x + Lp @ rng.normal(size=len(start))
        ly = lp(y)
        if np.log(rng.random()) < ly - lx:
            x, lx = y, ly; accepted += 1
        chain[t] = x
    print("MH acceptance rate:", round(accepted / n_steps, 2))
    return chain[n_steps // 6:]       # drop the first sixth as burn-in


# %% Part 8: combine trials, eyes open vs eyes closed
# Stage 1 gives each trial's log decay time with a variance. We divide out the
# stage-1 prior so what's left is that trial's likelihood for log tau.
# Stage 2: log tau_k = mu + delta*(closed) + trial wobble (SD sigma) + estimation error.
# mu is integrated exactly; delta and sigma on a grid.
def trial_summary(theta, cov, i, prior_name):
    m0, s0 = prior[prior_name]
    v = cov[i, i]
    prec = max(1 / v - 1 / s0 ** 2, 1e-6)
    mean = (theta[i] / v - m0 / s0 ** 2) / prec
    return mean, 1 / prec

delta_grid = np.linspace(-2.5, 2.5, 1001)
sigma_grid = np.linspace(0, 1.0, 101)

def combine(y, v, closed, mu_prior, change_sd=0.7, sigma_scale=0.15):
    # y, v: per-trial log tau and variance; closed: 0/1 for each trial
    m0, s0 = mu_prior
    logpost = np.zeros((len(sigma_grid), len(delta_grid)))
    for a, sig in enumerate(sigma_grid):
        w = 1 / (v + sig ** 2)
        r = y[None, :] - closed[None, :] * delta_grid[:, None]     # remove the change
        prec = 1 / s0 ** 2 + w.sum()
        mean = (m0 / s0 ** 2 + (r * w).sum(1)) / prec
        quad = (r ** 2 * w).sum(1) + m0 ** 2 / s0 ** 2 - prec * mean ** 2
        logpost[a] = (-0.5 * quad + 0.5 * np.log(w).sum() - 0.5 * np.log(prec * s0 ** 2)
                      - 0.5 * (delta_grid / change_sd) ** 2 - 0.5 * (sig / sigma_scale) ** 2)
    logpost -= logpost.max()
    p = np.exp(logpost).sum(0)
    p /= p.sum()
    cdf = np.cumsum(p)
    lo = delta_grid[np.searchsorted(cdf, 0.025)]
    hi = delta_grid[np.searchsorted(cdf, 0.975)]
    return (delta_grid * p).sum(), lo, hi

def decide(lo, hi, band=np.log(1.25)):
    if lo > 0 or hi < 0:
        return "changed"
    if -band < lo and hi < band:
        return "no change"
    return "unresolved"

def compare(Ps, freqs, closed, fitter=fit_map, change_sd=0.7):
    # Ps: list of periodograms (open trials first), already scaled
    summaries = {"alpha": [], "beta": []}
    for P in Ps:
        theta, cov = fitter(freqs, P)
        
        summaries["alpha"].append(trial_summary(theta, cov, 1, "log_tau_a"))
        summaries["beta"].append(trial_summary(theta, cov, 4, "log_tau_b"))
    out = {}
    for name, pname in [("alpha", "log_tau_a"), ("beta", "log_tau_b")]:
        y = np.array([s[0] for s in summaries[name]])
        v = np.array([s[1] for s in summaries[name]])
        out[name] = combine(y, v, closed, prior[pname], change_sd)
    return out


# %% Part 9: simulation
# Make a recording with known parameters: two AR(2) rhythms + 1/f background
# made by shaping white noise in frequency (so it really is 1/f).
def simulate(p, n=58001):
    x = np.zeros(n)
    for f0, tau, V in [(p["f_a"], p["tau_a"], p["V_a"]), (p["f_b"], p["tau_b"], p["V_b"])]:
        w = 2 * np.pi * f0 / fs
        rho = np.exp(-1 / (fs * tau))
        a1, a2 = 2 * rho * np.cos(w), -rho ** 2
        var_unit = (1 - a2) / ((1 + a2) * ((1 - a2) ** 2 - a1 ** 2))
        e = rng.normal(0, np.sqrt(V / var_unit), n + 5000)
        x += lfilter([1], [1, -a1, -a2], e)[5000:]     # drop the start-up part
    N = 4 * n
    F = np.fft.rfftfreq(N, 1 / fs)
    amp = np.zeros_like(F)
    amp[1:] = np.sqrt(p["B"] * (np.maximum(F[1:], 1.0) / 10) ** (-p["chi"]) * fs / 2)
    bg = np.fft.irfft(np.fft.rfft(rng.normal(size=N)) * amp, N)[n:2 * n]
    return x + bg

def run_simulation(base, cases, n_rep=20, n_trials=4, trial_wobble=0.0):
    # base: true parameters for eyes open; each case changes some of them for eyes closed
    for name, change in cases.items():
        flags = {"alpha": 0, "beta": 0}
        covered = {"alpha": 0, "beta": 0}
        for rep in range(n_rep):
            recs = []
            for cond in [0, 1]:
                for k in range(n_trials):
                    p = dict(base)
                    if cond == 1:
                        p.update(change(base))
                    # trial-to-trial variation in power, frequency, background, decay
                    p["V_a"] *= np.exp(0.3 * rng.normal()); p["V_b"] *= np.exp(0.3 * rng.normal())
                    p["f_a"] += 0.2 * rng.normal(); p["f_b"] += 0.3 * rng.normal()
                    p["B"] *= np.exp(0.1 * rng.normal()); p["chi"] += 0.1 * rng.normal()
                    p["tau_a"] *= np.exp(trial_wobble * rng.normal())
                    p["tau_b"] *= np.exp(trial_wobble * rng.normal())
                    recs.append(simulate(p))
            pgs = [periodogram(x) for x in recs]
            freqs = pgs[0][0]
            scale = band_variance(*pgs[0])
            Ps = [P / scale for _, P in pgs]
            closed = np.r_[np.zeros(n_trials), np.ones(n_trials)]
            res = compare(Ps, freqs, closed)
            truth = {"alpha": np.log(change(base).get("tau_a", base["tau_a"]) / base["tau_a"]),
                     "beta": np.log(change(base).get("tau_b", base["tau_b"]) / base["tau_b"])}
            for r in ["alpha", "beta"]:
                mean, lo, hi = res[r]
                flags[r] += decide(lo, hi) == "changed"
                covered[r] += lo < truth[r] < hi
        print(f"{name:32s} flagged: alpha {flags['alpha']}/{n_rep}, beta {flags['beta']}/{n_rep} | "
              f"interval covers truth: alpha {covered['alpha']}/{n_rep}, beta {covered['beta']}/{n_rep}")


# %% Part 10: harmonic check (is the beta peak a harmonic of alpha?)
# A harmonic's phase is locked to twice alpha's phase. Compare with a null made by
# shifting the beta signal in time, which breaks any real locking.
def harmonic_check(x, f_alpha, n_null=200):
    x = decimate(x, 4, ftype="fir", zero_phase=True)     # 250 Hz is plenty here
    fs2 = fs / 4
    def bandpass(sig, lo, hi):
        return filtfilt(firwin(501, [lo, hi], pass_zero=False, fs=fs2), 1, sig)
    za = hilbert(bandpass(x, f_alpha - 2, f_alpha + 2))
    zb = hilbert(bandpass(x, 2 * f_alpha - 4, 2 * f_alpha + 4))
    plv = lambda z: np.abs(np.mean(np.exp(1j * (np.angle(z) - 2 * np.angle(za)))))
    null = [plv(np.roll(zb, s)) for s in rng.integers(500, len(x) - 500, n_null)]
    return plv(zb), np.percentile(null, 95)


# %% Part 11: run everything
if __name__ == "__main__":

    # ---- real EEG ----
    trials = load_channel(data_file, channel)
    use = open_trials + closed_trials
    pgs = [periodogram(trials[k - 1]) for k in use]
    freqs = pgs[0][0]
    scale = band_variance(*pgs[0])
    Ps = [P / scale for _, P in pgs]

    print("single-trial fits, channel", channel)
    for k, P in zip(use, Ps):
        theta, cov = fit_map(freqs, P)
        p = unpack(theta)
        print(f"  trial {k:2d}: alpha {p['f_a']:.1f} Hz, {1e3 * p['tau_a']:.0f} ms | "
              f"beta {p['f_b']:.1f} Hz, {1e3 * p['tau_b']:.0f} ms | slope {p['chi']:.2f} | "
              f"fit check {fit_check(freqs, P, theta)}")

    closed = np.r_[np.zeros(len(open_trials)), np.ones(len(closed_trials))]
    res = compare(Ps, freqs, closed, fitter=fit_map)    # fitter=fit_vi for the variational fit (slower)
    for r in ["alpha", "beta"]:
        mean, lo, hi = res[r]
        print(f"{r} decay, closed vs open: x{np.exp(mean):.2f} "
              f"(95%: x{np.exp(lo):.2f} to x{np.exp(hi):.2f}) -> {decide(lo, hi)}")

    # same-condition control pairs: should almost never say "changed"
    print("control pairs (same condition):")
    for group in [open_trials, closed_trials]:
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = use.index(group[i]), use.index(group[j])
                r = compare([Ps[a], Ps[b]], freqs, np.array([0.0, 1.0]))
                print(f"  trials {group[i]:2d} vs {group[j]:2d}: alpha {decide(*r['alpha'][1:])}, beta {decide(*r['beta'][1:])}")

    # harmonic check on eyes-closed trials
    for k in closed_trials:
        theta, _ = fit_map(freqs, Ps[use.index(k)])
        locking, null95 = harmonic_check(trials[k - 1], unpack(theta)["f_a"])
        print(f"  trial {k}: 1:2 phase locking {locking:.3f} (null 95% {null95:.3f})")

    # ---- simulation ----
    # baseline from the fit to channel 23, trial 9
    theta9, _ = fit_map(freqs, Ps[use.index(9)])
    base = unpack(theta9)
    base["B"] *= scale; base["V_a"] *= scale; base["V_b"] *= scale     # back to data units
    cases = {
        "nothing changed": lambda b: {},
        "background x0.5, slope -0.2": lambda b: {"B": b["B"] * 0.5, "chi": b["chi"] - 0.2},
        "alpha decay x1.5": lambda b: {"tau_a": b["tau_a"] * 1.5},
        "alpha decay x2.5": lambda b: {"tau_a": b["tau_a"] * 2.5},
        "beta decay x1.5": lambda b: {"tau_b": b["tau_b"] * 1.5},
    }
    run_simulation(base, cases, n_rep=20)
    print("with trial-to-trial variation in decay time (SD 0.15):")
    run_simulation(base, {"nothing changed": lambda b: {}}, n_rep=20, trial_wobble=0.15)

# %%
