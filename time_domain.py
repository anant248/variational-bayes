# ECE 566 project, file 2 of 3: time domain
# Rahiya Rasheed and Anant Goyal
#
# Same question as file 1 (does alpha decay change from EO to EC?), but estimated from the
# voltage waveform instead of the spectrum. For each channel and condition we get the alpha
# decay time two ways:
#   CVA: pool past and future delay vectors over trials, do lagged PCA, then CVA. The decay
#        comes from the fitted state matrix's pole in 8-13.5 Hz:  tau = -1 / (fs log|pole|).
#   VAE: one encoder shared by all channels maps waveform features to a Gaussian posterior over
#        the same 9 parameters as file 1 (two damped rotations, AR(1) background, white floor).
#        The decoder is the Gaussian density of 48-sample waveform blocks.
# Both use exactly the trials and first halves that file 1 accepted (from its trial_log.csv).
# Second halves are only used to score the VAE. Spectral estimates never go into these fits;
# they are copied next to the time-domain ones so comparisons.py can line them up.
#
# Needs spectral_domain.py in the same folder, the raw .mat files, and file 1's results.
# Cells are marked with "# %%" so this runs as a notebook in VS Code / Jupyter.

# %% Part 0: settings
import os
for name in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[name] = "1"

import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import spectral_domain as sd

threadpool_limits(1)

data_dir = Path("Example_LEMON_Data")       # raw .mat files, same names as in file 1
spectral_results = Path("spectral_results")  # file 1's output folder, or a zip of it (e.g. ECE566_All_Results.zip)
run_id = None                                # only if the zip holds more than one run, e.g. "run_42acbd8eac8c"
out_dir = Path("time_results")
run_vae = True                               # False = CVA only
epochs = 60                                  # encoder training passes over all channels
refine_steps = 65                            # extra steps for each channel after training
vae_seed = 566

# CVA, in samples at 125 Hz
n_past, n_future, gap = 15, 15, 4     # 120 ms of past, 120 ms of future, 32 ms skipped between them
orders = (6, 8, 10)                   # main model order 8, checked against 6 and 10
keep_var = 0.98                       # lagged PCA keeps this much past variance (and at least 10 directions)
ridge_rel = 1e-7
same_hz, same_tau = 0.2, 0.10         # a pole counts if order 6 or 10 has one within 0.2 Hz and 10% decay time
alpha_band = (8.0, 13.5)

fs = sd.fs
eyes = sd.eyes


# %% Part 1: lagged PCA and CVA for one channel and condition
# With s the current sample, the past vector is (y_{s-1}, ..., y_{s-15}) and the future vector is
# (y_{s+4}, ..., y_{s+18}). No vector crosses a trial boundary: covariances are summed within
# trials and then pooled.
def delay_vectors(y):
    n = len(y) - n_past - gap - n_future + 1
    if n < 1:
        raise ValueError("segment too short for the past, gap and future")
    past = sliding_window_view(y, n_past)[:n, ::-1]                              # row t: y[t+14], ..., y[t]
    future = sliding_window_view(y, n_future)[n_past + gap:n_past + gap + n]       # row t: y[t+19], ..., y[t+33]
    return past, future


def lag_sums(y):
    # sums of past past', future future', future past' over one trial, added up in chunks of
    # 2048 time points (same order as our first version of this code, so the numbers match it exactly)
    past, future = delay_vectors(y - y.mean())
    spp = sff = sfp = 0.0
    for s in range(0, len(past), 2048):
        p = np.ascontiguousarray(past[s:s + 2048].T)
        f = np.ascontiguousarray(future[s:s + 2048].T)
        spp = spp + p @ p.T
        sff = sff + f @ f.T
        sfp = sfp + f @ p.T
    return spp, sff, sfp, len(past)


def cva_poles(trials):
    spp = sff = sfp = 0.0
    count = 0
    for y in trials:
        a, b, c, n = lag_sums(y)
        spp, sff, sfp, count = spp + a, sff + b, sfp + c, count + n
    spp, sff, sfp = spp / count, sff / count, sfp / count
    eps = np.finfo(float).eps

    # lagged PCA of the past vectors
    eigval, eigvec = np.linalg.eigh((spp + spp.T) * 0.5)
    eigval = np.maximum(eigval[::-1], 0.0)                 # largest first
    if not np.isfinite(eigval.sum()) or eigval.sum() <= 0:
        raise ValueError("no past variance")
    explained = np.cumsum(eigval) / eigval.sum()
    explained[-1] = 1.0
    k = max(orders[-1], int((explained < keep_var).sum()) + 1)
    past_rank = int((eigval > n_past * eps * eigval[0]).sum())
    W = eigvec[:, ::-1][:, :k]

    # CVA: whiten the past (in PCA coordinates) and the future, then SVD of the cross-covariance
    reduced = W.T @ spp @ W
    ridge = ridge_rel * np.trace(reduced) / k
    Lp = np.linalg.cholesky((reduced + reduced.T) * 0.5 + ridge * np.eye(k))
    Lf = np.linalg.cholesky((sff + sff.T) * 0.5 + ridge * np.eye(n_future))
    fp = sfp @ W
    H = np.linalg.solve(Lf, np.linalg.solve(Lp, fp.T).T)     # Lf^-1 fp Lp^-T
    U, s, _ = np.linalg.svd(H, full_matrices=False)
    cva_rank = min(past_rank, int((s > max(n_future, k) * eps * s[0]).sum()))

    # observability matrix (rows = future lags). Its shift structure gamma[1:] = gamma[:-1] A
    # gives the state matrix A, and the eigenvalues of A are the poles.
    gamma = (Lf @ U)[:, :orders[-1]] * np.sqrt(s[:orders[-1]])
    poles = {}
    for order in orders:
        g = gamma[:, :order]
        A, _, rank, _ = np.linalg.lstsq(g[:-1], g[1:], rcond=None)
        if rank == order and cva_rank >= order:
            poles[order] = np.linalg.eigvals(A)
    return poles, k, cva_rank


def mode_table(values):
    # one row per pole, conjugate pairs counted once
    rows = []
    for pole in values:
        radius = float(abs(pole))
        tol = 1e-9 * max(1.0, radius)
        if pole.imag < -tol:
            continue
        real = abs(pole.imag) <= tol
        kind = ("real (+)" if pole.real >= 0 else "real (-)") if real else "oscillatory"
        angle = (0.0 if pole.real >= 0 else np.pi) if real else abs(np.angle(pole))
        hz = float(angle * fs / (2 * np.pi))
        on_circle = abs(radius - 1.0) <= 64 * np.finfo(float).eps
        tau = -1.0 / (fs * np.log(radius)) if 0 < radius < 1 and not on_circle else np.nan
        rows.append(dict(kind=kind, freq_hz=hz, radius=radius, tau_s=tau,
                         near_line=bool(0 < sd.line_hz < fs / 2 and abs(hz - sd.line_hz) < 1.0)))
    return sorted(rows, key=lambda r: (r["kind"], r["freq_hz"], r["radius"]))


def recurring(primary, other):
    # which poles of the main order show up again at another order (same kind,
    # within same_hz and same_tau), matched one-to-one
    if not primary or not other:
        return set()
    f1, f2 = (np.array([r["freq_hz"] for r in rows]) for rows in (primary, other))
    t1, t2 = (np.array([r["tau_s"] for r in rows]) for rows in (primary, other))
    k1, k2 = (np.array([r["kind"] for r in rows]) for rows in (primary, other))
    distance = abs(f1[:, None] - f2)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = abs(t2[None, :] / t1[:, None] - 1.0)
    ok = (k1[:, None] == k2) & (distance <= same_hz) & np.isfinite(relative) & (relative <= same_tau)
    cost = distance / same_hz + relative / same_tau
    # a pair that doesn't qualify costs more than all qualifying pairs together
    i, j = linear_sum_assignment(np.where(ok, cost, 5.0 * (len(primary) + len(other) + 1)))
    return set(i[ok[i, j]])


def cva_alpha(trials):
    # decay is reported only when exactly one recurring oscillatory pole lands in 8-13.5 Hz
    poles, k, rank = cva_poles(trials)
    lower, main, upper = orders
    modes = mode_table(poles.get(main, []))
    hits = recurring(modes, mode_table(poles.get(lower, []))) | recurring(modes, mode_table(poles.get(upper, [])))
    found = [m for i, m in enumerate(modes)
             if m["kind"] == "oscillatory" and i in hits and np.isfinite(m["tau_s"]) and not m["near_line"]
             and alpha_band[0] <= m["freq_hz"] <= alpha_band[1]]
    mode = found[0] if len(found) == 1 else {}
    return dict(cva_candidates=len(found), cva_hz=mode.get("freq_hz", np.nan),
                cva_ms=1000 * mode.get("tau_s", np.nan), lag_pcs=k, cva_rank=rank)


# %% Part 2: waveform VAE, the decoder
# The 9 parameters x have the same bounds as file 1. The VAE works in unconstrained z with
#     x = low + (high - low) * sigmoid(offset + gain * z),   prior z ~ N(0, I).
# offset puts z = 0 at a typical value (center). gain sets the prior spread: dx/dz at z = 0 is
# 1.2 Hz for the alpha frequency, 0.7 for log alpha decay, and so on.
block = 48
lags = np.abs(np.arange(block)[:, None] - np.arange(block))      # |i - j| for a 48 x 48 Toeplitz matrix
low, high = sd.low, sd.high
center = np.array([10.5, np.log(0.15), np.log(0.25), 21, np.log(0.06), np.log(0.12),
                   np.log(0.03), np.log(0.5), np.log(0.13)])
fraction = (center - low) / (high - low)
offset = logit(fraction)
gain = np.array([1.2, 0.7, 1.4, 2, 0.65, 1.4, 0.9, 1.4, 1.4]) / ((high - low) * fraction * (1 - fraction))
D = len(low)
tril = np.tril_indices(D, -1)


def transform(z):
    # z -> x, and dx/dz
    s = expit(offset + gain * z)
    return low + (high - low) * s, (high - low) * gain * s * (1 - s)


def block_covariance(z):
    # 48 x 48 covariance of a block and its derivative in z. Same model as file 1 (rotation kernel):
    # g(k) = sum over rhythms of V exp(-k/(fs tau)) cos(2 pi f k / fs) + V_bg exp(-k/(fs tau_bg)) + V_white [k = 0]
    x, dx = transform(z)
    k = np.arange(block)[None, :] / fs        # lag in seconds
    ac = np.zeros((len(z), block))
    jac = np.zeros((len(z), block, D))
    for j in (0, 3):
        angle = 2 * np.pi * x[:, j, None] * k
        decay = k * np.exp(-x[:, j + 1, None])
        env = np.exp(x[:, j + 2, None] - decay)
        component = env * np.cos(angle)
        ac += component
        jac[:, :, j] = -env * np.sin(angle) * 2 * np.pi * k
        jac[:, :, j + 1] = component * decay
        jac[:, :, j + 2] = component
    decay = k * np.exp(-x[:, 6, None])
    bg = np.exp(x[:, 7, None] - decay)
    ac += bg
    white = np.exp(x[:, 8])
    ac[:, 0] += white
    jac[:, :, 6] = bg * decay
    jac[:, :, 7] = bg
    jac[:, 0, 8] = white
    return ac[:, lags], jac * dx[:, None, :]


def block_loss(z, scatter, counts, gradient=True):
    # Gaussian negative log density of all blocks, treating blocks as independent.
    # scatter = average outer product of the blocks, counts = number of blocks.
    K, jac = block_covariance(z)
    chol = np.linalg.cholesky(K)
    logdet = 2 * np.log(chol.diagonal(axis1=1, axis2=2)).sum(1)
    precision = np.linalg.inv(K)
    nll = 0.5 * counts * (logdet + (precision * scatter).sum((1, 2)) + block * np.log(2 * np.pi))
    if not gradient:
        return nll
    dK = 0.5 * counts[:, None, None] * (precision - precision @ scatter @ precision)
    # K is Toeplitz, so add up dK along each diagonal (off-diagonals appear twice)
    lag_grad = np.stack([dK.diagonal(i, 1, 2).sum(1) * (2 if i else 1) for i in range(block)], axis=1)
    return nll, np.einsum("bl,bld->bd", lag_grad, jac)


# %% Part 3: waveform VAE, encoder and training
class Adam:
    def __init__(self, params):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads, lr):
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= .9
            m += .1 * g
            v *= .999
            v += .001 * g * g
            p -= lr * (m / (1 - .9 ** self.t)) / (np.sqrt(v / (1 - .999 ** self.t)) + 1e-8)


def unpack(out):
    # encoder output -> posterior mean mu and lower-triangular factor L (covariance L L')
    mu = out[:, :D]
    s = expit(out[:, D:2 * D] - 2.)
    diag = .005 + s
    off = np.tanh(out[:, 2 * D:])
    L = np.zeros((len(out), D, D))
    L[:, np.arange(D), np.arange(D)] = diag
    L[:, tril[0], tril[1]] = .5 * off
    return mu, L, s * (1 - s), .5 * (1 - off ** 2)


def negative_elbo(out, scatter, counts, eps):
    # -ELBO with one antithetic pair of reparameterized draws (mu + L eps, mu - L eps),
    # KL to the standard normal prior in closed form
    mu, L, d_diag, d_off = unpack(out)
    shift = np.einsum("bij,bj->bi", L, eps)
    plus, g_plus = block_loss(mu + shift, scatter, counts)
    minus, g_minus = block_loss(mu - shift, scatter, counts)
    diag = L.diagonal(axis1=1, axis2=2)
    kl = .5 * ((mu ** 2).sum(1) + (L ** 2).sum((1, 2)) - D - 2 * np.log(diag).sum(1))
    g_mu = (g_plus + g_minus) / 2 + mu
    g_L = (g_plus - g_minus)[:, :, None] * eps[:, None, :] / 2 + L
    grads = np.concatenate([g_mu, (g_L.diagonal(axis1=1, axis2=2) - 1 / diag) * d_diag,
                            g_L[:, tril[0], tril[1]] * d_off], axis=1)
    return (plus + minus) / 2 + kl, grads


def fit_encoder(features, scatter, counts, epochs, refine, seed):
    # one-hidden-layer encoder (48 tanh units), trained on all channels and conditions together
    rng = np.random.default_rng(seed)
    feature_mean = features.mean(0)
    feature_scale = np.maximum(features.std(0), .02)
    X = (features - feature_mean) / feature_scale
    width = 48
    n_out = 2 * D + len(tril[0])
    W = rng.normal(0, .05, (X.shape[1], width))
    b = np.zeros(width)
    V = rng.normal(0, .01, (width, n_out))
    c = np.zeros(n_out)
    params = [W, b, V, c]
    opt = Adam(params)
    history = []
    for epoch in range(epochs):
        order = rng.permutation(len(X))
        losses = []
        for start in range(0, len(order), 32):
            ix = order[start:start + 32]
            h = np.tanh(X[ix] @ W + b)
            value, g = negative_elbo(h @ V + c, scatter[ix], counts[ix], rng.normal(size=(len(ix), D)))
            g /= len(ix) * block * np.mean(counts)        # same scale for every batch, keeps likelihood vs KL
            dh = (g @ V.T) * (1 - h * h)
            opt.step(params, [X[ix].T @ dh, dh.sum(0), h.T @ g, g.sum(0)], .003 / (1 + epoch / 80))
            losses.extend(value / (counts[ix] * block))
        history.append(float(np.mean(losses)))
        if (epoch + 1) % 10 == 0:
            print(f"VAE epoch {epoch + 1}/{epochs}, training loss per sample {history[-1]:.4f}", flush=True)
    out = np.tanh(X @ W + b) @ V + c
    # refine each channel's posterior directly, 24 at a time, starting from the encoder output
    for start in range(0, len(X), 24):
        rows = slice(start, start + 24)
        local = out[rows].copy()
        opt = Adam([local])
        for step in range(refine):
            _, g = negative_elbo(local, scatter[rows], counts[rows], rng.normal(size=(len(local), D)))
            opt.step([local], [g / (block * counts[rows, None])], .025 / (1 + step / 50))
        out[rows] = local
    mu, L, *_ = unpack(out)
    return mu, L, dict(W=W, b=b, V=V, c=c, feature_mean=feature_mean, feature_scale=feature_scale, loss=history)


def tau_draws(mu, L, seed, draws=3000):
    # posterior draws of alpha decay (ms). Only the alpha decay coordinate is needed.
    scale = np.linalg.norm(L[:, 1, :], axis=1)
    z = np.random.default_rng(seed).normal(size=(draws, len(mu)))
    z *= scale
    z += mu[:, 1]
    return 1000 * np.exp(low[1] + (high[1] - low[1]) * expit(offset[1] + gain[1] * z))


# %% Part 4: one recording, same trials and preprocessing as file 1
def block_scatter(trials):
    # average outer product of non-overlapping 48-sample blocks (trial centered, leftover dropped)
    total = np.zeros((block, block))
    count = 0
    for y in trials:
        y = y - y.mean()
        n = len(y) // block
        b = y[:n * block].reshape(n, block)
        total += b.T @ b
        count += n
    if count == 0:
        raise ValueError("no complete waveform blocks")
    return total / count, count


def check_spectrum(trials, saved, column):
    # our waveforms must give back the Welch spectra file 1 saved
    y, _, scale = sd.welch_spectra(trials)
    hz = sd.grid()[0]
    for c, ref in enumerate(saved):
        np.testing.assert_allclose(ref.hz, hz, atol=1e-9)
        tol = max(np.max(y[c]) * scale, 1e-100) * 1e-11
        np.testing.assert_allclose(y[c] * scale, ref[column], rtol=2e-7, atol=tol,
                                   err_msg=f"waveforms don't match the saved {column}. Check the file and its sampling rate.")


def recording_features(path, log, est, spectra):
    rates = log.raw_fs.unique()
    if len(rates) != 1:
        raise ValueError(f"more than one sampling rate for {path.name}")
    trials, raw_fs, _ = sd.load_trials(path, fallback_fs=float(rates[0]))
    if not np.isclose(raw_fs, rates[0]) or set(log.trial) != set(range(1, len(trials) + 1)):
        raise ValueError(f"sampling rate or trial numbers differ from file 1 for {path.name}")
    halves = [sd.preprocess_halves(x, raw_fs) for x in trials]
    del trials
    rows, features, train, test, n_train, n_test = [], [], [], [], [], []
    for ch in sorted(est.index.get_level_values("channel").unique()):
        history = log[log.channel == ch].sort_values("trial")
        if history.trial.duplicated().any() or len(history) != len(halves):
            raise ValueError(f"trial list doesn't match for {path.name} channel {ch}")
        saved = [spectra.get_group((path.name, ch, eye)).sort_values("hz") for eye in eyes]
        first, second = [[], []], [[], []]
        for r in history[history.included].itertuples():
            c = eyes.index(r.condition)
            a, b = [h[ch - 1] for h in halves[r.trial - 1]]
            if (len(a), len(b)) != (r.train_samples, r.test_samples):
                raise ValueError("preprocessing gives different trial lengths than file 1")
            first[c].append(a)
            second[c].append(b)
        check_spectrum(first, saved, "train_psd")
        check_spectrum(second, saved, "heldout_psd")
        for c, eye in enumerate(eyes):
            cva = cva_alpha(first[c])
            gram, n = block_scatter(first[c])
            gram_test, m = block_scatter(second[c])
            scale = gram.trace() / block
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("nonpositive block variance")
            gram /= scale                 # the VAE sees each channel in units of its training variance
            gram_test /= scale
            lag_cov = [gram.diagonal(i).mean() for i in range(1, block)]
            # CVA alpha enters the encoder only when it resolved, otherwise it is masked with zeros
            ok = cva["cva_candidates"] == 1
            extra = [float(ok), (cva["cva_hz"] - 10.5) / 2 if ok else 0.,
                     np.log(cva["cva_ms"] / 150.) if ok else 0., cva["cva_rank"] / 15]
            spec = est.loc[(ch, eye)]
            rows.append(dict(recording=path.name, channel=ch, condition=eye, n_trials=len(first[c]),
                             spectral_ms=spec.alpha_tau_ms, spectral_hz=spec.alpha_hz,
                             spectral_weak_alpha=spec.weak_alpha, training_variance=scale, **cva))
            features.append(lag_cov + extra)
            train.append(gram)
            test.append(gram_test)
            n_train.append(n)
            n_test.append(m)
    return pd.DataFrame(rows), [np.asarray(v) for v in (features, train, test, n_train, n_test)]


# %% Part 5: run every recording
def paired_ratios(df, draws):
    # EC / EO decay ratio per channel for each method. VAE interval from independent EO and EC draws.
    rows = []
    for (rec, ch), g in df.groupby(["recording", "channel"], sort=False):
        eo = g[g.condition == "EO"].iloc[0]
        ec = g[g.condition == "EC"].iloc[0]
        row = dict(recording=rec, channel=ch)
        for method in ["spectral", "cva", "vae"]:
            row[method + "_ratio"] = ec[method + "_ms"] / eo[method + "_ms"]
        if draws is not None:
            ratio = draws[:, ec.name] / draws[:, eo.name]
            row["vae_ratio_lo"], row["vae_ratio_hi"] = np.quantile(ratio, [.025, .975])
        rows.append(row)
    return pd.DataFrame(rows)


def run_time_domain():
    src = sd.Results(spectral_results, run_id)
    if src.settings["kernel"] != "rotation" or src.settings["analysis_hz"] != fs:
        raise ValueError("this file needs a 125 Hz rotation-kernel spectral run")
    log = src.csv("trial_log.csv")
    if not pd.api.types.is_bool_dtype(log.included):
        raise ValueError("expected True/False in trial_log.included")
    est = pd.concat([src.csv(f"{eye}/estimates.csv") for eye in eyes], ignore_index=True)
    spectra = pd.concat([src.csv(f"{eye}/spectra.csv.gz") for eye in eyes]).groupby(["recording", "channel", "condition"])
    if est.duplicated(["recording", "channel", "condition"]).any() or set(est.condition) != set(eyes):
        raise ValueError("spectral estimates are repeated or missing a condition")
    names = est.recording.unique()
    est = est.set_index(["recording", "channel", "condition"])
    if not est.xs("EO", level="condition").index.sort_values().equals(est.xs("EC", level="condition").index.sort_values()):
        raise ValueError("EO and EC spectral estimates cover different channels")
    for name in names:
        if Path(name).name != name or not (data_dir / name).is_file():
            raise FileNotFoundError(f"raw recording not in {data_dir}: {name}")
    out = out_dir
    out.mkdir(parents=True, exist_ok=True)
    print(f"spectral run {src.name} | output {out.resolve()}", flush=True)

    frames, arrays = [], []
    for i, name in enumerate(names, 1):
        print(f"[{i}/{len(names)}] {name}", flush=True)
        df, stats = recording_features(data_dir / name, log[log.recording == name], est.xs(name, level="recording"), spectra)
        frames.append(df)
        arrays.append(stats)
    df = pd.concat(frames, ignore_index=True)
    X, train, test, n_train, n_test = map(np.concatenate, zip(*arrays))

    df["vae_ms"] = np.nan
    draws = None
    if run_vae:
        mu, L, params = fit_encoder(X, train, n_train, epochs, refine_steps, vae_seed)
        draws = tau_draws(mu, L, vae_seed + 1)
        for q, col in [(.5, "vae_ms"), (.025, "vae_ms_lo"), (.975, "vae_ms_hi")]:
            df[col] = np.quantile(draws, q, axis=0)
        df["vae_hz"] = transform(mu)[0][:, 0]
        # second halves: Gaussian negative log density per sample, at the posterior mean
        df["vae_test_nll_per_sample_at_latent_mean"] = block_loss(mu, test, n_test, gradient=False) / (block * n_test)
        np.savez_compressed(out / "waveform_vae.npz", posterior_mean=mu, posterior_factor=L, **params)
    df.to_csv(out / "condition_estimates.csv", index=False)
    for eye in eyes:
        df[df.condition == eye].to_csv(out / f"{eye}_estimates.csv", index=False)
    pairs = paired_ratios(df, draws)
    pairs.to_csv(out / "paired_channels.csv", index=False)
    meta = dict(spectral_run=src.name, recordings=len(names), pairs=len(pairs), seed=vae_seed, epochs=epochs,
                refine=refine_steps, vae_enabled=run_vae, block_length=block, orders=list(orders))
    (out / "completed.json").write_text(json.dumps(meta, indent=2))

    for eye in eyes:
        d = df[df.condition == eye]
        print(f"{eye}: CVA resolved alpha in {d.cva_ms.notna().sum()} of {len(d)} channels")
    print(f"done: {out.resolve()}")
    return df, pairs


# %% Part 6: run
if __name__ == "__main__":
    run_time_domain()
