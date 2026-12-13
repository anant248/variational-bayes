# ECE 566 project, file 1 of 3: spectral domain
# Rahiya Rasheed and Anant Goyal
#
# Question: when the eyes close, does the alpha decay time change, or does the background change?
#
# Every channel of every recording is fit on its own. Each trial is cut in half:
# first halves are used for fitting, second halves only for checking prediction.
# Model for one channel:
#     alpha rhythm + beta rhythm (damped oscillators) + background (AR(1)) + white floor
# We fit its expected Welch spectrum to the measured Welch spectrum over 4-40 Hz.
# EO and EC are fit together, in four versions that differ in what the two conditions share:
#     M0: alpha decay and background shared    M1: only alpha decay shared
#     M2: only background shared               M3: nothing shared
# M1 vs M3 asks whether alpha decay changed, M2 vs M3 whether the background changed.
#
# Results go to out_dir. time_domain.py and comparisons.py read them.
# Cells are marked with "# %%" so this runs as a notebook in VS Code / Jupyter.
# With n_jobs > 1, run it from a terminal: python spectral_domain.py

# %% Part 0: settings
import os
for name in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[name] = "1"      # one thread per process, we run channels in parallel instead

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat, whosmat
from scipy.linalg import solve_discrete_lyapunov, toeplitz
from scipy.optimize import least_squares, nnls
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

threadpool_limits(1)

data_dir = Path("Example_LEMON_Data")   # folder of .mat files (searched recursively), or one .mat file
mat_variable = "Xcell"                  # 1 x n_trials cell, each cell is channels x samples
raw_fs_fallback = 1000.0                # raw rate (Hz) if the .mat file has none stored. Our run used 1000
condition_csv = None                    # optional csv with recording, trial, condition. Default: trials 1-8 EO, 9-16 EC
out_dir = Path("spectral_results")
n_jobs = 4                              # worker processes, one channel per job
kernel = "rotation"                     # oscillator covariance, "rotation" or "ar2" (sensitivity check)
n_boot = 0                              # bootstrap draws per test per channel, 0 = fits only
seed = 20261208

fs = 125.0                  # analysis sampling rate after resampling (Hz)
line_hz = 50.0              # extra notch filter here, 0 to skip
edge_trim_s = 0.5           # seconds cut from both ends of each half after filtering
welch_s = 4.0               # Welch window (s), Hann, 50% overlap
fit_band = (4.0, 40.0)      # fitted frequencies (Hz)
line_guard_hz = 1.0         # bins this close to line_hz are left out

run_eeg = True              # Part 8: all recordings
run_simulation = False      # Part 10: four simulated cases with known truth
sim_trials, sim_seconds, sim_repeats, sim_boot = 8, 29.0, 1, 199
run_checks = False          # Part 11: math checks and the frequency-spread example

eyes = ["EO", "EC"]
models = ["M0", "M1", "M2", "M3"]

# 9 parameters per condition. Frequencies in Hz; time constants (s) and variances on the log scale.
param_names = ["alpha_hz", "alpha_tau", "alpha_var", "beta_hz", "beta_tau", "beta_var",
               "background_tau", "background_var", "white_var"]
low = np.array([8.0, np.log(0.025), -14.0, 16.0, np.log(0.015), -14.0, np.log(0.002), -14.0, -14.0])
high = np.array([13.5, 0.0, 3.0, 26.0, np.log(0.5), 3.0, np.log(0.2), 4.0, 3.0])
var_idx = [2, 5, 7, 8]      # alpha, beta, background and white variances

# parameters that EO and EC share in each model
shared = {"M0": (1, 6, 7), "M1": (1,), "M2": (6, 7), "M3": ()}
# what we test -> the restricted model compared with M3
targets = {"decay": "M1", "background": "M2"}

# column names used in the output tables
ratio_of = {"tau_ratio": "alpha_tau_ms", "bg_tau_ratio": "background_tau_ms",
            "bg_power_ratio": "background_band_power", "bg_variance_ratio": "background_variance",
            "alpha_power_ratio": "alpha_variance", "beta_tau_ratio": "beta_tau_ms",
            "white_variance_ratio": "white_variance"}
spectra_cols = ["train_psd", "heldout_psd", "model", "alpha", "beta", "background", "white"]
trial_cols = ["recording", "channel", "condition", "trial", "raw_fs", "rate_source",
              "train_samples", "test_samples", "included", "trial_peak_hz", "reason"]


# %% Part 1: load recordings and preprocess
rate_names = {"fs", "srate", "sfreq", "fsample", "samplerate", "sample_rate", "samplingrate", "sampling_rate"}

def load_trials(path, fallback_fs=None):
    # Returns the trials (each channels x samples), the raw sampling rate, and where the rate came from.
    path = Path(path)
    with open(path, "rb") as f:
        header = f.read(128)
    if header.startswith(b"MATLAB 7.3 MAT-file") or header.startswith(b"\x89HDF\r\n\x1a\n"):
        import h5py                       # MATLAB v7.3 files are HDF5
        with h5py.File(path) as h:
            rates = [np.asarray(h[k][()]).squeeze() for k in h.keys() if k.lower() in rate_names]
            refs = h[mat_variable][()]
            if h5py.check_dtype(ref=refs.dtype) is None or refs.ndim != 2 or 1 not in refs.shape:
                raise ValueError("expected a MATLAB cell vector")
            trials = [h[r][()].T for r in refs.T.ravel(order="F")]
    else:
        names = [k for k, _, _ in whosmat(path)]
        if mat_variable not in names:
            raise KeyError(f"{mat_variable} is not in {path.name}")
        data = loadmat(path, variable_names=[mat_variable] + [k for k in names if k.lower() in rate_names])
        rates = [np.asarray(data[k]).squeeze() for k in names if k.lower() in rate_names]
        cells = data[mat_variable]
        if cells.dtype != object or cells.ndim != 2 or 1 not in cells.shape:
            raise ValueError("expected a MATLAB cell vector, one matrix per trial")
        trials = list(cells.ravel(order="F"))

    if rates:
        values = [float(r) for r in rates if r.size == 1]
        if len(values) != len(rates) or not np.allclose(values, values[0]):
            raise ValueError(f"conflicting sampling rates in {path.name}")
        raw_fs, source = values[0], "MAT metadata"
    elif fallback_fs is not None:
        raw_fs, source = float(fallback_fs), "configured fallback"
    else:
        raise ValueError(f"no sampling rate in {path.name}, set raw_fs_fallback")
    if not np.isfinite(raw_fs) or raw_fs <= 0:
        raise ValueError(f"invalid sampling rate in {path.name}")

    out = []
    for x in trials:
        if x.ndim != 2 or not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x):
            raise ValueError("each trial should be a real channels x samples matrix")
        out.append(x if x.shape[0] <= x.shape[1] else x.T)     # channels go in rows
    if not out or len({x.shape[0] for x in out}) != 1:
        raise ValueError("no trials, or the number of channels changes between trials")
    return out, raw_fs, source


def preprocess_halves(x, raw_fs):
    # Cut the raw trial in half first, then resample, notch and trim each half on its own,
    # so no filter mixes the two halves.
    if fs > raw_fs:
        raise ValueError("the raw rate is below the analysis rate")
    ratio = Fraction(fs / raw_fs).limit_denominator(10000)
    new_fs = raw_fs * ratio.numerator / ratio.denominator
    if not np.isclose(new_fs, fs):
        raise ValueError("can't resample to the analysis rate with a simple ratio")
    halves = []
    for raw in np.array_split(x, 2, axis=-1):
        good = np.isfinite(raw).all(axis=-1) & np.any(raw != raw[:, :1], axis=-1)    # finite and not flat
        y = np.where(good[:, None], raw, 0.0).astype(float, copy=False)
        y = signal.resample_poly(y, ratio.numerator, ratio.denominator, axis=-1)
        if 0 < line_hz < new_fs / 2:
            b, a = signal.iirnotch(line_hz, 30.0, new_fs)
            y = signal.filtfilt(b, a, y, axis=-1)
        trim = round(edge_trim_s * new_fs)
        if trim:
            y = y[:, trim:-trim]
        y[~good] = np.nan               # bad channels in this half are marked NaN
        halves.append(y)
    return halves


def eye_labels(path, n_trials, manifest=None):
    if manifest is None:
        if n_trials != 16:
            raise ValueError(f"{Path(path).name} has {n_trials} trials, give a condition_csv")
        return ["EO"] * 8 + ["EC"] * 8
    key = manifest[manifest.recording == Path(path).name].sort_values("trial")
    if list(key.trial) != list(range(1, n_trials + 1)) or not key.condition.isin(eyes).all():
        raise ValueError(f"missing, repeated or wrong trial labels for {Path(path).name}")
    return list(key.condition)


# %% Part 2: Welch spectrum of the data
def welch_setup(n_samples):
    # Fitted bins, the lag window of the Hann taper, and the weight of one trial of n_samples.
    n = round(welch_s * fs)
    hop = n - n // 2
    if n < 8 or n_samples < n or fs / 2 <= fit_band[1]:
        raise ValueError("need one full Welch window and Nyquist above the fitted band")
    hz = np.fft.rfftfreq(n, 1 / fs)
    use = (hz >= fit_band[0]) & (hz <= fit_band[1])
    if 0 < line_hz < fs / 2:
        use &= abs(hz - line_hz) > line_guard_hz
    taper = signal.get_window("hann", n)
    # lag window a_k = sum_t w_t w_{t+k} / sum_t w_t^2
    lag_window = np.correlate(taper, taper, "full")[n - 1:] / np.sum(taper * taper)
    # degrees of freedom of a Welch estimate with overlapping segments (Welch, 1967)
    segments = (n_samples - n) // hop + 1
    overlap = [lag_window[j * hop] ** 2 for j in range(1, segments) if j * hop < n]
    dof = 2 * segments / (1 + 2 * sum(c * (1 - (j + 1) / segments) for j, c in enumerate(overlap)))
    # neighbouring bins are correlated through the taper, so each bin counts for less
    w2 = np.fft.fft(taper * taper)
    bin_factor = 1 + 2 * (abs(w2[1:4]) ** 2 / abs(w2[0]) ** 2).sum()
    weight = float(dof / (2 * bin_factor))
    return hz[use], use, lag_window, weight


@lru_cache(None)
def grid():
    hz, use, lag_window, _ = welch_setup(round(fs * welch_s))
    return hz, use, lag_window


@lru_cache(128)
def trial_weight(n_samples):
    return welch_setup(n_samples)[3]


def welch_spectra(data):
    # data = [EO trials, EC trials], each a list of 1-D arrays. No Welch window crosses two trials.
    # Trial spectra are averaged with their degrees-of-freedom weights.
    # Returns both spectra divided by one common scale, the total weight per condition, and the scale.
    n = round(fs * welch_s)
    use = grid()[1]
    spectra, totals = [], []
    for trials in data:
        num, total = 0.0, 0.0
        for length in sorted(set(map(len, trials))):            # stack trials of the same length
            y = np.stack([v for v in trials if len(v) == length])
            if not np.isfinite(y).all() or length < n:
                raise ValueError("every trial must be finite and at least one Welch window long")
            y = y - y.mean(axis=1, keepdims=True)
            psd = signal.welch(y, fs=fs, nperseg=n, noverlap=n // 2, window="hann", axis=-1,
                               detrend=False, scaling="density")[1][:, use]
            w = trial_weight(length)
            num = num + w * psd.sum(axis=0)
            total += w * len(y)
        if total <= 0:
            raise ValueError("both conditions need usable trials")
        spectra.append(num / total)
        totals.append(total)
    y = np.stack(spectra)
    scale = np.mean(y) * (fs / 2.0)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("zero or nonfinite power")
    return np.maximum(y / scale, 1e-16), np.array(totals), scale


# %% Part 3: model spectrum
# Each component is described by its autocovariance g_k at lags k = 0..n-1 samples (dt = 1/fs):
#   rhythm, rotation:  g_k = V r^k cos(w k)                   r = exp(-dt/tau), w = 2 pi f dt
#   rhythm, AR(2):     g_k = V r^k [cos(w k) + b sin(w k)]    b = tanh(dt/tau) / tan(w)
#   background:        g_k = V exp(-k dt / tau)               (AR(1))
#   white floor:       g_0 = V, 0 at other lags
# The expected Welch spectrum of a process with covariance g is
#   E[S(f)] = (2/fs) [a_0 g_0 + 2 sum_{k>0} a_k g_k cos(2 pi f k / fs)]
# with a_k the lag window. At the Welch bins the real part of an FFT is that cosine sum.
# So the model is fit to what Welch should give, taper leakage included.

def model_spectra(x, kernel="rotation", gradients=False):
    # x: one row of 9 parameters per condition.
    # Returns the 4 component spectra, shape (rows, 4, bins).
    # gradients=True returns (total spectrum, spectra of the derivative of g in each of the 9 parameters).
    _, use, lag_window = grid()
    k = np.arange(len(lag_window), dtype=float)
    dt = 1.0 / fs
    g = np.empty((len(x), 9, len(k)))      # column j = dg/dx_j; at the variance columns this is g itself
    for j in (0, 3):                       # alpha, then beta
        w = x[:, j:j + 1] * (2 * np.pi * dt)
        d = dt * np.exp(-x[:, j + 1:j + 2])           # dt / tau
        amp = np.exp(x[:, j + 2:j + 3] - d * k)       # V r^k
        c, s = np.cos(w * k), np.sin(w * k)
        if kernel == "ar2":
            b = np.tanh(d) / np.tan(w)
            db_dw = -np.tanh(d) / np.sin(w) ** 2
            db_dlogtau = -d / np.cosh(d) ** 2 / np.tan(w)
        elif kernel == "rotation":
            b = db_dw = db_dlogtau = 0.0
        else:
            raise ValueError("kernel must be rotation or ar2")
        cov = amp * (c + b * s)
        g[:, j + 2] = cov                                                    # = dg/dlogV
        if gradients:
            g[:, j] = amp * (k * (-s + b * c) + db_dw * s) * (2 * np.pi * dt)   # dg/df
            g[:, j + 1] = cov * d * k + amp * db_dlogtau * s                     # dg/dlogtau
    dk = dt * k * np.exp(-x[:, 6:7])
    g[:, 7] = np.exp(x[:, 7:8] - dk)       # background
    g[:, 6] = g[:, 7] * dk                 # its dg/dlogtau
    g[:, 8] = 0.0
    g[:, 8, 0] = np.exp(x[:, 8])           # white floor, lag 0 only
    a = g if gradients else g[:, var_idx]
    tmp = np.fft.rfft(a * lag_window, axis=-1).real[..., use]
    spectra = (2 * dt) * (2 * tmp - a[..., :1])       # lag 0 counts once, other lags twice
    if gradients:
        return spectra[:, var_idx].sum(axis=1), spectra
    return spectra


# %% Part 4: fit the four joint models
# EO and EC have 9 parameters each (18 in total). A model ties some together, so the vector z
# the optimizer sees is shorter. index[i] says which entry of z gives parameter i of the 18
# (EO first, then EC). source says which of the 9 parameters each entry of z is.
def parameter_map(model):
    eo = list(range(9))
    ec = []
    free = 9
    for i in range(9):
        if i in shared[model]:
            ec.append(i)                   # same entry as EO
        else:
            ec.append(free)
            free += 1
    index = np.array(eo + ec)
    source = np.array(eo + [i for i in range(9) if i not in shared[model]])
    return index, source

maps = {m: parameter_map(m) for m in models}


def pack(x, model):
    # 2 x 9 parameters -> z, averaging EO and EC where they are shared
    index = maps[model][0]
    return np.bincount(index, weights=x.ravel()) / np.bincount(index)


def starting_values(y, kernel, alternate=False):
    # Peak frequencies from the data (or fixed 10.5 / 20 Hz), fixed time constants,
    # and variances from a nonnegative least-squares fit of the four components.
    hz = grid()[0]
    x = np.zeros((2, 9))
    for j in (0, 3):
        band = (hz >= low[j]) & (hz <= high[j])
        peak = hz[band][np.argmax(y[:, band], axis=1)]
        x[:, j] = ([10.5, 20.0][j // 3] if alternate else peak)
    x[:, 1] = np.log(0.29 if alternate else 0.13)
    x[:, 4] = np.log(0.12 if alternate else 0.065)
    x[:, 6] = np.log(0.09 if alternate else 0.026)
    basis = model_spectra(x, kernel)
    for c in range(2):
        powers = nnls(basis[c].T, y[c])[0]
        x[c, var_idx] = np.log(np.maximum(powers, [0.025, 0.015, 0.06, 0.015]))
    return x


class Loss:
    # Whittle-type loss for a Welch spectrum y and model m:  sum over bins of  w [y/m - 1 - log(y/m)]
    # least_squares minimizes sum(r^2)/2, so r = sign(y/m - 1) sqrt(2 w [y/m - 1 - log(y/m)]).
    def __init__(self, model, y, weights, kernel):
        self.index, self.source = maps[model]
        self.y = y
        self.w = weights[:, None]
        self.kernel = kernel
        self.last = None

    def evaluate(self, z):
        if self.last is not None and np.array_equal(z, self.last):
            return                          # residual and jacobian share one evaluation
        x = z[self.index].reshape(2, 9)
        m, dm = model_spectra(x, self.kernel, gradients=True)
        if not np.isfinite(m).all() or np.min(m) <= 0:
            raise FloatingPointError("invalid model spectrum")
        v = self.y / m - 1.0
        term = v - np.log(np.maximum(self.y / m, 1e-300))
        # for small v, use the series of v - log(1 + v) to avoid cancellation
        small = np.abs(v) < 1e-4
        a = v[small]
        term[small] = a * a * (0.5 + a * (-1 / 3 + a * (0.25 - a / 5)))
        r = np.sign(v) * np.sqrt(2 * self.w * np.maximum(term, 0.0))
        # dr/dm = -w v / (r m), which tends to -sqrt(w)/m as r -> 0
        factor = -np.divide(self.w * v, r, out=np.broadcast_to(np.sqrt(self.w), r.shape).copy(),
                            where=np.abs(r) > 1e-14) / m
        block = (dm * factor[:, None, :]).transpose(0, 2, 1)       # (2, bins, 9)
        jac = np.zeros((2, m.shape[1], len(self.source)))
        jac[0][:, self.index[:9]] = block[0]
        jac[1][:, self.index[9:]] = block[1]
        self.last = z.copy()
        self.r = r.ravel()
        self.jac = jac.reshape(-1, len(self.source))

    def residual(self, z):
        self.evaluate(z)
        return self.r

    def jacobian(self, z):
        self.evaluate(z)
        return self.jac


@dataclass
class Fit:
    model: str
    x: np.ndarray       # 2 x 9 parameters, EO row then EC row
    loss: float
    success: bool
    bound: str          # parameters within 1e-3 of a bound, e.g. "EC.background_tau"
    optimality: float


def fit_one(model, y, w, kernel, starts, max_evals=160, upper=None):
    upper = high if upper is None else upper
    loss = Loss(model, y, w, kernel)
    index, source = maps[model]
    lo, hi = low[source], upper[source]
    best = None
    for x0 in starts:
        z0 = np.clip(pack(x0, model), lo + 1e-8, hi - 1e-8)
        res = least_squares(loss.residual, z0, jac=loss.jacobian, bounds=(lo, hi), x_scale="jac",
                            max_nfev=max_evals, ftol=2e-9, xtol=2e-9, gtol=1e-7)
        if best is None or res.cost < best.cost:
            best = res
    x = best.x[index].reshape(2, 9)
    near = (x - low < 1e-3) | (upper - x < 1e-3)
    bound = ", ".join(eyes[i] + "." + param_names[j] for i, j in zip(*np.nonzero(near)))
    return Fit(model, x, float(best.cost), bool(best.success and np.isfinite(best.cost)),
               bound, float(best.optimality))


def fit_models(spectrum, kernel="rotation", upper=None):
    # Fit M0-M3 to one channel. upper replaces the upper bounds (used for the background cap check).
    y, w, _ = spectrum
    start = starting_values(y, kernel)
    start2 = starting_values(y, kernel, alternate=True)
    fits = {}
    for m in ["M0", "M1", "M2"]:
        fits[m] = fit_one(m, y, w, kernel, [start, start2], upper=upper)
    full = fit_one("M3", y, w, kernel, [start, fits["M1"].x, fits["M2"].x], upper=upper)
    fits["M3"] = full
    # M0 is a special case of M1 and M2, so they can't really fit worse than M0. If one did, or failed, retry.
    for m in ["M0", "M1", "M2"]:
        if not fits[m].success or fits[m].loss > fits["M0"].loss + 1e-5:
            retry = fit_one(m, y, w, kernel, [full.x, start2, fits["M0"].x], upper=upper)
            if retry.loss < fits[m].loss or not fits[m].success:
                fits[m] = retry
    # every model is a special case of M3, so M3 should have the lowest loss
    if not full.success or full.loss > min(f.loss for f in fits.values()) + 1e-6:
        fits["M3"] = fit_one("M3", y, w, kernel, [f.x for f in fits.values()] + [start2], upper=upper)
    # a flat loss surface can use up the first budget, so restart failed fits with more evaluations
    if not all(f.success for f in fits.values()):
        for m in ["M0", "M1", "M2"]:
            if not fits[m].success:
                fits[m] = fit_one(m, y, w, kernel, [fits[m].x, start], max_evals=900, upper=upper)
        fits["M3"] = fit_one("M3", y, w, kernel, [f.x for f in fits.values()], max_evals=900, upper=upper)
    for m in ["M0", "M1", "M2"]:
        if fits[m].loss < fits["M3"].loss - 1e-5:
            raise RuntimeError("Full fit failed the nesting check")
    if not all(f.success for f in fits.values()):
        raise RuntimeError("A joint fit did not converge")
    return fits


# %% Part 5: estimates and held-out loss
def fit_table(fit, scale, kernel):
    # readable EO and EC estimates from one fitted model, variances back in signal units
    parts = model_spectra(fit.x, kernel) * scale
    hz = grid()[0]
    rows = []
    for c, eye in enumerate(eyes):
        t = fit.x[c]
        alpha, beta, bg, white = parts[c]
        peak = int(np.argmax(alpha))
        power = np.exp(t[var_idx]) * scale
        rows.append(dict(condition=eye, alpha_hz=t[0], alpha_tau_ms=1000 * np.exp(t[1]),
                         alpha_variance=power[0], beta_hz=t[3], beta_tau_ms=1000 * np.exp(t[4]),
                         beta_variance=power[1], background_tau_ms=1000 * np.exp(t[6]),
                         background_variance=power[2], white_variance=power[3],
                         # background power over the fitted bins (trapezoid rule)
                         background_band_power=(hz[1] - hz[0]) * (bg.sum() - 0.5 * (bg[0] + bg[-1])),
                         # alpha peak over the rest of the model at the same frequency
                         alpha_peak_over_rest=alpha[peak] / (beta[peak] + bg[peak] + white[peak])))
    return rows


def heldout_loss(fit, train_scale, heldout, kernel):
    # loss per bin of the second-half spectra under a model fit to the first halves
    test, weights, test_scale = heldout
    m = model_spectra(fit.x, kernel).sum(axis=1) * train_scale
    ratio = (test * test_scale) / m
    return float(np.sum(weights[:, None] * (ratio - 1 - np.log(ratio))) / (len(test[0]) * sum(weights)))


# %% Part 6: parametric bootstrap test (optional, n_boot > 0)
# Test statistic: 2 (loss of the restricted model - loss of M3).
# Null distribution: simulate new trials from the fitted restricted model, with the same trial
# lengths, and refit everything. A refit that fails counts as exceeding the observed statistic.
def seed_for(*keys):
    # reproducible seed from labels such as (seed, recording, channel, test)
    return int.from_bytes(hashlib.sha256(json.dumps(list(keys)).encode()).digest()[:8], "little")


def simulate_trials(x, lengths, kernel, seed):
    # Independent stationary Gaussian trials from parameters x (2 x 9) at the analysis rate.
    # lengths = [EO trial lengths, EC trial lengths]. Each process starts from its stationary
    # distribution, so there is no burn-in.
    rng = np.random.default_rng(seed)
    out = []
    for c, sizes in enumerate(lengths):
        shape = (len(sizes), max(sizes))
        t = x[c]
        y = np.exp(t[8] / 2) * rng.normal(size=shape)                  # white floor
        r = np.exp(-1.0 / (fs * np.exp(t[6])))                          # background AR(1)
        z = rng.normal(size=shape) * np.sqrt(1 - r * r)
        z[:, 0] /= np.sqrt(1 - r * r)
        y += np.exp(t[7] / 2) * signal.lfilter([1.0], [1.0, -r], z, axis=1)
        for j in (0, 3):                                                # alpha, beta
            r = np.exp(-1.0 / (fs * np.exp(t[j + 1])))
            w = 2 * np.pi * t[j] / fs
            if kernel == "rotation":
                # complex AR(1) with pole r e^{iw}; its real part has covariance r^k cos(w k)
                z = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * np.sqrt(1 - r * r)
                z[:, 0] /= np.sqrt(1 - r * r)
                wave = signal.lfilter([1.0], [1.0, -r * np.exp(1j * w)], z, axis=1).real
            elif kernel == "ar2":
                a, b = 2 * r * np.cos(w), -r * r
                rho = a / (1 - b)                                       # lag-1 correlation
                z = rng.normal(size=shape)
                z[:, 1] = (rho - a) * z[:, 0] + np.sqrt(1 - rho * rho) * z[:, 1]
                z[:, 2:] *= np.sqrt((1 - b * b) * (1 - rho * rho))
                wave = signal.lfilter([1.0], [1.0, -a, -b], z, axis=1)
            else:
                raise ValueError("kernel must be rotation or ar2")
            y += np.exp(t[j + 2] / 2) * wave
        out.append([v[:n].copy() for v, n in zip(y, sizes)])
    return out


def test_statistic(fits, null):
    return max(0.0, 2 * (fits[null].loss - fits["M3"].loss))


def boot_draw(job):
    x, lengths, kernel, draw_seed, null = job
    try:
        refit = fit_models(welch_spectra(simulate_trials(x, lengths, kernel, draw_seed)), kernel)
        return test_statistic(refit, null), bool(refit[null].bound or refit["M3"].bound), ""
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as e:
        return np.nan, False, str(e)


def bootstrap_test(fits, null, lengths, kernel, count, test_seed, pool=None):
    stat = test_statistic(fits, null)
    if count == 0:
        return dict(statistic=stat, p_raw=np.nan, p_lower=np.nan, draws=0, failed=0,
                    at_bounds=0, exceedances=0, bootstrap_q95=np.nan), []
    seeds = np.random.SeedSequence(test_seed).generate_state(count, dtype=np.uint64)
    jobs = [(fits[null].x, lengths, kernel, int(s), null) for s in seeds]
    draws = list(map(boot_draw, jobs) if pool is None else pool.map(boot_draw, jobs, chunksize=3))
    stats = np.array([d[0] for d in draws])
    ok = np.isfinite(stats)
    failed = int((~ok).sum())
    above = int((stats[ok] >= stat).sum())
    result = dict(statistic=stat,
                  p_raw=(1 + above + failed) / (count + 1),      # failures count against rejection
                  p_lower=(1 + above) / (count + 1),             # p if the failures are ignored
                  draws=count, failed=failed, at_bounds=sum(d[1] for d in draws), exceedances=above,
                  bootstrap_q95=np.quantile(stats[ok], 0.95) if ok.any() else np.nan)
    return result, draws


def holm(p):
    # Holm adjustment. NaN entries (untested channels) keep their place in the family.
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    filled = np.where(ok, p, 1.0)
    order = np.argsort(filled)
    adj = np.full_like(p, np.nan)
    adj[order] = np.minimum(1.0, np.maximum.accumulate(filled[order] * np.arange(len(p), 0, -1)))
    adj[~ok] = np.nan
    return adj


def decision(p_decay, p_background, weak):
    if not np.isfinite([p_decay, p_background]).all():
        return "fits only"
    if weak:
        return "background supported, alpha weak" if p_background <= 0.05 else "inconclusive, alpha weak"
    answer = {(False, False): "inconclusive", (True, False): "decay supported",
              (False, True): "background supported", (True, True): "both supported"}
    return answer[(p_decay <= 0.05, p_background <= 0.05)]


# %% Part 7: fit one channel
def fit_pair(train, test, kernel, boot, seed_keys, pool=None):
    # train, test = [EO trials, EC trials] (first halves, second halves).
    # seed_keys (base seed, recording, channel) make each test's bootstrap seed.
    spectrum = welch_spectra(train)
    held = welch_spectra(test)
    y, w, scale = spectrum
    fits = fit_models(spectrum, kernel)
    eo, ec = fit_table(fits["M3"], scale, kernel)

    model_rows, losses = [], {}
    for m, fit in fits.items():
        losses[m] = heldout_loss(fit, scale, held, kernel)
        pred = model_spectra(fit.x, kernel).sum(axis=1) * scale
        ratio = held[0] * held[2] / pred
        per_eye = np.mean(ratio - 1 - np.log(ratio), axis=1)
        model_rows.append(dict(model=m, training_loss=fit.loss, heldout_loss_per_bin=losses[m],
                               EO_holdout=per_eye[0], EC_holdout=per_eye[1],
                               bound=fit.bound, optimality=fit.optimality))

    # spectra to save: data (train, held out), M3 total and its four components
    parts = model_spectra(fits["M3"].x, kernel) * scale
    spec = np.concatenate([(y * scale)[:, None, :], (held[0] * held[2])[:, None, :],
                           parts.sum(axis=1, keepdims=True), parts], axis=1)
    if not np.isfinite(spec).all() or np.min(spec[:, :3]) <= 0:
        raise RuntimeError("invalid spectral fit")

    for c, row in enumerate([eo, ec]):
        row["weak_alpha"] = bool(row["alpha_peak_over_rest"] < 1)
        row["bound"] = ", ".join(b for b in fits["M3"].bound.split(", ") if b.startswith(eyes[c] + "."))
        row["heldout_loss_per_bin"] = model_rows[-1][eyes[c] + "_holdout"]

    paired = dict(n_EO=len(train[0]), n_EC=len(train[1]),
                  tau_EO_ms=eo["alpha_tau_ms"], tau_EC_ms=ec["alpha_tau_ms"],
                  bg_tau_EO_ms=eo["background_tau_ms"], bg_tau_EC_ms=ec["background_tau_ms"],
                  alpha_delta_ms=ec["alpha_tau_ms"] - eo["alpha_tau_ms"],
                  bg_delta_ms=ec["background_tau_ms"] - eo["background_tau_ms"],
                  alpha_delta_hz=ec["alpha_hz"] - eo["alpha_hz"],
                  weak_EO=eo["weak_alpha"], weak_EC=ec["weak_alpha"],
                  weak_alpha=eo["weak_alpha"] or ec["weak_alpha"], bound=fits["M3"].bound,
                  best_heldout=min(losses, key=losses.get))
    for name, col in ratio_of.items():
        paired[name] = ec[col] / eo[col]

    lengths = [[len(v) for v in group] for group in train]
    test_rows, draws = [], {}
    for name, null in targets.items():
        gain = losses[null] - losses["M3"]          # > 0: letting this change helps on held-out data
        paired["heldout_gain_" + name] = gain
        result, draws[name] = bootstrap_test(fits, null, lengths, kernel, boot, seed_for(*seed_keys, name), pool)
        test_rows.append(dict(target=name, null=null, null_bound=fits[null].bound, heldout_gain=gain, **result))
    return dict(fits=fits, detail=[eo, ec], paired=paired, models=model_rows, tests=test_rows,
                spec=spec, draws=draws)


def fit_channel(task):
    rec, ch, parts, labels, raw_fs, rate_source, kernel, boot, base_seed = task
    n_win = round(fs * welch_s)
    train, test = [[], []], [[], []]
    peaks = [[], []]
    trials = []
    for i, ((first, second), eye) in enumerate(zip(parts, labels), 1):
        reason = ""
        if min(len(first), len(second)) < n_win:
            reason = "too short for a Welch window"
        elif not all(np.isfinite(h).all() and np.std(h) > 0 for h in (first, second)):
            reason = "flat or nonfinite half"
        peak = None
        if not reason:
            c = eyes.index(eye)
            train[c].append(first)
            test[c].append(second)
            # largest Welch bin of this trial in 8-13.5 Hz (a diagnostic, not the fitted frequency)
            f, p = signal.welch(first - first.mean(), fs=fs, window="hann", nperseg=n_win,
                                noverlap=n_win // 2, detrend=False)
            band = (f >= 8.0) & (f <= 13.5)
            peak = float(f[band][np.argmax(p[band])])
            peaks[c].append(peak)
        trials.append(dict(recording=rec, channel=ch, trial=i, condition=eye, raw_fs=raw_fs,
                           rate_source=rate_source, train_samples=len(first), test_samples=len(second),
                           included=not reason, trial_peak_hz=peak, reason=reason))
    record = dict(recording=rec, channel=ch, trials=trials)
    if min(len(train[0]), len(train[1])) < 2:
        record["skip"] = "fewer than two usable trials for EO or EC"
        return record, None
    try:
        out = fit_pair(train, test, kernel, boot, [base_seed, rec, ch])
    except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError, OverflowError) as e:
        record["skip"] = str(e)
        return record, None
    for c, row in enumerate(out["detail"]):
        row.update(n_trials=len(peaks[c]), trial_peak_sd_hz=np.std(peaks[c], ddof=1))
    record["detail"] = [dict(recording=rec, channel=ch, **row) for row in out["detail"]]
    record["paired"] = dict(recording=rec, channel=ch, **out["paired"])
    record["models"] = [dict(recording=rec, channel=ch, **row) for row in out["models"]]
    record["tests"] = []
    for row in out["tests"]:
        row = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()}
        record["tests"].append(dict(recording=rec, channel=ch, **row))
    return record, out["spec"]


# %% Part 8: run every recording
# One checkpoint file per channel, so a stopped run picks up where it left off.
def to_json(obj):
    return json.dumps(obj, default=lambda v: v.item(), allow_nan=False)    # numpy numbers -> python


def save_checkpoint(folder, result):
    record, spec = result
    name = folder / f"ch_{record['channel']:04d}.npz"
    tmp = name.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, meta=to_json(record), spectra=np.array([]) if spec is None else spec)
    tmp.replace(name)


def load_checkpoint(name):
    with np.load(name, allow_pickle=False) as z:
        return json.loads(z["meta"].item()), z["spectra"]


def run_recording(rec, path, folder, pool, manifest):
    folder.mkdir(parents=True, exist_ok=True)
    done_file = folder / "completed.json"
    if done_file.exists():
        info = json.loads(done_file.read_text())
        if all((folder / f"ch_{ch:04d}.npz").is_file() for ch in range(1, info["channels"] + 1)):
            print(f"  already done, reusing {info['channels']} channels", flush=True)
            return info
    raw, raw_fs, rate_source = load_trials(path, raw_fs_fallback)
    labels = eye_labels(path, len(raw), manifest)
    if min(labels.count("EO"), labels.count("EC")) < 2:
        raise ValueError("need at least two trials per condition")
    n_ch = raw[0].shape[0]
    if n_ch == 0:
        raise ValueError("no channels")
    print(f"  {n_ch} channels at {raw_fs:g} Hz ({rate_source}) | EO {labels.count('EO')} | EC {labels.count('EC')}",
          flush=True)
    halves = []
    for x in raw:
        if x.shape[1] < round(raw_fs * 2 * (welch_s + 2 * edge_trim_s) - 2):
            halves.append([np.empty((n_ch, 0)), np.empty((n_ch, 0))])     # too short, every channel skips it
        else:
            halves.append(preprocess_halves(x, raw_fs))
    del raw
    todo = [ch for ch in range(1, n_ch + 1) if not (folder / f"ch_{ch:04d}.npz").exists()]
    tasks = [(rec, ch, [(a[ch - 1], b[ch - 1]) for a, b in halves], labels, raw_fs, rate_source,
              kernel, n_boot, seed) for ch in todo]
    if pool is None:
        results = map(fit_channel, tasks)
    else:
        results = (f.result() for f in as_completed([pool.submit(fit_channel, t) for t in tasks]))
    for n, res in enumerate(results, n_ch - len(todo) + 1):
        save_checkpoint(folder, res)
        if n % 10 == 0 or n == n_ch or n_boot:
            print(f"  saved {n}/{n_ch} channels", flush=True)
    rows = [load_checkpoint(folder / f"ch_{c:04d}.npz")[0] for c in range(1, n_ch + 1)]
    info = dict(recording=rec, channels=n_ch, raw_fs=raw_fs, rate_source=rate_source,
                n_EO=labels.count("EO"), n_EC=labels.count("EC"), usable=sum("paired" in r for r in rows))
    done_file.write_text(to_json(info))
    return info


def collect_results(out, done, errors):
    # put every channel checkpoint together into the output tables
    rows, spec = [], []
    for folder, info in done:
        for ch in range(1, info["channels"] + 1):
            r, s = load_checkpoint(folder / f"ch_{ch:04d}.npz")
            rows.append(r)
            if "paired" in r:
                spec.append(s)
    skipped = pd.DataFrame([dict(recording=r["recording"], channel=r["channel"], reason=r["skip"])
                            for r in rows if "skip" in r], columns=["recording", "channel", "reason"])
    skipped.to_csv(out / "skipped.csv", index=False)
    trial_log = pd.DataFrame([t for r in rows for t in r["trials"]], columns=trial_cols)
    trial_log.to_csv(out / "trial_log.csv", index=False)
    good = [r for r in rows if "paired" in r]
    if not good:
        raise SystemExit(f"No channel could be fit. Check {out}/file_errors.csv and skipped.csv")

    pairs = pd.DataFrame([r["paired"] for r in good])
    test_table = pd.DataFrame([t for r in good for t in r["tests"]])
    model_table = pd.DataFrame([m for r in good for m in r["models"]])

    # Holm across every test of the run. Skipped channels keep their two slots.
    p = test_table.p_raw.to_numpy(dtype=float)
    family = 2 * len(rows)
    adjusted = holm(np.r_[p, np.full(2 * len(skipped), np.nan)])[:len(p)]
    if errors:
        adjusted[:] = np.nan            # some files failed, so the family is incomplete
    test_table["p_adjusted"] = adjusted
    for name in targets:
        pairs["p_" + name] = test_table.loc[test_table.target == name, "p_adjusted"].to_numpy()
    pairs["evidence"] = [decision(a, b, w) for a, b, w in zip(pairs.p_decay, pairs.p_background, pairs.weak_alpha)]
    cautions = []
    for r in good:
        notes = ["weak alpha"] if r["paired"]["weak_alpha"] else []
        notes += [m["model"] + " bound " + m["bound"] for m in r["models"] if m["bound"] and m["model"] != "M0"]
        notes += [t["target"] + " bootstrap failures" for t in r["tests"] if t["failed"]]
        cautions.append(" | ".join(notes))
    pairs["caution"] = cautions
    if n_boot and not errors and n_boot < 20 * family - 1:
        print(f"Warning: Holm needs at least {20 * family - 1} draws per test to reject anything.")
        pairs["evidence"] = "bootstrap grid too coarse"
    pairs.to_csv(out / "summary.csv", index=False)
    test_table.to_csv(out / "tests.csv", index=False)
    model_table.to_csv(out / "models.csv", index=False)

    spec = np.stack(spec)                   # (pairs, 2 conditions, 7 curves, bins)
    hz = grid()[0]
    sides = {}
    for c, eye in enumerate(eyes):
        (out / eye).mkdir(exist_ok=True)
        est = pd.DataFrame([r["detail"][c] for r in good])
        est.to_csv(out / eye / "estimates.csv", index=False)
        sp = pd.DataFrame(spec[:, c].transpose(0, 2, 1).reshape(-1, len(spectra_cols)), columns=spectra_cols)
        sp.insert(0, "hz", np.tile(hz, len(est)))
        sp.insert(0, "condition", eye)
        sp.insert(0, "channel", np.repeat(est.channel.to_numpy(), len(hz)))
        sp.insert(0, "recording", np.repeat(est.recording.to_numpy(), len(hz)))
        sp.to_csv(out / eye / "spectra.csv.gz", index=False, compression="gzip", float_format="%.10g")
        sides[eye] = est
    roster = pd.DataFrame([info for _, info in done])
    roster.insert(0, "plot_id", [f"R{i + 1:02d}" for i in range(len(roster))])
    roster.to_csv(out / "recordings.csv", index=False)

    print(f"\n{len(pairs)} channels fit, {len(skipped)} skipped, {len(errors)} files failed")
    print(f"weak alpha in at least one condition: {int(pairs.weak_alpha.sum())}, "
          f"M3 at a bound: {int(pairs.bound.ne('').sum())}")
    print("Median over recordings of the channel medians (IQR over recordings):")
    for col in ["tau_ratio", "bg_tau_ratio", "bg_power_ratio", "alpha_power_ratio",
                "heldout_gain_decay", "heldout_gain_background"]:
        q = np.quantile(pairs.groupby("recording")[col].median(), [0.25, 0.5, 0.75])
        print(f"  {col:<24} {q[1]:.4g}  ({q[0]:.4g} to {q[2]:.4g})")
    return pairs, sides


def run_all_recordings():
    root = data_dir.expanduser().resolve()
    paths = [root] if root.is_file() else sorted(p for p in root.rglob("*.mat") if p.is_file())
    if not paths:
        raise SystemExit(f"No .mat files under {root}")
    names = [p.relative_to(root if root.is_dir() else root.parent).as_posix() for p in paths]
    manifest = pd.read_csv(condition_csv) if condition_csv else None
    if manifest is not None and len({p.name for p in paths}) != len(paths):
        raise SystemExit("With a condition_csv, the file names must be unique")

    # A restarted run must use the same settings, otherwise its checkpoints don't mix.
    settings = dict(data=str(root), files=[dict(recording=n, size=p.stat().st_size) for n, p in zip(names, paths)],
                    kernel=kernel, bootstrap=n_boot, seed=seed, raw_fs_fallback=raw_fs_fallback,
                    analysis_hz=fs, band=list(fit_band), welch_s=welch_s, edge_trim_s=edge_trim_s, line_hz=line_hz,
                    conditions=hashlib.sha256(Path(condition_csv).read_bytes()).hexdigest() if condition_csv else None)
    out = out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "settings.json").exists() and json.loads((out / "settings.json").read_text()) != settings:
        raise SystemExit(f"{out} has results from other settings. Use a new out_dir or delete it.")
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    print(f"{len(paths)} files | {n_jobs} workers | {n_boot} bootstrap draws | output {out}", flush=True)

    done, errors = [], []
    pool = ProcessPoolExecutor(n_jobs) if n_jobs > 1 else None
    try:
        for i, (path, rec) in enumerate(zip(paths, names), 1):
            print(f"[{i}/{len(paths)}] {rec}", flush=True)
            folder = out / "checkpoints" / f"file_{i:04d}"
            try:
                done.append((folder, run_recording(rec, path, folder, pool, manifest)))
            except (ValueError, KeyError, ImportError, IndexError, TypeError, OSError, EOFError) as e:
                print(f"  could not process this file: {e}", flush=True)
                errors.append(dict(recording=rec, reason=str(e)))
            pd.DataFrame(errors, columns=["recording", "reason"]).to_csv(out / "file_errors.csv", index=False)
    finally:
        if pool is not None:
            pool.shutdown()
    if not done:
        raise SystemExit("No file could be read. See file_errors.csv")
    pairs, sides = collect_results(out, done, errors)
    plot_overview(out, pairs, sides)
    if errors:
        print("Some files failed (see file_errors.csv). Fix them and rerun, the finished files are reused.")
    return pairs


# %% Part 9: overview figures
def plot_overview(out, pairs, sides):
    channels = np.arange(1, pairs.channel.max() + 1)

    def by_channel(table, col):
        q = table.groupby("channel")[col].quantile([0.25, 0.5, 0.75]).unstack().reindex(channels)
        return q.to_numpy().T

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, (col, title) in zip(axes.flat, [("alpha_tau_ms", "Alpha decay time (ms)"),
                                            ("alpha_variance", "Alpha variance"),
                                            ("background_tau_ms", "Background time constant (ms)"),
                                            ("background_band_power", "Background power, 4-40 Hz")]):
        for eye, color in [("EO", "#146f91"), ("EC", "#b4512b")]:
            lo, mid, hi = by_channel(sides[eye], col)
            ax.fill_between(channels, lo, hi, color=color, alpha=0.15)
            ax.plot(channels, mid, "o-", ms=3, color=color, label=eye)
        ax.set(title=title, xlabel="Channel", yscale="log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
    fig.suptitle("Channel medians over recordings (shading: middle 50%)")
    fig.savefig(out / "overview.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(11, 9), constrained_layout=True)
    panels = [("tau_ratio", "Alpha decay time"), ("alpha_power_ratio", "Alpha variance"),
              ("bg_tau_ratio", "Background time constant"), ("bg_power_ratio", "Background power, 4-40 Hz"),
              ("heldout_gain_decay", "Held-out gain, decay (M1 - M3)"),
              ("heldout_gain_background", "Held-out gain, background (M2 - M3)")]
    for ax, (col, title) in zip(axes.flat, panels):
        lo, mid, hi = by_channel(pairs, col)
        ax.fill_between(channels, lo, hi, color="0.6", alpha=0.3)
        ax.plot(channels, mid, "o-", ms=3, color="#18344c")
        if "ratio" in col:
            ax.set_yscale("log", base=2)
            ax.axhline(1, ls="--", color="0.4")
            ax.set_ylabel("EC / EO")
        else:
            ax.axhline(0, ls="--", color="0.4")
            ax.set_ylabel("loss reduction per bin")
        ax.set(title=title, xlabel="Channel")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle("Eyes closed vs eyes open, within channel (median and middle 50% over recordings)")
    fig.savefig(out / "EC_vs_EO.pdf")
    plt.close(fig)


# %% Part 10: simulation with known truth
# Four cases, named after the model that is true:
#   M0: only alpha variance changes     M1: background changes too
#   M2: alpha decay changes too         M3: both change
# In every case EC alpha variance is twice EO.
def simulation_truth(case):
    eo = np.array([10.2, np.log(0.160), np.log(0.65), 20.2, np.log(0.070), np.log(0.25),
                   np.log(0.025), np.log(0.65), np.log(0.16)])
    ec = eo.copy()
    ec[2] += np.log(2.0)
    if case in ("M1", "M3"):
        ec[6:8] = np.log([0.070, 1.20])     # background time constant and variance
    if case in ("M2", "M3"):
        ec[1] = np.log(0.280)               # alpha decay 160 -> 280 ms
    return np.stack([eo, ec])


def run_simulation_study():
    dest = out_dir / "simulation"
    dest.mkdir(parents=True, exist_ok=True)
    n = round(sim_seconds * fs)
    lengths = [[n] * sim_trials, [n] * sim_trials]
    summary, test_rows, draw_rows, model_rows, curves = [], [], [], [], {}
    pool = ProcessPoolExecutor(n_jobs) if n_jobs > 1 and sim_boot else None
    try:
        for rep in range(1, sim_repeats + 1):
            for case in models:
                key = f"{case}_rep{rep:03d}"
                print(f"simulation {key}, {sim_boot} bootstrap draws per test", flush=True)
                truth = simulation_truth(case)
                train = simulate_trials(truth, lengths, kernel, seed_for(seed, key, "fit"))
                test = simulate_trials(truth, lengths, kernel, seed_for(seed, key, "holdout"))
                res = fit_pair(train, test, kernel, sim_boot, [seed, key, 1], pool)
                true_eo, true_ec = fit_table(Fit(case, truth, 0.0, True, "", 0.0), 1.0, kernel)
                p = holm([t["p_raw"] for t in res["tests"]])      # Holm within each simulated pair
                row = dict(recording=key, case=case, replicate=rep, **res["paired"],
                           p_decay=p[0], p_background=p[1],
                           true_tau_ratio=true_ec["alpha_tau_ms"] / true_eo["alpha_tau_ms"],
                           true_bg_tau_ratio=true_ec["background_tau_ms"] / true_eo["background_tau_ms"],
                           true_bg_power_ratio=true_ec["background_band_power"] / true_eo["background_band_power"])
                row["evidence"] = decision(p[0], p[1], row["weak_alpha"])
                summary.append(row)
                for t, padj in zip(res["tests"], p):
                    test_rows.append(dict(recording=key, **t, p_adjusted=padj))
                    for b, (stat, bound, error) in enumerate(res["draws"][t["target"]], 1):
                        draw_rows.append(dict(recording=key, target=t["target"], draw=b, statistic=stat,
                                              bound=bound, error=error))
                model_rows += [dict(recording=key, **m) for m in res["models"]]
                if rep == 1:
                    curves[case] = res["spec"]
    finally:
        if pool is not None:
            pool.shutdown()
    summary = pd.DataFrame(summary)
    tests_df = pd.DataFrame(test_rows)
    draws_df = pd.DataFrame(draw_rows, columns=["recording", "target", "draw", "statistic", "bound", "error"])
    models_df = pd.DataFrame(model_rows)
    summary.to_csv(dest / "summary.csv", index=False)
    tests_df.to_csv(dest / "tests.csv", index=False)
    draws_df.to_csv(dest / "null_draws.csv", index=False)
    models_df.to_csv(dest / "models.csv", index=False)
    table = summary.groupby("case").agg(repeats=("replicate", "size"),
                                        decay_rejections=("p_decay", lambda v: (v <= 0.05).sum()),
                                        background_rejections=("p_background", lambda v: (v <= 0.05).sum()),
                                        weak_alpha=("weak_alpha", "sum"),
                                        median_tau_ratio=("tau_ratio", "median"),
                                        true_tau_ratio=("true_tau_ratio", "first"),
                                        median_bg_tau_ratio=("bg_tau_ratio", "median"),
                                        true_bg_tau_ratio=("true_bg_tau_ratio", "first"),
                                        median_bg_power_ratio=("bg_power_ratio", "median"),
                                        true_bg_power_ratio=("true_bg_power_ratio", "first"))
    table.to_csv(dest / "validation.csv")
    print(table.round(3).to_string())
    if sim_boot:
        check_bootstrap_table(tests_df, draws_df, models_df)

    # fitted spectra of the first repeat
    hz = grid()[0]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey=True, constrained_layout=True)
    for j, case in enumerate(models):
        for c, eye in enumerate(eyes):
            ax = axes[c, j]
            ax.semilogy(hz, curves[case][c, 0], color="0.6", lw=1, label="Welch")
            ax.semilogy(hz, curves[case][c, 2], color="k", lw=1.5, label="M3 fit")
            ax.semilogy(hz, curves[case][c, 3], "--", color="#115790", lw=1.2, label="alpha")
            ax.semilogy(hz, curves[case][c, 5], "-.", color="#ab4c26", lw=1.2, label="background")
            ax.set_title(f"true {case}, {eye}")
            if c == 1:
                ax.set_xlabel("Frequency (Hz)")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(dest / "simulation_spectra.pdf")
    plt.close(fig)

    if sim_repeats > 1:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, constrained_layout=True)
        rng = np.random.default_rng(54)
        for ax, (col, true_col, title) in zip(axes, [("tau_ratio", "true_tau_ratio", "Alpha decay time"),
                                                     ("bg_tau_ratio", "true_bg_tau_ratio", "Background time constant")]):
            for i, case in enumerate(models):
                g = summary[summary.case == case]
                ax.scatter(g[col], i + rng.uniform(-0.15, 0.15, len(g)), s=10, color="0.6")
                ax.scatter([g[col].median()], [i], s=40, color="k")
                ax.plot([g[true_col].iloc[0]] * 2, [i - 0.25, i + 0.25], color="#9e3421", lw=2)
            ax.set(xscale="log", title=title, xlabel="EC / EO (red = truth, black = median)")
            ax.set_yticks(range(4), [f"true {m}" for m in models])
        fig.savefig(dest / "recovery.pdf")
        plt.close(fig)
    return summary


# %% Part 11: checks of the math
# (a) The FFT model spectrum equals E|DFT|^2 computed directly from the full n x n covariance,
#     with each oscillator's covariance built from its state matrix and the Lyapunov equation.
# (b) Example: if the EO alpha frequency moves between trials while the true decay stays 280 ms,
#     the pooled fit reports a shorter EO decay. Fitting one frequency per trial recovers 280 ms.
# (c) Bootstrap tables: every p-value and statistic can be recomputed from the saved refits.
def full_covariance(t, kernel, n):
    cov = np.zeros((n, n))
    for h in (0, 3):
        r = np.exp(-1 / (fs * np.exp(t[h + 1])))
        w = t[h] * 2 * np.pi / fs
        if kernel == "ar2":
            M = np.array([[2 * r * np.cos(w), -r * r], [1.0, 0.0]])
            Q = np.diag([1.0, 0.0])
        else:
            M = r * np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])
            Q = np.eye(2)
        P = solve_discrete_lyapunov(M, Q)        # stationary state covariance
        col = [P[0, 0]]
        for _ in range(1, n):
            P = M @ P                            # E[s_{t+k} s_t'] = M^k P
            col.append(P[0, 0])
        cov += toeplitz(col) * np.exp(t[h + 2]) / col[0]
    cov += toeplitz(np.exp(-np.arange(n) / fs / np.exp(t[6]))) * np.exp(t[7])
    return cov + np.eye(n) * np.exp(t[8])


def direct_welch(x, kernel):
    # E|DFT|^2 of one Hann window, from the full covariance, at the fitted bins
    n = int(fs * welch_s)
    freq = np.arange(n // 2 + 1) * fs / n
    mask = (freq >= fit_band[0]) & (freq <= fit_band[1])
    np.testing.assert_allclose(grid()[0], freq[mask])
    D = np.exp(-2j * np.pi * np.outer(np.arange(n // 2 + 1)[mask], np.arange(n)) / n)
    win = signal.get_window("hann", n)
    D = D * win / np.linalg.norm(win)
    return np.stack([2 / fs * ((D @ full_covariance(row, kernel, n)) * D.conj()).real.sum(axis=1) for row in x])


def per_trial_frequency_fit(trials, x0):
    # Decays, variances and background shared across trials, one alpha frequency per trial.
    # The two conditions don't share anything here, so each is fit on its own.
    hz = grid()[0]
    fitted = []
    for c in range(2):
        y = trials[:, c, :]
        n = len(y)
        band = (hz >= 8.0) & (hz <= 13.5)
        start = np.r_[x0[c, 1:], hz[band][y[:, band].argmax(axis=1)]]
        lo = np.r_[low[1:], np.full(n, low[0])]
        hi = np.r_[high[1:], np.full(n, high[0])]

        def residual_and_jacobian(z):
            theta = np.column_stack([z[8:], np.tile(z[:8], (n, 1))])     # one row per trial
            m, dm = model_spectra(theta, "rotation", gradients=True)
            v = y / m - 1
            dev = v - np.log(y / m)
            small = abs(v) < 1e-4
            a = v[small]
            dev[small] = a * a * (0.5 + a * (-1 / 3 + a * (0.25 - a / 5)))
            r = np.sign(v) * np.sqrt(2 * dev)
            factor = -np.divide(v, r, out=np.ones_like(v), where=abs(r) > 1e-14) / m
            d = dm.transpose(0, 2, 1) * factor[:, :, None]
            J = np.zeros((n, len(hz), 8 + n))
            J[:, :, :8] = d[:, :, 1:]
            for i in range(n):
                J[i, :, 8 + i] = d[i, :, 0]
            return r.ravel(), J.reshape(n * len(hz), 8 + n)

        res = least_squares(lambda z: residual_and_jacobian(z)[0], start, jac=lambda z: residual_and_jacobian(z)[1],
                            bounds=(lo, hi), x_scale="jac", gtol=1e-10, ftol=1e-10, xtol=1e-10)
        if not res.success:
            raise RuntimeError(res.message)
        fitted.append(res.x)
    return np.stack(fitted)


def frequency_spread_example():
    for k in ("rotation", "ar2"):
        x = simulation_truth("M3")
        direct = direct_welch(x, k)
        fast = model_spectra(x, k).sum(axis=1)
        print(f"{k}: largest relative difference between FFT model and full covariance: {np.max(abs(fast / direct - 1)):.2e}")
        np.testing.assert_allclose(fast, direct, rtol=1e-10)

    truth = simulation_truth("M0")
    truth[:, 1] = np.log(0.280)                     # true alpha decay 280 ms in both conditions
    w = np.array([8 * trial_weight(3625)] * 2)      # 8 trials of 29 s per condition
    rows = []
    for delta in (0.0, 0.25, 0.5, 0.75):
        # EO: four trials at 10.2 - delta Hz and four at 10.2 + delta. EC: eight at 10.2 Hz.
        lo_f, hi_f = truth.copy(), truth.copy()
        lo_f[0, 0] -= delta
        hi_f[0, 0] += delta
        two = np.stack([direct_welch(t, "rotation") for t in (lo_f, hi_f)])
        P = two.mean(axis=0)                        # exact expected pooled spectrum
        scale = P.mean() * fs / 2
        fits = fit_models((P / scale, w, scale))
        for f in fits.values():
            m = direct_welch(f.x, "rotation") * scale
            np.testing.assert_allclose(np.sum(w[:, None] * (np.log(m / P) + P / m - 1)), f.loss, rtol=1e-9, atol=1e-9)
        x = fits["M3"].x
        sep = per_trial_frequency_fit(np.repeat(two / scale, 4, axis=0), x)
        np.testing.assert_allclose(np.exp(sep[:, 0]), 0.28, atol=1e-6)      # alpha decay recovered
        np.testing.assert_allclose(np.exp(sep[:, 5]), 0.025, atol=1e-6)     # background time constant
        np.testing.assert_allclose(sep[0, 8:], np.repeat([10.2 - delta, 10.2 + delta], 4), atol=1e-6)
        if delta == 0.5:
            alpha = np.stack([model_spectra(t)[:, 0] for t in (lo_f, hi_f)]).mean(axis=0)
            curves = alpha / alpha.max(axis=1)[:, None]
        rows.append([delta, *np.exp(x[:, 1]) * 1000, *np.exp(x[:, 6]) * 1000, *np.exp(sep[:, 0]) * 1000])
    table = pd.DataFrame(rows, columns=["offset_hz", "pooled_EO_ms", "pooled_EC_ms", "background_EO_ms",
                                        "background_EC_ms", "trial_freq_EO_ms", "trial_freq_EC_ms"])
    print(table.round(3).to_string(index=False))

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    hz = grid()[0]
    a.plot(hz, curves[0], color="k", lw=2, label="Open, 9.7 or 10.7 Hz")
    a.plot(hz, curves[1], color="0.5", lw=2, ls="--", label="Closed, 10.2 Hz")
    a.set(xlim=(7, 13.5), ylim=(0, 1.05), xlabel="Frequency (Hz)", ylabel="Fraction of peak height",
          title="Pooled alpha peak shape")
    a.legend(frameon=False)
    b.plot(table.offset_hz, table.pooled_EO_ms, "o-", color="k", lw=2, label="One frequency per condition")
    b.plot(table.offset_hz, table.trial_freq_EO_ms, "s--", color="0.5", mfc="white", lw=2, label="One frequency per trial")
    at_half = table.loc[table.offset_hz == 0.5, "pooled_EO_ms"].iloc[0]
    b.annotate(f"{at_half:.0f} ms", xy=(0.5, at_half), xytext=(9, 8), textcoords="offset points")
    b.set(xlim=(-0.04, 0.79), ylim=(120, 310), xticks=table.offset_hz, ylabel="Decay time (ms)",
          xlabel="EO frequency offset from 10.2 Hz (+/- Hz)", title="Estimated EO decay")
    b.legend(frameon=False)
    fig.suptitle("True alpha decay is 280 ms in both conditions. Background fixed, alpha power doubles with eyes closed.")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "frequency_check.pdf")
    plt.close(fig)
    return table


def check_bootstrap_table(tests_df, draws_df, models_df):
    # p_raw from the stored refits, the statistic from the stored losses, and Holm within each pair
    for r in tests_df.itertuples():
        d = draws_df[(draws_df.recording == r.recording) & (draws_df.target == r.target)]
        p = (1 + np.count_nonzero(d.statistic >= r.statistic) + d.statistic.isna().sum()) / (len(d) + 1)
        np.testing.assert_allclose(p, r.p_raw)
        loss = models_df[models_df.recording == r.recording].set_index("model").training_loss
        np.testing.assert_allclose(r.statistic, 2 * (loss[r.null] - loss["M3"]), atol=1e-9)
    for _, g in tests_df.groupby("recording"):
        p0, p1 = sorted(g.p_raw)
        np.testing.assert_allclose(np.clip([2 * p0, max(2 * p0, p1)], 0, 1), sorted(g.p_adjusted))
    print(f"{len(tests_df)} bootstrap p-values and statistics match {len(draws_df)} stored refits")


# %% Part 12: read saved results (used by time_domain.py and comparisons.py)
class Results:
    # A finished spectral run: a folder, or a zip that contains one.
    # Works for runs of this file and for the earlier ECE_566_all.py runs.
    def __init__(self, path, run_id=None):
        path = Path(path)
        if path.is_dir():
            self.zip = None
            self.root = path
            self.name = path.resolve().name
        else:
            self.zip = ZipFile(path)
            all_names = set(self.zip.namelist())
            prefixes = [n[:-len("settings.json")] for n in all_names
                        if n.endswith("settings.json") and n[:-len("settings.json")] + "summary.csv" in all_names]
            if run_id:
                prefixes = [p for p in prefixes if Path(p).name == run_id]
            if len(prefixes) != 1:
                raise ValueError(f"pick one run with run_id, found {prefixes}")
            self.root = prefixes[0]
            self.name = Path(self.root).name
        self.settings = json.load(self.open("settings.json"))

    def open(self, name):
        if self.zip is None:
            return (self.root / name).open("rb")
        return self.zip.open(self.root + name)

    def csv(self, name):
        return pd.read_csv(self.open(name), compression="gzip" if name.endswith(".gz") else None)

    def names(self, prefix=""):
        # file names inside the run, relative to it
        if self.zip is None:
            return sorted(p.relative_to(self.root).as_posix() for p in (self.root / prefix).rglob("*") if p.is_file())
        return sorted(n[len(self.root):] for n in self.zip.namelist()
                      if n.startswith(self.root + prefix) and not n.endswith("/"))


# %% Part 13: run
if __name__ == "__main__":
    if run_checks:
        frequency_spread_example()
    if run_simulation:
        run_simulation_study()
    if run_eeg:
        run_all_recordings()
