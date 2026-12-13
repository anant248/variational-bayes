# neural-dynamics-inference

Analysis pipeline for multichannel EEG. It looks at the hidden state of a dynamic brain signal from noisy, partially observed recordings: how many dimensions the state has, whether it changes with time, and whether a linear Gaussian model is enough to describe it. The goal is not just a model that fits, but an understanding of why it fits, which assumptions it depends on, and what happens when those assumptions are not perfect.

The project has two parts so far:

1. **The latent state** (`experiments/`, `src/`): data hygiene, stationarity, dimension, nonlinearity, and a linear dynamical model read as a rotational Ornstein-Uhlenbeck process.
2. **Eyes open vs eyes closed** (`spectral_domain.py`, `time_domain.py`, `comparisons.py`): when the eyes close, does the alpha rhythm's decay time change, or does the background change? Estimated channel by channel in the spectral domain and in the time domain, then compared.

## Part 1: the latent state

Model:

$$
x_{k+1} = A x_k + w_k,\qquad y_k = H x_k + v_k,
$$

fit by Kalman EM, then read in continuous time as

$$
dx_t = A_c x_t\,dt + dW_t,\qquad \mathrm{Cov}(dW_t) = D\,dt.
$$

This is a multivariate Ornstein-Uhlenbeck process. $A_c$ is not assumed symmetric, so the process can rotate (it is not time-reversible). Solving the Lyapunov equation $A_c\Pi + \Pi A_c^\top = -D$ gives the stationary covariance $\Pi$, and the antisymmetric part of $A_c\Pi$ is the rotation. A rotational OU process is the model for the latent state of the EEG.

### Questions

1. Is the data clean enough to model, and which trials or channels need a decision?
2. Is there one time-invariant state, or several regimes?
3. How many latent dimensions hold up on held-out trials?
4. Is a linear Gaussian latent model enough, or is there nonlinearity or irreversibility it misses?
5. How does the fitted drift split into landscape (stationary covariance), dissipation and rotation, and how stable is that across trials?

### Scripts

**`characterize.py`**: hygiene table and outlier flags, per-trial peak events, channel-averaged spectra, dominant rhythm (peak above a 1/f background), decimation factor, envelope bimodality, stationarity sweep (within- vs between-trial covariance distance as the window grows), band-power drift, held-out variance by dimension, correlation times.

**`nonlinearity.py`**: two tests on the decimated latents against phase-randomized surrogates. Does a cubic one-step predictor beat a linear one out of sample? Are lagged cross-covariances antisymmetric (rotation) beyond what independent-phase surrogates give?

**`fit_lds.py`**: VAR(p) in companion form as the starting point, then Kalman EM on the training trials. Reports modes and held-out log-likelihood. Checks lag-1 innovation correlation on real held-out trials against data simulated at the original rate and passed through the same decimation. Converts to continuous time (Van Loan), solves the Lyapunov equation for the stationary covariance, splits the drift into symmetric and antisymmetric parts, and refits each trial separately to check how consistent the rhythm is.

**`mismatch_sweep.py`**: Kalman filter log-likelihood of a simulated LDS as one entry of $A$ is moved away from its true value.

**`run_filter_demo.py`**: Kalman filter and RTS smoother on a simulated LDS with a change point, with RMSE against the true latent.

Design choices:

- Flags never delete anything. Channel exclusions are passed on the command line (`--exclude trial:channel`) and interpolated from the other channels, so every exclusion is on record.
- Decimation is anti-aliased. The factor is the largest one leaving less than 0.1% of power above the new Nyquist.
- PCs and model parameters are fit on the first 8 trials and scored on the last 8.

## Part 2: eyes open vs eyes closed

Alpha gets stronger when the eyes close. A narrower, taller alpha peak can come from a rhythm that decays more slowly or from a change in the background under it, so the model has to separate the two.

Each channel is modeled as two damped oscillators (alpha, beta), an AR(1) background and a white floor. With $\Delta = 1/125$ s, the autocovariance at lag $k$ is

$$
g(k) = \sum_{r \in \{\alpha,\beta\}} V_r\, e^{-k\Delta/\tau_r} \cos(2\pi f_r k\Delta) + V_b\, e^{-k\Delta/\tau_b} + V_w\,\mathbf{1}[k=0],
$$

which gives 9 parameters per condition. $\tau_\alpha$ is the alpha decay time.

**`spectral_domain.py`**: each trial is split in half before any filtering. First halves are fit and second halves are held out. Data are resampled to 125 Hz with a 50 Hz notch, and Welch spectra (4 s Hann, 50% overlap) are pooled over trials with weights from their degrees of freedom. The model's expected Welch spectrum, taper included, is fit over 4–40 Hz with a Whittle-type loss. EO and EC are fit together in four nested models:

| Model | Shared between EO and EC |
|---|---|
| M0 | alpha decay and background |
| M1 | alpha decay |
| M2 | background (time constant and variance) |
| M3 | nothing |

M1 vs M3 asks whether alpha decay changed, M2 vs M3 whether the background changed. Each comparison is scored by the loss on the held-out halves, and optionally by a parametric bootstrap with Holm correction across all channels. The file also has a simulation study with known truth (four cases) and checks of the math.

**`time_domain.py`**: the same accepted trials and first halves, read from the spectral run's `trial_log.csv`. Two estimators per channel and condition:

- CVA: past and future delay vectors (15 lags each, 4-sample gap) pooled within trials, lagged PCA, then CVA. The alpha decay comes from the 8–13.5 Hz pole $\lambda$ of the state matrix, $\tau = -1/(f_s \log|\lambda|)$, kept only if the pole shows up again at model order 6 or 10.
- Waveform VAE: one encoder shared by all channels gives a Gaussian posterior over the same 9 parameters. The decoder is the Gaussian density of 48-sample waveform blocks. Spectral estimates never enter the fit.

**`comparisons.py`**: EO vs EC summaries across recordings (median over each recording's channels first), the report figures, a refit with the background time-constant cap raised from 200 to 400 ms, and spectral vs CVA vs VAE decay ratios.

### Status

- Spectral fits are done for 10 recordings × 61 channels (610 channel pairs, 8 EO and 8 EC trials each, no trial excluded). The bootstrap tests have not been run, so these results are descriptive.
- A limit found by the math check: if the eyes-open alpha frequency moves ±0.5 Hz between trials while the true decay stays 280 ms, the pooled fit reports 194 ms. Fitting one frequency per trial gets 280 ms back. So a shorter fitted decay can come from frequency drift between trials rather than faster damping.

## Data

The EEG recordings this pipeline was built for will not be released. The code is public; the data is not.

To run and test the code, use the synthetic dataset. `make_synthetic_data.py` generates it in the same format as the real recordings, from a known rotational OU process: a 2-d OU coordinate pair rotating at 6 Hz, plus a slow 1-d OU coordinate. The true parameters are known, so the fit can be checked against them.

All scripts read a `.mat` file with a 1 × n cell array `Xcell` of (channels × samples) arrays; any recording in that format works. In Part 1 the sampling rate defaults to 250 Hz (`--fs`), and every frequency and decay rate in the output scales with it. Part 2 takes the raw rate from the file or from `raw_fs_fallback`, and expects 16 trials per recording (1–8 eyes open, 9–16 eyes closed) unless a `condition_csv` gives the labels.

## Quick start

```bash
python -m pip install -r requirements.txt
pytest -q

python experiments/make_synthetic_data.py --out data/synthetic_eeg.mat

# Part 1
python experiments/characterize.py --mat data/synthetic_eeg.mat
python experiments/nonlinearity.py --mat data/synthetic_eeg.mat
python experiments/fit_lds.py --mat data/synthetic_eeg.mat --lags 3

# Part 2, in this order
python spectral_domain.py
python time_domain.py
python comparisons.py
```

Part 2 settings are at the top of each file, not on the command line. For the synthetic data, set `data_dir = Path("data")` and `raw_fs_fallback = 250.0` in `spectral_domain.py`, `data_dir = Path("data")` in `time_domain.py`, and `spectral_results = Path("spectral_results")` and `expect = None` in `comparisons.py`. The synthetic data has no eyes-open/eyes-closed difference and its rhythm is at 6 Hz, so expect EC/EO ratios near 1 and no CVA alpha pole. With `n_jobs` above 1, run Part 2 from a terminal rather than a notebook.

Part 1 outputs (CSV, PNG, `summary.json`) go to `results/`. Part 2 writes `spectral_results/`, `time_results/` and `comparison_results/`. None of these are tracked.

## Structure

```text
neural-dynamics-inference/
├── spectral_domain.py     Part 2: joint EO/EC spectral fit, simulation study, math checks
├── time_domain.py         Part 2: CVA poles and waveform VAE on the same trials
├── comparisons.py         Part 2: EO vs EC summaries, report figures, cap check, spectral vs time
├── src/
│   ├── io.py              loading, saving, anti-aliased decimation
│   ├── hygiene.py         summary table, outlier flags, peak events
│   ├── spectral.py        PSD, rhythm peak, decimation factor, envelope
│   ├── projection.py      channel repair, PCA, held-out variance, correlation time
│   ├── pca.py             PCA fit and transform
│   ├── stationarity.py    covariance sweep, band-power drift
│   ├── nonlinearity.py    polynomial gain, surrogates, lag antisymmetry
│   ├── lds.py             VAR init, Kalman filter/smoother, EM, modes
│   ├── kalman.py          Kalman filter and RTS smoother
│   ├── likelihood.py      Gaussian log density, innovation log-likelihood
│   ├── sequential.py      windowed log-likelihood ratio between pre- and post-change models
│   ├── continuous.py      Van Loan, continuous noise, pipeline simulation, Lyapunov split
│   ├── simulate.py        synthetic trials with known parameters
│   └── pipeline.py        shared load -> project -> decimate step
├── experiments/
│   ├── make_synthetic_data.py
│   ├── characterize.py
│   ├── nonlinearity.py
│   ├── fit_lds.py
│   ├── mismatch_sweep.py
│   └── run_filter_demo.py
├── tests/
└── README.md
```

## Next

How characteristics of the brain signal change with age/medication.

How uncertainty in the learned model affects the ability to detect and respond to changes in the hidden state, and which errors in the estimated drift and noise actually change the conclusions (the rotation, the landscape, a detector built on the model).

Separating a real change in alpha decay from trial-to-trial frequency drift.

This is an ongoing thesis project.
