# ECE 566 project, file 3 of 3: comparisons
# Rahiya Rasheed and Anant Goyal
#
# Reads the results of spectral_domain.py and time_domain.py and makes the tables and figures
# for the report:
#   Part 1: read the spectral results and check that the saved tables agree with each other
#   Part 2: EO vs EC across recordings
#   Part 3: report figures (paired ratios, example spectra, channel maps)
#   Part 4: does the cap on the background time constant matter? Refit with 200 ms and 400 ms caps
#   Part 5: spectral vs time domain (CVA, VAE) decay ratios
# Each recording counts once: take the median over its channels first, then summarize
# across recordings. Everything here is descriptive.
#
# Needs spectral_domain.py in the same folder.
# Cells are marked with "# %%" so this runs as a notebook in VS Code / Jupyter.

# %% Part 0: settings
import os
for name in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[name] = "1"

import json
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullLocator

import spectral_domain as sd

spectral_results = Path("ECE566_All_Results.zip")   # file 1's output folder, or a zip of it
run_id = None                                       # only if the zip holds more than one run, e.g. "run_42acbd8eac8c"
time_dir = Path("time_results")                     # file 2's output folder. None skips Part 5
out_dir = Path("comparison_results")
example_channel = 23                                # channel shown in the example spectra
# what our data should look like. Set to None to skip these checks
expect = dict(recordings=10, channels=61, trials_per_eye=8)
check_background_cap = True                         # Part 4 refits every channel twice, takes a while
n_jobs = 4

eyes = sd.eyes
keys = ["recording", "channel"]
cols = ["alpha_tau_ms", "alpha_variance", "alpha_hz", "background_band_power", "background_tau_ms",
        "background_variance", "beta_tau_ms", "beta_hz", "beta_variance", "trial_peak_sd_hz", "white_variance"]


def recording_median(x):
    return x.groupby("recording").median(numeric_only=True)


def short_id(name):
    # "sub-010002_ICAfilt.mat" -> "010002"
    return name.split("_")[0].split("-")[-1]


# %% Part 1: read the spectral results and check them
def read_spectral(src):
    summary = src.csv("summary.csv").set_index(keys).sort_index()
    trial_log = src.csv("trial_log.csv")
    heldout = src.csv("models.csv").pivot(index=keys, columns="model", values="heldout_loss_per_bin").sort_index()
    est = {eye: src.csv(f"{eye}/estimates.csv").set_index(keys).sort_index() for eye in eyes}
    spectra = {eye: src.csv(f"{eye}/spectra.csv.gz") for eye in eyes}
    roster = src.csv("recordings.csv")

    # the saved tables should agree with each other
    assert summary.index.is_unique and not trial_log.duplicated(keys + ["trial"]).any()
    assert all(t.index.equals(summary.index) for t in [*est.values(), heldout])
    assert (heldout.idxmin(axis=1) == summary.best_heldout).all()
    for name, m in sd.targets.items():
        np.testing.assert_allclose(heldout[m] - heldout.M3, summary["heldout_gain_" + name], atol=2e-13)
    for eye in eyes:
        s, e = spectra[eye], est[eye]
        np.testing.assert_allclose(s.model, s.alpha + s.beta + s.background + s.white, rtol=3e-9)
        z = s.heldout_psd / s.model
        np.testing.assert_allclose((z - 1 - np.log(z)).groupby([s.recording, s.channel]).mean(),
                                   e.heldout_loss_per_bin, atol=2e-9)
        bg = s.groupby(keys).background.agg(["sum", "first", "last"])
        dhz = np.diff(np.sort(s.hz.unique()))[0]
        np.testing.assert_allclose(dhz * (bg["sum"] - 0.5 * (bg["first"] + bg["last"])), e.background_band_power, rtol=2e-8)

    # our dataset: every recording has all channels and 8 + 8 trials, nothing skipped or unreadable
    if expect:
        assert src.csv("file_errors.csv").empty and src.csv("skipped.csv").empty
        assert roster.recording.nunique() == expect["recordings"] and not roster.recording.str.contains("Copy").any()
        assert len(summary) == expect["recordings"] * expect["channels"]
        assert len(trial_log) == len(summary) * 2 * expect["trials_per_eye"] and trial_log.included.all()
        assert (trial_log.condition == np.where(trial_log.trial <= expect["trials_per_eye"], "EO", "EC")).all()
        assert (summary.n_EO.eq(expect["trials_per_eye"]) & summary.n_EC.eq(expect["trials_per_eye"])).all()
    print(f"spectral run {src.name}: {summary.index.get_level_values(0).nunique()} recordings, "
          f"{len(summary)} channel pairs, tables consistent")
    return dict(summary=summary, trial_log=trial_log, heldout=heldout, est=est, spectra=spectra, roster=roster)


# %% Part 2: EO vs EC across recordings
def eo_vs_ec(t, out):
    summary, est, heldout = t["summary"], t["est"], t["heldout"]
    ratios = est["EC"][cols] / est["EO"][cols]
    for col, name in [("alpha_tau_ms", "tau_ratio"), ("background_band_power", "bg_power_ratio"),
                      ("alpha_variance", "alpha_power_ratio")]:
        np.testing.assert_allclose(ratios[col], summary[name], rtol=1e-8)

    # quartiles over recordings of the recording medians
    parts = [recording_median(f[cols]).quantile([.25, .5, .75]).T.add_prefix(k)
             for f, k in zip([est["EO"], est["EC"], ratios], ["EO_", "EC_", "ratio_"])]
    pd.concat(parts, axis=1).to_csv(out / "condition_summary.csv")

    per_rec = recording_median(summary)[["tau_ratio", "bg_power_ratio", "alpha_power_ratio",
                                         "heldout_gain_decay", "heldout_gain_background"]]
    for eye in eyes:
        for v in ["alpha_tau_ms", "background_band_power", "trial_peak_sd_hz"]:
            per_rec[eye + "_" + v] = recording_median(est[eye])[v]
    per_rec["M3_bound_count"] = summary.bound.notna().groupby("recording").sum()
    per_rec["weak_count"] = summary.weak_alpha.groupby("recording").sum()
    per_rec["lowest_median_loss"] = recording_median(heldout).idxmin(axis=1)
    per_rec.to_csv(out / "per_recording.csv")

    print("\nModel with the lowest held-out loss: count over channels, count over recording medians, median loss")
    print(pd.concat([heldout.idxmin(axis=1).value_counts(), recording_median(heldout).idxmin(axis=1).value_counts(),
                     recording_median(heldout).median()], axis=1))
    print("\nHeld-out gain > 0: channels, recordings (by median), median over recordings")
    for v in ["heldout_gain_decay", "heldout_gain_background"]:
        print(f"  {v:<24} {(summary[v] > 0).sum():5d} {(per_rec[v] > 0).sum():4d}   {per_rec[v].median():.4g}")
    cap_ms = 1000 * np.exp(sd.high[6])
    at_cap = (summary[["bg_tau_EO_ms", "bg_tau_EC_ms"]].max(axis=1) >= cap_ms * np.exp(-.001)).sum()
    print(f"\nBackground time constant at its {cap_ms:.0f} ms cap in at least one condition: {at_cap} channels")
    print("\nAlpha decay ratio EC/EO on subsets: channels, recordings, median of recording medians, recordings > 1")
    subsets = [("all", summary.tau_ratio > 0),
               ("neither alpha weak", ~summary.weak_alpha),
               ("strong and no alpha bound", ~summary.weak_alpha & ~summary.bound.fillna("").str.contains("alpha_")),
               ("no M3 bound", summary.bound.isna()),
               (f"channel {example_channel}", summary.index.get_level_values(1) == example_channel)]
    for label, mask in subsets:
        z = recording_median(summary[mask])
        print(f"  {label:<28} {int(mask.sum()):5d} {len(z):4d}   {z.tau_ratio.median():.4g}   {int((z.tau_ratio > 1).sum())}")
    return ratios


# %% Part 3: report figures
def report_figures(t, out):
    summary, est, spectra = t["summary"], t["est"], t["spectra"]
    plt.rcParams.update({"font.family": "DejaVu Serif", "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10.4, "pdf.fonttype": 42, "axes.linewidth": .65})
    recs = sorted(summary.index.get_level_values(0).unique())
    ids = [short_id(r) for r in recs]
    n_rec = len(recs)

    # paired ratios per recording: median and middle 50% over channels
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 1.4 + 0.25 * n_rec), sharey=True)
    fig.subplots_adjust(left=.107, right=.93, bottom=.165, top=.88, wspace=.28)
    for a, col, title in zip(axs, ["tau_ratio", "bg_power_ratio"], ["Alpha decay time", "Background power, 4-40 Hz"]):
        a.set_xscale("log", base=2)
        a.set_xticks([.25, .5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
        a.set_xlim(.222, 8.25)
        a.axvline(1, ls="--", lw=1, color=".42", zorder=1)
        q = summary.groupby("recording")[col].quantile([.25, .5, .75]).unstack().loc[recs].values
        for i, (lo, mid, hi) in enumerate(q):
            if not i % 2:
                a.axhspan(i - .48, i + .48, color=".96", zorder=0)
            a.plot([lo, hi], [i, i], c=".34", lw=1.45, solid_capstyle="round")
            a.plot(mid, i, "o", ms=5.2, mec="black", mfc="k" if mid >= 1 else "white")
            a.text(1.025, i, f"{mid:.2f}", va="center", transform=a.get_yaxis_transform(), fontsize=9.4)
        a.set_yticks(range(n_rec), ids)
        a.set_ylim(n_rec - .4, -.6)
        a.set_title(title, loc="left", fontsize=11.7, weight="bold", pad=7)
        a.set_xlabel("Eyes closed / eyes open")
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
    fig.savefig(out / "paired_ratios.pdf")
    plt.close(fig)

    # fitted spectra at one channel, first and last recording
    fig, axs = plt.subplots(2, 2, figsize=(10, 5.8), sharex=True, sharey="row")
    fig.subplots_adjust(left=.101, right=.976, bottom=.105, top=.845, wspace=.11, hspace=.37)
    for i, r in enumerate([recs[0], recs[-1]]):
        for j, eye in enumerate(eyes):
            a = axs[i, j]
            s = spectra[eye]
            x = s[(s.recording == r) & (s.channel == example_channel)]
            y = est[eye].loc[(r, example_channel)]
            for col, color, style, lw in [("train_psd", ".58", "-", 1.2), ("model", "black", "-", 1.5),
                                          ("alpha", "#115790", "--", 1.65), ("background", "#ab4c26", "-.", 1.5)]:
                a.semilogy(x.hz, x[col], c=color, ls=style, lw=lw)
            a.set_title(f"{short_id(r)}   /   {eye}     " + r"$\tau_\alpha$" + f" = {y.alpha_tau_ms:.0f} ms",
                        loc="left", fontsize=11)
            a.set_xlim(*sd.fit_band)
            a.set_xticks([4, 10, 15, 20, 25, 30, 35, 40])
            if j == 0:
                a.set_ylabel("Power density")
            if i == 1:
                a.set_xlabel("Frequency (Hz)")
            a.grid(axis="y", lw=.55, c=".9")
    fig.legend(axs[0, 0].lines, ["Welch spectrum", "Full fit", "Alpha", "Coloured background"],
               loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.515, 1))
    fig.savefig(out / "spectra.pdf")
    plt.close(fig)

    # recording x channel maps of alpha decay and background power
    n_ch = int(summary.index.get_level_values(1).max())
    channel_ticks = [1] + list(range(10, n_ch - 4, 10)) + [n_ch]
    fig, axs = plt.subplots(2, 2, figsize=(10.6, 5.6))
    fig.subplots_adjust(left=.089, right=.958, top=.92, bottom=.095, wspace=.35, hspace=.46)
    for i, (col, title, lo, hi, marks) in enumerate([("alpha_tau_ms", "Alpha decay (ms)", 25, 1000, [25, 50, 100, 250, 500, 1000]),
                                                     ("background_band_power", "Background power", .1, 12, [.1, .3, 1, 3, 10])]):
        for j, eye in enumerate(eyes):
            a = axs[i, j]
            x = est[eye][col].unstack().reindex(index=recs, columns=range(1, n_ch + 1)).values
            im = a.imshow(x, norm=LogNorm(lo, hi, clip=True), cmap="viridis", interpolation="none", aspect="auto")
            a.set_title(eye + "   /   " + title, loc="left", fontsize=11, weight="bold")
            a.set_yticks(range(n_rec), ids, fontsize=9)
            a.set_xticks(np.array(channel_ticks) - 1, channel_ticks, fontsize=9)
            a.set_xlabel("Channel", fontsize=9)
            a.tick_params(axis="both", length=2)
            bar = fig.colorbar(im, ax=a, ticks=marks, pad=.022, fraction=.04)
            bar.ax.yaxis.set_minor_locator(NullLocator())
            bar.set_ticklabels([str(v) for v in marks])
            bar.ax.tick_params(labelsize=8.3)
    fig.savefig(out / "channel_maps.pdf")
    plt.close(fig)


# %% Part 4: does the background time cap matter?
# Refit every channel from its saved full-precision Welch spectra, once with the original 200 ms
# cap on the background time constant and once with 400 ms. At 200 ms we should get the
# original fits back.
def cap_inputs(src):
    for name in src.names("checkpoints/"):
        if not name.endswith(".npz"):
            continue
        with np.load(BytesIO(src.open(name).read()), allow_pickle=False) as a:
            info = json.loads(a["meta"].item())
            if "paired" not in info:
                continue
            train_len = [[t["train_samples"] for t in info["trials"] if t["condition"] == e and t["included"]] for e in eyes]
            test_len = [[t["test_samples"] for t in info["trials"] if t["condition"] == e and t["included"]] for e in eyes]
            # the held-out spectra get the training weights, fine if each trial's halves weigh the same
            assert [[sd.trial_weight(n) for n in g] for g in train_len] == [[sd.trial_weight(n) for n in g] for g in test_len]
            yield info["recording"], info["channel"], train_len, a["spectra"]


def refit_with_caps(item):
    rec, ch, lengths, saved = item
    weights = np.array([sum(sd.trial_weight(n) for n in group) for group in lengths])

    def as_spectrum(y):
        scale = y.mean() * sd.fs / 2
        return np.maximum(y / scale, 1e-16), weights, scale

    train = as_spectrum(saved[:, 0, :])
    test = as_spectrum(saved[:, 1, :])
    row = dict(recording=rec, channel=ch)
    for cap in (200, 400):
        upper = sd.high.copy()
        upper[6] = np.log(cap / 1000)
        fits = sd.fit_models(train, "rotation", upper)
        eo, ec = sd.fit_table(fits["M3"], train[2], "rotation")
        loss = {m: sd.heldout_loss(f, train[2], test, "rotation") for m, f in fits.items()}
        row.update({f"{k}_{cap}": v for k, v in dict(
            alpha=ec["alpha_tau_ms"] / eo["alpha_tau_ms"],
            T=ec["background_tau_ms"] / eo["background_tau_ms"],
            G=ec["background_band_power"] / eo["background_band_power"],
            gain_decay=loss["M1"] - loss["M3"], gain_bg=loss["M2"] - loss["M3"],
            T_EO=eo["background_tau_ms"], T_EC=ec["background_tau_ms"],
            capped=max(eo["background_tau_ms"], ec["background_tau_ms"]) >= cap * np.exp(-.001),
            fit_loss=fits["M3"].loss, heldout=loss["M3"]).items()})
    return row


def background_cap_check(src, t, out):
    if src.settings.get("kernel") != "rotation":
        raise ValueError("the cap check assumes the rotation kernel")
    print("\nRefitting every channel with 200 ms and 400 ms background caps ...", flush=True)
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as pool:
            rows = list(pool.map(refit_with_caps, cap_inputs(src), chunksize=3))
    else:
        rows = [refit_with_caps(item) for item in cap_inputs(src)]
    chk = pd.DataFrame(rows).set_index(keys).sort_index()
    assert chk.index.equals(t["summary"].index)
    chk.to_csv(out / "background_refits.csv")
    for k, col in [("alpha", "tau_ratio"), ("G", "bg_power_ratio"), ("gain_decay", "heldout_gain_decay"),
                   ("gain_bg", "heldout_gain_background")]:
        print(f"  {k:<11} largest difference from the original fit at the 200 ms cap: "
              f"{np.max(np.abs(chk[k + '_200'] - t['summary'][col])):.3g}")
    med = recording_median(chk)
    print("Median over recordings of the recording medians:")
    print(med.median().to_string())
    print("cap   channels at cap   recordings with alpha ratio > 1   decay gain > 0   background gain > 0")
    for cap in ["200", "400"]:
        print(f"{cap:>4} {chk['capped_' + cap].sum():12d} {(med['alpha_' + cap] > 1).sum():18d} "
              f"{(med['gain_decay_' + cap] > 0).sum():21d} {(med['gain_bg_' + cap] > 0).sum():17d}")
    return chk


# %% Part 5: spectral vs time domain
def spectral_vs_time(time_dir, out):
    df = pd.read_csv(time_dir / "condition_estimates.csv")
    pairs = pd.read_csv(time_dir / "paired_channels.csv")
    rows = []
    for name, p in pairs.groupby("recording", sort=False):
        d = df[df.recording == name]
        resolved = p.cva_ratio.notna()
        row = dict(recording=name, channels=len(p), cva_paired=int(resolved.sum()))
        for eye in eyes:
            row["cva_resolved_" + eye] = int(d[d.condition == eye].cva_ms.notna().sum())
        for method in ["spectral", "cva", "vae"]:
            r = p[method + "_ratio"].dropna()
            row[method + "_ratio"] = r.median() if len(r) else np.nan
        # CVA only resolves some channels, so also give the spectral (and VAE) median on those same channels
        row["spectral_on_cva_pairs"] = p.loc[resolved, "spectral_ratio"].median() if resolved.any() else np.nan
        vae_on_cva = p.loc[resolved, "vae_ratio"].dropna()
        row["vae_on_cva_pairs"] = vae_on_cva.median() if len(vae_on_cva) else np.nan
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(out / "recording_summary.csv", index=False)

    labels = s.recording.str.replace("_ICAfilt.mat", "", regex=False).str.replace("sub-", "", regex=False)
    has_vae = df.vae_ms.notna().any()
    y = np.arange(len(s))
    fig, axes = plt.subplots(1, 3, figsize=(13, max(3, len(s) * .42 + 1.4)), constrained_layout=True)
    for ax, method, title in zip(axes[:2], ["cva", "vae"], ["CVA-resolved channels", "All channels with VAE estimates"]):
        if method == "vae" and not has_vae:
            ax.set_visible(False)
            continue
        base = s.spectral_on_cva_pairs if method == "cva" else s.spectral_ratio
        ax.scatter(base, y - .10, label="Spectral", marker="o", color="#2d6292")
        ax.scatter(s[method + "_ratio"], y + .10, label=method.upper(), marker="x", color="#a64520")
        ax.axvline(1, color=".45", linestyle="--")
        ax.set_xscale("log", base=2)
        ax.set_yticks(y, labels)
        ax.set(xlabel="Median paired decay ratio (EC / EO)", title=title)
        ax.legend()
    for eye, shift, color in [("EO", -.16, "#2d6292"), ("EC", .16, "#a64520")]:
        axes[2].barh(y + shift, s["cva_resolved_" + eye] / s.channels, height=.30, label=eye, color=color)
    axes[2].set_yticks(y, labels)
    axes[2].set(xlim=(0, 1), xlabel="Fraction of channels resolved", title="CVA alpha coverage")
    axes[2].legend()
    fig.savefig(out / "decay_comparison.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), constrained_layout=True)
    for ax, eye in zip(axes, eyes):
        sub = df[df.condition == eye]
        for method, color in [("cva", "#a64520"), ("vae", "#327d62")]:
            both = sub[["spectral_ms", method + "_ms"]].dropna()
            if len(both):
                ax.scatter(both.spectral_ms, both[method + "_ms"], s=12, alpha=.45, color=color,
                           label=f"{method.upper()} (n={len(both)})")
        ax.set(xscale="log", yscale="log", xlabel="Spectral decay (ms)", ylabel="Time-domain decay (ms)", title=eye)
        if ax.collections:
            lims = (min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1]))
            ax.plot(lims, lims, "--", color=".5", lw=.8)
            ax.set(xlim=lims, ylim=lims)
            ax.legend()
    fig.savefig(out / "EO_EC_decay.pdf")
    plt.close(fig)

    lines = []
    for method, reference in [("cva", "spectral_on_cva_pairs"), ("vae", "spectral_ratio")]:
        if method == "vae" and not has_vae:
            continue
        both = s[[method + "_ratio", reference]].dropna()
        label = method.upper()
        lines.append(f"{label}: {len(both)}/{len(s)} recordings have paired estimates.")
        if len(both):
            t, f = both.iloc[:, 0], both.iloc[:, 1]
            agree = (np.sign(t - 1) == np.sign(f - 1)).sum()
            lines.append(f"  Longer EC decay: {label} {(t > 1).sum()}/{len(t)}, spectral {(f > 1).sum()}/{len(f)}.")
            lines.append(f"  Same direction: {agree}/{len(t)}. Median recording ratios: {label} {t.median():.3f}, spectral {f.median():.3f}.")
    (out / "comparison.txt").write_text("\n".join(lines) + "\n")
    print("\n" + s.to_string(index=False))
    print("\n".join(lines))
    return s


# %% Part 6: run
if __name__ == "__main__":
    out = out_dir
    out.mkdir(parents=True, exist_ok=True)
    src = sd.Results(spectral_results, run_id)
    tables = read_spectral(src)
    eo_vs_ec(tables, out)
    report_figures(tables, out)
    if check_background_cap:
        background_cap_check(src, tables, out)
    if time_dir is not None and (Path(time_dir) / "condition_estimates.csv").exists():
        spectral_vs_time(Path(time_dir), out)
    print(f"\nTables and figures in {out.resolve()}")
