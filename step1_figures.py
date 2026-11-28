"""
ECE 566 project, Step 1 figures: Experiment 2 (decay changes, background fixed)
Rahiya Rasheed and Anant Goyal

Reads the Step 1 Monte Carlo results and draws one figure with two panels:
  (a) how often each model says "alpha changed" as the true alpha decay ratio grows
      (solid = correct detection on alpha; dashed = false alarm on beta, which never changed)
  (b) the estimated alpha decay ratio vs the true one (the diagonal is a perfect estimator)
Error bars in (a) are 95% Wilson intervals for a proportion out of n repeats;
in (b) they are the middle 95% of the estimates across repeats.

Run (from a terminal):
    python step1_figures.py                       # uses results_step1_200reps/
    python step1_figures.py --results results_step1_20reps

Outputs:
    figures/exp2_detection.png  (and .pdf)
    <results>/exp2_table.csv    the numbers plotted, plus the beta x1.5 case
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

ALPHA_CASES = ["none", "alpha1.25", "alpha1.5", "alpha2.5"]
ALPHA_RATIO = {"none": 1.0, "alpha1.25": 1.25, "alpha1.5": 1.5, "alpha2.5": 2.5}   # x position of each case
COLORS = {"full": "#2a78d6", "control": "#eb6834"}            # blue / orange
MARKERS = {"full": "o", "control": "s"}
NAMES = {"full": "full model (1/f background)", "control": "control (white-noise background)"}
INK, MUTED, GRID = "#222222", "#666666", "#e3e3e3"


def wilson(k, n, z=1.96):
    """95% interval for a proportion k/n (better than +-2SE when k is near 0 or n)."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def load(results):
    reps = pd.concat([pd.read_csv(os.path.join(results, f"reps_{c}.csv"))
                      for c in ALPHA_CASES + ["beta1.5"]], ignore_index=True)
    reps["flag"] = reps.decision == "changed"
    return reps


def table(reps):
    rows = []
    for (case, model, rhythm), g in reps.groupby(["case", "model", "rhythm"]):
        n, k = len(g), int(g.flag.sum())
        lo, hi = wilson(k, n)
        rows.append(dict(case=case, model=model, rhythm=rhythm, n=n,
                         true_ratio=float(np.exp(g.truth.iloc[0])),
                         flagged=k / n, flagged_lo=lo, flagged_hi=hi,
                         est_ratio_mean=float(np.exp(g.est.mean())),
                         est_ratio_p2_5=float(np.exp(g.est.quantile(0.025))),
                         est_ratio_p97_5=float(np.exp(g.est.quantile(0.975)))))
    return pd.DataFrame(rows)


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def draw(t, out_png):
    a = t[t.case.isin(ALPHA_CASES)].copy()
    a["x"] = a.case.map(ALPHA_RATIO)          # beta's own true ratio is 1 in every case, so plot by alpha's
    a = a.sort_values("x")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8))

    # (a) detection on alpha (solid) and false alarm on beta (dashed)
    for model in ["full", "control"]:
        c = COLORS[model]
        for rhythm, ls, filled in [("alpha", "-", True), ("beta", "--", False)]:
            d = a[(a.model == model) & (a.rhythm == rhythm)]
            x = d.x.values * (1.0 if model == "full" else 1.015)   # small offset so bars don't overlap
            ax1.errorbar(x, d.flagged, yerr=[d.flagged - d.flagged_lo, d.flagged_hi - d.flagged],
                         color=c, ls=ls, lw=2, marker=MARKERS[model], ms=7,
                         mfc=c if filled else "white", mec=c, mew=1.5, capsize=3, elinewidth=1)
    ax1.axhline(0.05, color=MUTED, lw=1, ls=":")
    ax1.text(1.95, 0.065, "5% line", color=MUTED, fontsize=8, va="bottom", ha="center")
    ax1.set_xscale("log")
    ax1.set_xticks([1, 1.25, 1.5, 2.5]); ax1.set_xticklabels(["1", "1.25", "1.5", "2.5"])
    ax1.minorticks_off()
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_xlabel("true alpha decay ratio (eyes closed / open)", color=INK, fontsize=9)
    ax1.set_ylabel('share of repeats called "changed"', color=INK, fontsize=9)
    ax1.set_title("(a) detection (alpha) and false alarm (beta)", color=INK, fontsize=10, loc="left")
    style(ax1)

    # (b) estimated vs true alpha ratio
    lim = [0.85, 5.5]
    ax2.plot(lim, lim, color=MUTED, lw=1, ls=":")
    for model in ["full", "control"]:
        d = a[(a.model == model) & (a.rhythm == "alpha")]
        x = d.x.values * (1.0 if model == "full" else 1.015)
        ax2.errorbar(x, d.est_ratio_mean,
                     yerr=[d.est_ratio_mean - d.est_ratio_p2_5, d.est_ratio_p97_5 - d.est_ratio_mean],
                     color=COLORS[model], lw=2, marker=MARKERS[model], ms=7, capsize=3, elinewidth=1)
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xticks([1, 1.25, 1.5, 2.5]); ax2.set_xticklabels(["1", "1.25", "1.5", "2.5"])
    ax2.set_yticks([1, 1.5, 2, 3, 4, 5]); ax2.set_yticklabels(["1", "1.5", "2", "3", "4", "5"])
    ax2.minorticks_off()
    ax2.set_xlim(0.92, 2.8); ax2.set_ylim(*lim)
    ax2.set_xlabel("true alpha decay ratio", color=INK, fontsize=9)
    ax2.set_ylabel("estimated ratio (mean, middle 95%)", color=INK, fontsize=9)
    ax2.set_title("(b) estimated vs true change", color=INK, fontsize=10, loc="left")
    style(ax2)

    # one legend for both panels: colour/marker = model, line style = which rhythm
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLORS[mm], marker=MARKERS[mm], lw=2, ms=7, label=NAMES[mm])
               for mm in ["full", "control"]]
    handles += [Line2D([], [], color=MUTED, lw=2, ls="-", marker="o", label="alpha flagged (detection)"),
                Line2D([], [], color=MUTED, lw=2, ls="--", marker="o", mfc="white",
                       label="beta flagged (false alarm)"),
                Line2D([], [], color=MUTED, lw=1, ls=":", label="(b) estimate = truth")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.01))
    n = int(a.n.iloc[0])
    fig.text(0.99, 0.985, f"{n} repeats per point", ha="right", va="top", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_png.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Experiment 2 figure from the Step 1 results")
    ap.add_argument("--results", default=os.path.join(HERE, "results_step1_200reps"))
    ap.add_argument("--out", default=os.path.join(HERE, "figures", "exp2_detection.png"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    t = table(load(args.results))
    t.to_csv(os.path.join(args.results, "exp2_table.csv"), index=False)
    draw(t, args.out)

    show = t.assign(flag_ci=t.apply(lambda r: f"{r.flagged_lo:.2f}-{r.flagged_hi:.2f}", axis=1))
    print(show[["case", "rhythm", "model", "n", "true_ratio", "flagged", "flag_ci", "est_ratio_mean",
                "est_ratio_p2_5", "est_ratio_p97_5"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nSaved", args.out)


if __name__ == "__main__":
    main()
