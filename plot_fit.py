# Step 0: plot the periodogram with the fitted model for one eyes-open and one eyes-closed trial.
import numpy as np
import matplotlib.pyplot as plt
import ece566_project as m      # importing does not run Part 11 (it sits under __main__)

trials = m.load_channel(m.data_file, m.channel)
f, P_first = m.periodogram(trials[m.open_trials[0] - 1])
scale = m.band_variance(f, P_first)          # same scaling as the main script

def smooth(f, P, width=0.5):
    # average the periodogram in 0.5 Hz bins so the shape is easier to see
    edges = np.arange(f[0], f[-1] + width, width)
    idx = np.digitize(f, edges)
    fc = np.array([f[idx == i].mean() for i in np.unique(idx)])
    Pc = np.array([P[idx == i].mean() for i in np.unique(idx)])
    return fc, Pc

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, k, label in [(axes[0], 1, "eyes open"), (axes[1], 9, "eyes closed")]:
    f, P = m.periodogram(trials[k - 1])
    P = P / scale
    theta, cov = m.fit_map(f, P)
    p = m.unpack(theta)

    ax.loglog(f, P, color="0.85", lw=0.5, label="periodogram (raw)")
    ax.loglog(*smooth(f, P), color="k", lw=1.2, label="periodogram (0.5 Hz average)")
    ax.loglog(f, m.model_spectrum(f, theta), color="C3", lw=2, label="fitted model (total)")
    ax.loglog(f, m.rhythm_spectrum(f, p["f_a"], p["tau_a"], p["V_a"]), "--", color="C0",
              label=f"alpha: {p['f_a']:.1f} Hz, tau {1e3 * p['tau_a']:.0f} ms")
    ax.loglog(f, m.rhythm_spectrum(f, p["f_b"], p["tau_b"], p["V_b"]), "--", color="C2",
              label=f"beta: {p['f_b']:.1f} Hz, tau {1e3 * p['tau_b']:.0f} ms")
    ax.loglog(f, m.background_spectrum(f, p["B"], p["chi"]), ":", color="C1", lw=2,
              label=f"1/f background: slope {p['chi']:.2f}")
    ax.set_title(f"Trial {k} ({label}), channel {m.channel}")
    ax.set_xlabel("frequency (Hz)")
    ax.set_xticks([4, 8, 13, 20, 30, 45]); ax.set_xticklabels([4, 8, 13, 20, 30, 45])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())   # hide the extra minor tick labels
    ax.set_ylim(1e-4, 1)
    ax.legend(fontsize=7, loc="lower left")
axes[0].set_ylabel("power (scaled)")
fig.tight_layout()
fig.savefig("fit_open_vs_closed.png", dpi=150)
plt.show()
