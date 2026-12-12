"""Figures for the paper, drawn from committed result files only (no shots or caches needed).

  fig_rules.pdf   Test error among kept shots relative to alpha, per experiment, for the four rules
                  (results/m4_guarantees.csv; MWPM gap, RL-optimized prior).
  fig_budget.pdf  Labelled calibration shots needed to certify alpha with probability one half, r = 10
                  (results/p7_budget.csv; MWPM gap, RL-optimized prior).
  fig_shift.pdf   Share of certified source-target pairs failing on the target, with 90% cluster-bootstrap
                  intervals (results/p8_shift_intervals.csv; MWPM gap, RL-optimized prior, threshold moved as is).
  fig_reliability.pdf  Observed Test error against mean q in ten equal-mass bins, raw and recalibrated, d = 3, 5, 7
                  at r = 10 (results/p9_reliability.csv; MWPM gap, RL-optimized prior).

Writes paper/figs/. Sized for one REVTeX column (3.4 in), fig_reliability for the page width (7.0 in); fonts match
the text (Computer Modern).
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qeccal import plotting  # noqa: E402
from qeccal.guarantees.budget import zero_error_kept  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
RES = REPO / "results"
OUT = REPO / "paper" / "figs"
COL_W = 3.4
PAGE_W = 7.0
ALPHAS = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
ALPHA_LABELS = (r"$10^{-3}$", r"$3{\times}10^{-3}$", r"$10^{-2}$", r"$3{\times}10^{-2}$", r"$10^{-1}$")
GREY = "#7a7a7a"
META = {"CreationDate": None, "ModDate": None}   # reproducible files


def style():
    plotting.apply()
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.titlesize": 8, "axes.unicode_minus": False, "lines.markersize": 3.5, "axes.labelcolor": plotting.INK,
        "xtick.labelcolor": plotting.INK, "ytick.labelcolor": plotting.INK, "legend.labelcolor": plotting.INK,
    })


def fig_rules():
    m = pd.read_csv(RES / "m4_guarantees.csv")
    m = m[(m.method == "mwpm_gap") & (m.prior == "rl") & m.keep.notna()].copy()
    floor = 0.035                                         # experiments with no kept errors are drawn here
    m["y"] = np.maximum(m.test_rate / m.alpha, floor)
    rules = [("ltt", "Learn-then-Test"), ("plugin", "plug-in"), ("naive_platt", "Platt $q$"), ("naive_raw", "raw $q$")]
    rng = np.random.default_rng(0)                       # jitter only
    fig, ax = plt.subplots(figsize=(COL_W, 2.35))
    for j, (rule, label) in enumerate(rules):
        for i, a in enumerate(ALPHAS):
            v = m[(m.rule == rule) & (m.alpha == a)]
            x = i + (j - 1.5) * 0.2 + rng.uniform(-0.055, 0.055, len(v))
            sig = v.sig_exceed.values == 1
            ax.scatter(x[~sig], v.y.values[~sig], s=5, facecolors="none", edgecolors=plotting.C[j], linewidths=0.5,
                       alpha=0.7, label=label if i == 0 else None, rasterized=True)
            ax.scatter(x[sig], v.y.values[sig], s=6, color=plotting.C[j], linewidths=0, rasterized=True)
    ax.axhline(1, color=plotting.INK, lw=0.7)
    ax.set_yscale("log")
    ax.set_ylim(floor * 0.75, 20)
    ax.set_yticks([floor, 0.1, 1, 10], ["0", r"$10^{-1}$", r"$10^{0}$", r"$10^{1}$"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.FixedLocator(np.outer([0.1, 1], np.arange(2, 10)).ravel()))
    ax.axhspan(floor * 0.75, floor * 1.45, color=plotting.GRID, alpha=0.35, lw=0)
    ax.set_xticks(range(len(ALPHAS)), ALPHA_LABELS)
    ax.set_xlabel(r"target $\alpha$")
    ax.set_ylabel(r"Test error among kept / $\alpha$")
    ax.grid(axis="x", visible=False)
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, handletextpad=0.1, columnspacing=0.9,
                    borderaxespad=0.1, markerscale=1.6)
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.savefig(OUT / "fig_rules.pdf", dpi=600, metadata=META)
    plt.close(fig)


def fig_budget():
    b = pd.read_csv(RES / "p7_budget.csv")
    b = b[(b.method == "mwpm_gap") & (b.prior == "rl") & (b.rounds == 10)].dropna(subset=["cal_needed"])
    best = b.sort_values("cal_needed").groupby(["distance", "alpha"], as_index=False).first()
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    for k, (d, g) in enumerate(best.groupby("distance")):
        g = g.sort_values("alpha")
        lb = g.zero_error_lower_bound.values == 1
        ax.plot(g.alpha, g.cal_needed, "-", color=plotting.C[k], lw=1.1, label=f"$d={d}$")
        ax.plot(g.alpha[~lb], g.cal_needed[~lb], plotting.MK[k], color=plotting.C[k], ms=3.5)
        ax.plot(g.alpha[lb], g.cal_needed[lb], plotting.MK[k], mfc="white", color=plotting.C[k], ms=3.5, mew=0.8)
    grid = np.logspace(-6, -2, 50)
    ax.plot(grid, [zero_error_kept(a, 0.05) for a in grid], "--", color=GREY, lw=0.8, label="no errors, keep all")
    ax.axhline(15000, color=GREY, lw=0.8, ls=":")
    ax.text(1.15e-6, 15000 * 1.25, "15,000 Calibrate shots", fontsize=6.5, color=GREY, va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"target $\alpha$")
    ax.set_ylabel("labelled calibration shots")
    ax.legend(loc="upper right", handlelength=1.6)
    fig.savefig(OUT / "fig_budget.pdf", metadata=META)
    plt.close(fig)


def fig_shift():
    s = pd.read_csv(RES / "p8_shift_intervals.csv")
    s = s[(s.study == "p5") & (s.method == "mwpm_gap") & (s.prior == "rl") & (s.transfer == "threshold")]
    axes_ = [("same", "same experiment"), ("patch", "other patch"), ("basis", "other basis"),
             ("pooled", "pooled patches"), ("sim", "simulation")]
    colors = [GREY] + plotting.C
    marks = ["o", "o", "s", "^", "D"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    for j, (name, label) in enumerate(axes_):
        v = s[s.axis == name].set_index("alpha").reindex(list(ALPHAS))
        x = np.arange(len(ALPHAS)) + (j - 2) * 0.14
        ax.errorbar(x, 100 * v.share, yerr=[100 * (v.share - v.lo), 100 * (v.hi - v.share)], fmt=marks[j],
                    color=colors[j], ms=3.2, capsize=1.5, elinewidth=0.8, capthick=0.8, label=label,
                    mfc="white" if name == "same" else colors[j])
    ax.set_xticks(range(len(ALPHAS)), ALPHA_LABELS)
    ax.set_xlabel(r"target $\alpha$")
    ax.set_ylabel("certified pairs failing (%)")
    ax.set_ylim(-1.5, 40)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2, handletextpad=0.2, columnspacing=0.8)
    fig.savefig(OUT / "fig_shift.pdf", metadata=META)
    plt.close(fig)


def fig_reliability():
    r = pd.read_csv(RES / "p9_reliability.csv")
    cals = [("raw", "raw", plotting.C[3], plotting.MK[3]), ("platt", "Platt", plotting.C[2], plotting.MK[2]),
            ("isotonic", "isotonic", plotting.C[0], plotting.MK[0])]
    lim = (1e-7, 0.7)
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, 2.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.17, top=0.86, wspace=0.08)   # saved width close to PAGE_W
    for ax, (d, g) in zip(axes, r.groupby("distance")):
        ax.plot(lim, lim, "--", color=GREY, lw=0.8, label="perfect calibration", zorder=1)
        for cal, label, color, mk in cals:
            v = g[g.calibrator == cal].sort_values("bin")
            hit = v.errors.values > 0
            ax.plot(v.mean_q[hit], v.err_rate[hit], "-", color=color, lw=0.8, zorder=2)
            ax.errorbar(v.mean_q[hit], v.err_rate[hit], yerr=[v.err_rate[hit] - v.lo[hit], v.hi[hit] - v.err_rate[hit]],
                        fmt=mk, color=color, ms=3.2, elinewidth=0.7, capsize=0, label=label, zorder=3)
            for x, hi in zip(v.mean_q[~hit], v.hi[~hit]):     # no error in the bin: 95% upper limit
                ax.plot(x, hi, mk, mfc="white", mec=color, ms=3.2, mew=0.7, zorder=3)
                ax.annotate("", xy=(x, hi / 3), xytext=(x, hi), zorder=3,
                            arrowprops={"arrowstyle": "-|>", "lw": 0.7, "color": color, "mutation_scale": 5,
                                        "shrinkA": 1.6, "shrinkB": 0})
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*lim)
        ax.set_ylim(1e-5, lim[1])
        ax.set_title(f"$d={d}$ ({g.n_exp.iloc[0]} experiments)")
        ax.set_xticks([1e-7, 1e-5, 1e-3, 1e-1])
        ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[0].set_ylabel("observed error rate in bin")
    axes[1].set_xlabel("mean predicted probability of error $q$ in bin")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h[1:] + h[:1], lab[1:] + lab[:1], loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=4,
               handletextpad=0.3, columnspacing=1.6, borderaxespad=0)
    fig.savefig(OUT / "fig_reliability.pdf", metadata=META)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    fig_rules()
    fig_budget()
    fig_shift()
    fig_reliability()


if __name__ == "__main__":
    main()
