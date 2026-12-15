"""Derived numbers for the paper that the analysis scripts print only in their Markdown summaries.

Nothing here touches shots or scores: every quantity is recomputed from committed result files, with the same
definitions and seeds as the script that wrote the summary, and tests/test_paper_extras.py checks each value
against that summary.

1. Paired kept fraction (results/p4_baselines.csv): for every rule other than Learn-then-Test, the mean of
   (rule kept - Learn-then-Test kept) over experiments where both select a threshold, as in p4_baselines.md.
   Kept = kept Test shots / 15,000.
2. Cluster-bootstrap intervals for the shift shares (results/p5_shift_stats.csv): share of certified pairs failing
   under Benjamini-Hochberg at 5%, with the 90% two-way cluster-bootstrap interval and the seeds of
   scripts/p5_shift_stats.py, and the range of the share when one source patch is left out (BH redone).
3. The same for the confirmatory run (results/p6_confirmatory_r13_pairs.csv), with the seeds of
   scripts/p6_confirmatory_r13.py. This reads the committed pairs; the preregistered run is not repeated.
4. Resplit check (results/p3_validity_resplit.csv): in how many (score, prior, alpha, rule, metric) cells the
   committed split's exceed and significant shares lie inside the 5th-95th percentile range of the 200 resplits.
5. Early-abort gain (results/m6_early_abort.csv): per (distance, rounds, alpha), the median ratio of kept Test
   shots per round of hardware time, early abort over the static rule (E/S) and over the final-only ablation (E/F),
   over experiments where both rules certify, as in m6_summary.md; the share of attempts that early abort ends
   early; and the median ratio of kept Test shots per attempt, early abort over the static rule, on the same
   experiments (keep_es, not in the summary; the test recomputes it directly).
6. Logical error per cycle (results/m1_baselines.csv) of our uncorrelated and correlated PyMatching and of
   Google's correlated matching, mean over patch-basis fits as in m1_summary.md, with the excess over Google's
   (ratio minus one).
7. Scores compared (results/m4_guarantees.csv): Learn-then-Test with the belief-matching gap and with the learned
   decoder against the MWPM gap on the same experiments (RL prior), per alpha: certified experiments, mean fraction
   of Test shots kept with uncertified experiments counted as 0, and significant exceedances, as in m4_summary.md.
8. Exact posterior at r = 1 (results/m4_calibration.csv): pooled Test error, mean predicted error (raw q, weighted
   by Test shots) and their ratio, for the exact posterior and the MWPM gap on the same experiments.
9. Grid sensitivity (results/m4_grid_sensitivity.csv): per score, prior, alpha and grid step, Learn-then-Test's
   certified experiments, significant exceedances and fraction of all Test shots kept (uncertified experiments
   counted as 0), and the change of the first and last from the 5% grid, as in m4_grid_sensitivity.md.

Writes results/p8_paired_kept.csv, results/p8_shift_intervals.csv, results/p8_resplit_check.csv,
results/p8_early_abort_gain.csv, results/p8_eps.csv, results/p8_scores.csv, results/p8_exact_r1.csv and
results/p8_grid.csv.
"""
import collections
import pathlib
import sys

import numpy as np
import pandas as pd

from qeccal.shift import bh, cluster_bootstrap_share

REPO = pathlib.Path(__file__).resolve().parents[1]
RES = REPO / "results"
sys.path.insert(0, str(REPO / "scripts"))
from m1_summary import fit_eps  # noqa: E402
from m1_summary import load as load_m1  # noqa: E402
from p5_shift_stats import N_BOOT, Q, rng_for  # noqa: E402
from p6_confirmatory_r13 import M5_ALPHAS  # noqa: E402

GROUP_P5 = ["method", "prior", "transfer", "axis", "alpha"]
M4_ALPHAS = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
TEST_SHOTS = 15_000
GROUP_P6 = ["distance", "transfer", "axis", "alpha"]


def paired_kept(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(sel=df["keep"].notna())
    rows = []
    for (m, p, a), g in df.groupby(["method", "prior", "alpha"]):
        lt = g[(g.rule == "ltt") & g.sel].set_index("key").kept_frac
        for r, h in g[g.rule != "ltt"].groupby("rule"):
            k = h[h.sel].set_index("key").kept_frac
            both = lt.index.intersection(k.index)
            if len(both):
                rows.append({"method": m, "prior": p, "alpha": a, "rule": r, "n_both": len(both),
                             "kept_diff": float((k[both] - lt[both]).mean())})
    return pd.DataFrame(rows)


def shift_intervals(pairs: pd.DataFrame) -> pd.DataFrame:
    d = pairs.assign(fail=pairs.bh_fail.astype(bool), source_cluster=pairs.source_cluster.fillna("").astype(str))
    rows = []
    for (m, p, tr, ax, a), g in d.groupby(GROUP_P5):
        share, lo, hi = cluster_bootstrap_share(g.fail.values, g.source_cluster.values, g.target_patch.values, N_BOOT,
                                                rng_for("share", m, p, tr, ax, a))
        loo = [bh(h.p.values, Q).mean() for c in np.unique(g.source_cluster) if len(h := g[g.source_cluster != c])]
        rows.append({"method": m, "prior": p, "transfer": tr, "axis": ax, "alpha": a, "pairs": len(g),
                     "failing": int(g.fail.sum()), "share": share, "lo": lo, "hi": hi,
                     "loo_min": min(loo) if loo else np.nan, "loo_max": max(loo) if loo else np.nan})
    return pd.DataFrame(rows)


def confirmatory_intervals(pairs: pd.DataFrame) -> pd.DataFrame:
    d = pairs.assign(fail=pairs.fail.astype(bool))
    rows = []
    for (dist, tr, ax, a), g in d.groupby(GROUP_P6):
        rng = np.random.default_rng([20261117, 6, int(dist), ("threshold", "keep_fraction").index(tr),
                                     ("same", "patch").index(ax), M5_ALPHAS.index(a)])
        src = g.source_patch.values if ax == "patch" else g.target_patch.values
        share, lo, hi = cluster_bootstrap_share(g.fail.values, src, g.target_patch.values, 2000, rng)
        rows.append({"distance": int(dist), "transfer": tr, "axis": ax, "alpha": a, "pairs": len(g),
                     "failing": int(g.fail.sum()), "share": share, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def resplit_check(agg: pd.DataFrame) -> tuple[int, int]:
    rs = agg[agg.split != "committed"]
    cm = agg[agg.split == "committed"].set_index(["method", "prior", "alpha", "rule"])
    q = rs.groupby(["method", "prior", "alpha", "rule"])[["exceed_share", "sig_share"]].quantile([0.05, 0.95]).unstack()
    cells = inside = 0
    for ix in q.index:
        for met in ("exceed_share", "sig_share"):
            lo, hi, v = q.loc[ix, (met, 0.05)], q.loc[ix, (met, 0.95)], cm.loc[ix, met]
            if pd.isna(v) or pd.isna(lo):
                continue
            cells += 1
            inside += int(lo - 1e-12 <= v <= hi + 1e-12)
    return inside, cells


def early_abort_gain(df: pd.DataFrame) -> pd.DataFrame:
    piv = df.pivot_table(index=["key", "distance", "rounds", "alpha"], columns="rule",
                         values=["throughput", "certified", "aborted", "keep"]).reset_index()
    rows = []
    for (d, r, a), g in piv.groupby([("distance", ""), ("rounds", ""), ("alpha", "")]):
        cert = {k: g[("certified", k)] == 1 for k in ("static", "final_only", "early_abort")}
        if not any(c.any() for c in cert.values()):
            continue
        bs, bf = g[cert["static"] & cert["early_abort"]], g[cert["final_only"] & cert["early_abort"]]
        ratio = lambda b, k, v="throughput": (b[(v, "early_abort")] / b[(v, k)]).median() if len(b) else np.nan  # noqa: E731
        e_c = g[cert["early_abort"]]
        rows.append({"distance": int(d), "rounds": int(r), "alpha": a, "experiments": len(g),
                     "n_both_static": len(bs), "es": ratio(bs, "static"), "n_both_final": len(bf), "ef": ratio(bf, "final_only"),
                     "aborted": e_c[("aborted", "early_abort")].mean() if len(e_c) else np.nan,
                     "keep_es": ratio(bs, "static", "keep")})
    return pd.DataFrame(rows)


def eps_table() -> pd.DataFrame:
    groups = collections.defaultdict(list)
    for r in load_m1():
        groups[(r["source"], r["decoder"], r["prior"], r["distance"], r["patch"], r["basis"])].append(
            (r["rounds"], r["errors"], r["shots"]))
    eps = collections.defaultdict(list)
    for (src, dec, prior, d, _, _), pts in groups.items():
        e = fit_eps(pts)
        if np.isfinite(e):
            eps[(src, dec, prior, d)].append(e)
    rows = []
    for prior in ("si1000", "rl"):
        for d in (3, 5, 7):
            m = {name: float(np.mean(eps[(src, dec, prior, d)])) for name, (src, dec) in
                 {"eps_ours": ("ours", "pymatching"), "eps_ours_corr": ("ours", "pymatching_correlated"),
                  "eps_google_cm": ("google", "correlated_matching")}.items()}
            rows.append({"prior": prior, "distance": d, **m,
                         "excess_ours": m["eps_ours"] / m["eps_google_cm"] - 1,
                         "excess_ours_corr": m["eps_ours_corr"] / m["eps_google_cm"] - 1})
    return pd.DataFrame(rows)


def score_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Learn-then-Test with each other score against the MWPM gap on the experiments where that score exists."""
    rows = []
    for other in ("bm_gap", "nn"):
        keys = df[(df.method == other) & (df.prior == "rl")].key.unique()
        for alpha in M4_ALPHAS:
            for method in ("mwpm_gap", other):
                s = df[(df.method == method) & (df.prior == "rl") & (df.rule == "ltt") & np.isclose(df.alpha, alpha)
                       & df.key.isin(keys)]
                cert = s[s.keep.notna()]
                assert cert.key.is_unique
                rows.append({"other": other, "alpha": alpha, "method": method, "n": len(keys), "certified": len(cert),
                             "kept_all": cert.test_n.sum() / (TEST_SHOTS * len(keys)),
                             "sig": int(cert.sig_exceed.sum())})
    return pd.DataFrame(rows)


def exact_r1(df: pd.DataFrame) -> pd.DataFrame:
    """Pooled Test error against mean raw predicted error at r = 1, exact posterior and MWPM gap, same experiments."""
    s = df[(df.rounds == 1) & df.method.isin(["exact", "mwpm_gap"]) & (df.calibrator == "raw")]
    s = s[s.key.isin(s[s.method == "exact"].key.unique())].assign(q_shots=lambda x: x.mean_q * x.test_n)
    out = (s.groupby(["prior", "distance", "method"])
             .agg(n_exp=("key", "size"), errors=("test_errors", "sum"), shots=("test_n", "sum"), q_shots=("q_shots", "sum"))
             .reset_index())
    out["test_err"] = out.errors / out.shots
    out["mean_q"] = out.q_shots / out.shots
    out["ratio"] = out.test_err / out.mean_q
    return out.drop(columns="q_shots")


def grid_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    """Learn-then-Test on the 5%, 2% and 1% grids of keep fractions, with the change from the 5% grid."""
    lt = df[df.rule == "ltt"]
    rows = []
    for (method, prior, alpha, step), g in lt.groupby(["method", "prior", "alpha", "grid_step"]):
        cert = g[g.keep.notna()]
        assert g.key.is_unique
        rows.append({"method": method, "prior": prior, "alpha": alpha, "grid_step": step, "n": len(g),
                     "certified": len(cert), "sig": int(cert.sig_exceed.sum()),
                     "kept_all": cert.test_n.sum() / g.test_size.sum()})
    out = pd.DataFrame(rows)
    base = out[np.isclose(out.grid_step, 0.05)].set_index(["method", "prior", "alpha"])
    ref = out.join(base[["certified", "kept_all"]], on=["method", "prior", "alpha"], rsuffix="_5")
    out["d_certified"] = ref.certified - ref.certified_5
    out["abs_d_certified"] = out.d_certified.abs()
    out["d_kept_pp"] = 100 * (ref.kept_all - ref.kept_all_5)
    out["abs_d_kept_pp"] = out.d_kept_pp.abs()
    return out


def main() -> None:
    paired_kept(pd.read_csv(RES / "p4_baselines.csv")).to_csv(RES / "p8_paired_kept.csv", index=False)
    s5 = shift_intervals(pd.read_csv(RES / "p5_shift_stats.csv")).assign(study="p5")
    s6 = confirmatory_intervals(pd.read_csv(RES / "p6_confirmatory_r13_pairs.csv")).assign(study="p6", method="mwpm_gap",
                                                                                          prior="si1000")
    pd.concat([s5, s6], ignore_index=True)[["study", "method", "prior", "distance", "transfer", "axis", "alpha", "pairs",
                                            "failing", "share", "lo", "hi", "loo_min", "loo_max"]].to_csv(RES / "p8_shift_intervals.csv", index=False)
    inside, cells = resplit_check(pd.read_csv(RES / "p3_validity_resplit.csv"))
    pd.DataFrame([{"inside": inside, "cells": cells}]).to_csv(RES / "p8_resplit_check.csv", index=False)
    early_abort_gain(pd.read_csv(RES / "m6_early_abort.csv")).to_csv(RES / "p8_early_abort_gain.csv", index=False)
    eps_table().to_csv(RES / "p8_eps.csv", index=False)
    score_comparison(pd.read_csv(RES / "m4_guarantees.csv")).to_csv(RES / "p8_scores.csv", index=False)
    exact_r1(pd.read_csv(RES / "m4_calibration.csv")).to_csv(RES / "p8_exact_r1.csv", index=False)
    grid_sensitivity(pd.read_csv(RES / "m4_grid_sensitivity.csv")).to_csv(RES / "p8_grid.csv", index=False)


if __name__ == "__main__":
    main()
