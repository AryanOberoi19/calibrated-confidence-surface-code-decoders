"""Derived numbers for the paper (scripts/p8_paper_extras.py).

Each function recomputes a quantity from committed result files. The unit tests use small synthetic frames; the
integration tests check every recomputed value against the summary that the original script wrote, so the paper's
numbers and the summaries cannot drift apart.
"""
import pathlib
import re
import sys

import numpy as np
import pandas as pd
import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
RES = REPO / "results"
sys.path.insert(0, str(REPO / "scripts"))
import p8_paper_extras as px  # noqa: E402


def md_rows(path, header_prefix):
    """Yield (section heading, list of cells) for table rows under headings starting with header_prefix."""
    section = None
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            section = line.lstrip("# ").strip() if line.lstrip("# ").startswith(header_prefix) else None
        elif section and line.startswith("|") and not line.startswith("|---"):
            yield section, [c.strip() for c in line.strip("|").split("|")]


# --- paired kept fraction ------------------------------------------------------------------------------------------

def test_paired_kept_uses_only_experiments_both_rules_certify():
    df = pd.DataFrame({
        "key": ["a", "b", "c", "a", "b", "c"],
        "method": ["m"] * 6, "prior": ["p"] * 6, "alpha": [0.01] * 6,
        "rule": ["ltt"] * 3 + ["plugin"] * 3,
        "keep": [0.5, 0.6, np.nan, 0.6, np.nan, 0.9],
        "kept_frac": [0.50, 0.60, 0.0, 0.62, 0.0, 0.90],
    })
    out = px.paired_kept(df).set_index("rule").loc["plugin"]
    assert out.n_both == 1
    assert out.kept_diff == pytest.approx(0.12)


def test_paired_kept_matches_p4_summary():
    out = px.paired_kept(pd.read_csv(RES / "p4_baselines.csv"))
    got = {(r.method, r.prior, r.alpha, r.rule): (round(r.kept_diff, 3), r.n_both) for r in out.itertuples()}
    n = 0
    for section, cells in md_rows(RES / "p4_baselines.md", ("mwpm_gap", "bm_gap", "nn", "exact")):
        if cells[0] == "alpha" or cells[-1] == "-":
            continue
        method, prior = section.split(" (")[0].split(" / ")
        diff, both = re.match(r"([+-][\d.]+) \((\d+)\)", cells[-1]).groups()
        assert got[(method, prior, float(cells[0]), cells[1])] == (float(diff), int(both))
        n += 1
    assert n > 50


# --- cluster-bootstrap intervals -----------------------------------------------------------------------------------

def pct(v):
    return f"{100 * v:.1f}"


def test_shift_intervals_match_p5_summary():
    out = px.shift_intervals(pd.read_csv(RES / "p5_shift_stats.csv"))
    got = {(r.method, r.prior, r.transfer, r.axis, r.alpha): (r.pairs, r.failing, f"{pct(r.share)} [{pct(r.lo)}, {pct(r.hi)}]")
           for r in out.itertuples()}
    n = 0
    for section, cells in md_rows(RES / "p5_shift_stats.md", ("mwpm_gap", "bm_gap", "nn")):
        if cells[0] == "axis" or ", transfer = " not in section:
            continue
        combo, tr = section.split(", transfer = ")
        method, prior = combo.split(" / ")
        assert got[(method, prior, tr, cells[0], float(cells[1]))] == (int(cells[2]), int(cells[3]), cells[4])
        n += 1
    assert n > 100


def test_shift_leave_one_out_ranges_match_p5_summary():
    out = px.shift_intervals(pd.read_csv(RES / "p5_shift_stats.csv"))
    got = {(r.method, r.prior, r.transfer, r.axis, r.alpha): "-" if np.isnan(r.loo_min) else f"{pct(r.loo_min)}-{pct(r.loo_max)}"
           for r in out.itertuples()}
    n = 0
    for section, cells in md_rows(RES / "p5_shift_stats.md", ("mwpm_gap", "bm_gap", "nn")):
        if cells[0] == "axis" or ", transfer = " not in section:
            continue
        combo, tr = section.split(", transfer = ")
        method, prior = combo.split(" / ")
        assert got[(method, prior, tr, cells[0], float(cells[1]))] == cells[5]
        n += 1
    assert n > 100


def test_confirmatory_intervals_match_p6_summary():
    out = px.confirmatory_intervals(pd.read_csv(RES / "p6_confirmatory_r13_pairs.csv"))
    got = {(r.distance, r.transfer, r.axis, r.alpha): (r.pairs, r.failing, f"{pct(r.share)} [{pct(r.lo)}, {pct(r.hi)}]")
           for r in out.itertuples()}
    n = 0
    for _, cells in md_rows(RES / "p6_confirmatory_r13.md", "Endpoint 3"):
        if cells[0] == "distance":
            continue
        assert got[(int(cells[0]), cells[1], cells[2], float(cells[3]))] == (int(cells[4]), int(cells[5]), cells[6])
        n += 1
    assert n > 30


# --- resplit check -------------------------------------------------------------------------------------------------

def test_resplit_check_matches_p3_summary():
    inside, cells = px.resplit_check(pd.read_csv(RES / "p3_validity_resplit.csv"))
    want = re.search(r"range in (\d+) of (\d+) cells", (RES / "p3_validity.md").read_text()).groups()
    assert (inside, cells) == tuple(map(int, want))


# --- early-abort gain ----------------------------------------------------------------------------------------------

def test_early_abort_gain_matches_m6_summary():
    out = px.early_abort_gain(pd.read_csv(RES / "m6_early_abort.csv"))
    fmt_a = lambda a: f"{a:.0e}".replace("e-0", "e-")  # noqa: E731
    got = {(r.distance, r.rounds, fmt_a(r.alpha)): (f"{r.es:.2f}", f"{r.ef:.2f}") for r in out.itertuples()}
    n = 0
    for _, cells in md_rows(RES / "m6_summary.md", "Kept shots per round"):
        if cells[0] == "d":
            continue
        assert got[(int(cells[0]), int(cells[1]), cells[2])] == (cells[4], cells[5])
        n += 1
    assert n > 20


def test_early_abort_keep_ratio_recomputed():
    df = pd.read_csv(RES / "m6_early_abort.csv")
    s = df[(df.rule == "static") & (df.certified == 1)].set_index(["key", "alpha"]).keep
    e = df[(df.rule == "early_abort") & (df.certified == 1)].set_index(["key", "alpha"]).keep
    both = pd.concat({"s": s, "e": e}, axis=1, join="inner").reset_index()
    both = both.merge(df[["key", "distance", "rounds"]].drop_duplicates(), on="key")
    want = (both.e / both.s).groupby([both.distance, both.rounds, both.alpha]).median()
    out = pd.read_csv(RES / "p8_early_abort_gain.csv").dropna(subset=["keep_es"])
    assert len(out) == len(want)
    for r in out.itertuples():
        assert abs(r.keep_es - want[(r.distance, r.rounds, r.alpha)]) < 1e-12


def test_m6_informativeness_matches_m6_summary():
    out = pd.read_csv(RES / "m6_informativeness.csv")
    got = {(int(r.distance), int(r.rounds)): (int(r.t), f"{r.spearman:.2f}", f"{r.lift:.2f}") for r in out.itertuples()}
    n = 0
    for _, cells in md_rows(RES / "m6_summary.md", "How much the prefix"):
        if cells[0] == "d":
            continue
        assert got[(int(cells[0]), int(cells[1]))] == (int(cells[2]), cells[3], cells[4])
        n += 1
    assert n == 9


# --- decoder check against Google's baselines ----------------------------------------------------------------------

def test_eps_table_matches_m1_summary():
    out = px.eps_table()
    labels = {"PyMatching (ours)": "eps_ours", "PyMatching, correlated (ours)": "eps_ours_corr",
              "Correlated matching (Google)": "eps_google_cm"}
    n = 0
    for section, cells in md_rows(RES / "m1_summary.md", "Prior"):
        if cells[0] not in labels:
            continue
        prior = "si1000" if "SI1000" in section else "rl"
        for d, cell in zip((3, 5, 7), cells[1:4]):
            v = out.set_index(["prior", "distance"]).loc[(prior, d), labels[cells[0]]]
            assert f"{100 * v:.3f}" == cell.split(" ")[0]
            n += 1
    assert n == 18


# --- scores compared -----------------------------------------------------------------------------------------------

def test_score_comparison_matches_m4_summary():
    out = px.score_comparison(pd.read_csv(RES / "m4_guarantees.csv"))
    got = {(r.other, f"{r.alpha:g}", r.method): (f"{r.certified}/{r.n}", f"{r.kept_all:.2f}",
                                                 f"{100 * r.sig / r.certified if r.certified else 0:.1f}%")
           for r in out.itertuples()}
    sections = {"Belief-matching gap against the MWPM gap": "bm_gap", "Learned decoder against the MWPM gap": "nn"}
    n = 0
    for prefix, other in sections.items():
        for _, cells in md_rows(RES / "m4_summary.md", prefix):
            if len(cells) != 7 or "/" not in cells[1]:
                continue
            a = cells[0]
            assert got[(other, a, "mwpm_gap")] == (cells[1], cells[3], cells[5])
            assert got[(other, a, other)] == (cells[2], cells[4], cells[6])
            n += 1
    assert n == 10


# --- exact posterior at r = 1 --------------------------------------------------------------------------------------

def test_exact_r1_compares_the_same_experiments():
    out = px.exact_r1(pd.read_csv(RES / "m4_calibration.csv"))
    n = out.pivot_table(index=["prior", "distance"], columns="method", values="n_exp")
    assert (n["exact"] == n["mwpm_gap"]).all() and set(out.distance) == {3, 5}
    assert np.allclose(out.ratio, out.test_err / out.mean_q) and (out.ratio > 1).all()


# --- grid sensitivity ----------------------------------------------------------------------------------------------

def test_grid_sensitivity_matches_m4_grid_summary():
    out = px.grid_sensitivity(pd.read_csv(RES / "m4_grid_sensitivity.csv"))
    got = {(r.method, f"{r.alpha:g}", f"{100 * r.grid_step:.0f}%"):
           (f"{r.certified}/{r.n}", f"{100 * r.sig / r.certified if r.certified else 0:.1f}%", f"{r.kept_all:.3f}")
           for r in out.itertuples()}
    sections = {"MWPM gap": "mwpm_gap", "belief-matching gap": "bm_gap", "learned decoder": "nn"}
    n = 0
    for prefix, method in sections.items():
        for _, cells in md_rows(RES / "m4_grid_sensitivity.md", prefix):
            if len(cells) != 10 or "/" not in cells[2]:
                continue
            assert got[(method, cells[0], cells[1])] == (cells[2], cells[4], cells[5])
            n += 1
    assert n == 45
    five = out[np.isclose(out.grid_step, 0.05)]
    assert (five.d_certified == 0).all() and np.allclose(five.d_kept_pp, 0)
