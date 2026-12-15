# calibrated-confidence-surface-code-decoders

Code and results for a study of decoder confidence and certified postselection on Google Quantum AI's public Willow surface-code data (420 memory experiments on the 105-qubit processor). Abort thresholds on a decoder's confidence score are chosen with Learn-then-Test, so that the logical error rate among kept shots is at most alpha with probability at least 1 - delta. The study tests that guarantee on held-out shots, measures what it costs in kept shots, and tests whether a certificate survives a move to another experiment. It also learns early-abort policies from logged shots by Q-iteration and certifies them in the same way. The paper is in `paper/` (arXiv link to follow).

**Live app:** https://calibrated-qec-decoders.streamlit.app

## Contents

Three confidence scores are compared: the MWPM logical gap (all 420 experiments), a belief-matching gap (112 experiments, r in 1/10/30/50) and a small learned decoder (72 experiments at d = 3). The scripts are numbered by stage:

| Stage | What it does | Summary |
|---|---|---|
| m0 | pipeline check: a surface-code threshold in simulation | `results/m0_threshold.png` |
| m1 | every experiment decoded with PyMatching, beside Google's released predictions | `results/m1_summary.md` |
| m2 | per-shot soft outputs: MWPM gap, exact posterior at r = 1, belief-matching gap | `results/m2_summary.md` |
| m3 | the learned decoder at d = 3 | `results/m3_learned.csv` |
| m4 | calibration on Test, and certified thresholds against uncertified rules | `results/m4_summary.md` |
| m5 | certificates moved between experiments (shift study) | `results/m5_summary.md` |
| m6 | early abort, learned by Q-iteration and certified by Learn-then-Test | `results/m6_summary.md` |
| p1 to p9 | the paper's checks: shot order (p1, p1b), blocked split (p2), validity over calibration draws (p3), statistical baselines (p4), shift statistics (p5), the preregistered confirmatory run (p6, `docs/prereg_r13.md`), calibration budget (p7), numbers derived from the result files (p8), reliability data (p9) | `results/p*` |

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python scripts/check_env.py                    # environment check
python scripts/m0_threshold.py                 # m0: surface-code threshold in simulation -> results/
# data: download, verify and extract as in docs/data.md, then
python scripts/make_splits.py                  # rewrites splits/splits_v1.json (already committed)
python scripts/m1_baselines.py                 # PyMatching vs Google's decoders, all 420 experiments (~12 min on an M4 Pro)
python scripts/m1_summary.py                   # per-cycle error, Lambda, figures -> results/
python scripts/alpha_floor.py                  # smallest certifiable alpha -> results/
python scripts/m2_soft_outputs.py              # MWPM gap (all) and exact posterior (r=1), per-shot cache (~10 min)
python scripts/m2_summary.py                   # error vs discard and calibration on the Train split -> results/
python scripts/m2_belief_gap.py                # belief-matching gap, RL prior, r in 1/10/30/50 (~1.5 h on 10 cores)
python scripts/m3_learned.py all               # learned decoder at d=3: pretrain, fine-tune, infer (MPS, ~40 min)
python scripts/m4_calibrate_certify.py         # calibrators (Train), Learn-then-Test (Calibrate), evaluation (Test)
python scripts/m4_summary.py                   # calibration and certified-threshold tables and figures -> results/
python scripts/m5_drift.py                     # shift study: certify on a source, evaluate on a shifted target (~2 min)
python scripts/m5_summary.py                   # shift-study tables and figures -> results/
python scripts/m6_prefix_gaps.py               # m6: prefix gaps for early abort, r in 10/30/50 (~2 min on 10 workers)
python scripts/m6_early_abort.py               # m6: policies (Q-iteration), Learn-then-Test, evaluation on Test
python scripts/m6_drift.py                     # m6: certified policies under shift, as in m5 (~3 min)
python scripts/m6_summary.py                   # m6 tables and figures -> results/
python scripts/m6_informativeness.py           # m6: how much the prefix gap says about the final decision
python scripts/build_app_data.py               # small committed data for the web app -> app/data/
streamlit run app/streamlit_app.py             # web app (deployment: docs/app.md)
python -m pytest -q
```

The paper's checks (`p1` to `p9`, in the order of `scripts/reproduce_paper.sh`), then its numbers, figures and PDF:

```bash
python scripts/paper_numbers.py                # paper/numbers.tex from paper/claims.csv and results/
python scripts/paper_figures.py                # paper/figs/
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Details: `docs/environment.md` (setup) and `docs/data.md` (dataset).

## Reproduce the results

```bash
bash scripts/reproduce_paper.sh
```

Regenerates every table and figure in `results/` from the per-shot cache and Google's archive, then compares each file with the committed one. Inputs, steps and the comparison rules: `docs/reproduce.md`. Exact package versions: `requirements.lock`. How to cite: `CITATION.cff`.

## Licence

Code: MIT (`LICENSE`). Derived data and figures (`results/`, `splits/`, `app/data/`): CC BY 4.0 (`LICENSE-data.md`), derived from Google Quantum AI's dataset (Zenodo [10.5281/zenodo.13273331](https://doi.org/10.5281/zenodo.13273331), CC BY 4.0).

## Layout

```
docs/          environment, data, reproduction, the preregistration and its timestamp evidence
data/raw/      the extracted Zenodo archive (git-ignored)
splits/        committed split manifest (seed, shares, per-experiment checksums)
src/qeccal/    data, soft, exact, calibration, guarantees, learned, sequential, shift, diagnostics
scripts/       one script per figure or table; check_env, inspect_archive, m0_threshold
results/       committed metrics and figures
app/           Streamlit web app and its data (docs/app.md)
paper/         the paper (REVTeX), its claims table and generated numbers
tests/         pytest
```

## Conventions

- Never tune on the Test split; the score is frozen before the Calibrate split is opened.
- Every figure and table is regenerated by one script in `scripts/`.
- Every number in the paper is generated from the result files (`paper/claims.csv` to `paper/numbers.tex`) and checked by the tests.
- Every rate is reported with its shot count.
