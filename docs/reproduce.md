# Reproducing the results

`scripts/reproduce_paper.sh` regenerates every committed table and figure in `results/` and compares each file with its committed version.

## What you need

| Input | Where it comes from | Size |
|---|---|---|
| Google's archive `google_105Q_surface_code_d3_d5_d7` | Zenodo [10.5281/zenodo.13273331](https://doi.org/10.5281/zenodo.13273331), CC BY 4.0; download and extract as in `docs/data.md` (or point `QECCAL_DATA_ROOT` at an extracted copy) | 5.7 GB zip, 12.8 GB extracted |
| Per-shot cache: decoder scores and predictions (`soft/`), learned-decoder weights (`learned/`), prefix gaps (`prefix/`), simulated shift sources (`sim/`, `sim_prefix/`) | The cache bundle, built with `scripts/make_cache_bundle.sh` (Zenodo deposit and DOI to follow), or rebuilt from the archive with `--from-raw` | 162 MB |
| Python 3.12 and the packages in `requirements.lock` | PyPI | |

## Commands

```bash
git clone https://github.com/AryanOberoi19/calibrated-confidence-surface-code-decoders.git
cd calibrated-confidence-surface-code-decoders
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock && pip install -e .
# Google's archive: docs/data.md (or export QECCAL_DATA_ROOT=/path/to/google_105Q_surface_code_d3_d5_d7)
tar -xzf qeccal-cache-<commit>.tar.gz -C results/cache
bash scripts/reproduce_paper.sh
```

Run it in a fresh clone: it rewrites files in `results/`, and it refuses to start if `results/` has uncommitted changes. Steps can also be run one at a time (`bash scripts/reproduce_paper.sh start m4 m5`, finishing with `... compare`). The report is written to `results/cache/reproduce_report.md`.

| Step | Scripts | Main outputs |
|---|---|---|
| `m1` | `m1_summary.py`, `alpha_floor.py`, `m2_summary.py` | `m1_summary.md`, `alpha_floor.md`, `m2_summary.md` |
| `m4` | `m4_calibrate_certify.py`, `m4_grid_sensitivity.py`, `m4_summary.py` | calibration and certified thresholds |
| `m5` | `m5_drift.py`, `m5_summary.py` | shift study |
| `m6` | `m6_early_abort.py`, `m6_drift.py`, `m6_summary.py`, `m6_informativeness.py` | early abort |
| `p1` | `p1_shot_order.py`, `p1b_bitstring_blocks.py` | shot-order diagnostics |
| `p2` to `p7` | `p2_blocked_split.py --split both`, `p3_validity.py`, `p4_baselines.py`, `p5_shift_stats.py`, `p6_confirmatory_r13.py --run`, `p7_budget.py` | robustness analyses, confirmatory run, calibration budget |
| `p8` | `p8_paper_extras.py` | numbers the paper quotes from the summaries (paired differences, intervals, resplit check, early-abort gain, decoder check, scores compared, exact posterior at r = 1, grid sensitivity), recomputed from the result files |
| `p9` | `p9_reliability.py` | binned Test reliability for the paper's reliability figure |
| `figs` | `paper_figures.py` | the four paper figures in `paper/figs/`, drawn from the result files (not compared; regenerated) |

`p6_confirmatory_r13.py` refuses to overwrite its outputs (the preregistered run is done once), so the script removes them before rerunning it; the rerun uses the same frozen code and seed and must give the same files.

## How a file counts as reproduced

- CSV and Markdown: line by line, the text around the numbers is identical; every integer (counts, certified flags, denominators) is identical; every other number agrees within relative 1e-3 or within one unit of its last printed digit. The comparison is in `src/qeccal/repro.py` (tests in `tests/test_repro.py`).
- Figures: regenerated, not compared byte for byte (fonts and file metadata differ between machines).
- A file not rewritten by the run counts as stale, which fails the check.
- Seven files are written only by the `--from-raw` path and are skipped otherwise: `m0_threshold.csv`, `m0_threshold.png`, `m1_baselines.csv`, `m2_soft_outputs.csv`, `m2_belief_gap.csv`, `m3_learned.csv`, `m3_training.csv`.

## Checked runs

| Date | Where | Commit | Result |
|---|---|---|---|
| 18 November 2026 | Fresh clone of branch `preprint` on the Linux aarch64 VM (4 cores, CPython 3.12.15), cache copied from the working repo | 826e64b | 33 files byte-identical, 3 within tolerance, 19 figures regenerated, 7 skipped; about 13 minutes in total |

The three files within tolerance, and why: `m4_calibration.csv` (float columns at most 4.3e-6 relative; the 4-digit `params` string differs in the last digit in 11 rows) and `m5_calibration.csv` (ECE at most 6.6e-4 relative) differ by the floating-point noise between macOS arm64 and Linux aarch64 recorded in `docs/environment.md`; `m2_train_metrics.csv` differs at 4e-16. No count, certificate, keep fraction or exceedance flag differs.

## From the raw archive

`bash scripts/reproduce_paper.sh --from-raw` first rebuilds the cache by decoding every experiment (`m0_threshold.py`, `m1_baselines.py`, `m2_soft_outputs.py`, `m2_belief_gap.py`, `m3_learned.py all`, `m6_prefix_gaps.py`), then runs the steps above and compares everything. On the M4 Pro this took about 12 minutes for `m1_baselines.py`, 10 minutes for `m2_soft_outputs.py`, 1.5 hours for `m2_belief_gap.py` on 10 cores and 40 minutes for `m3_learned.py` (needs torch). This path has not been rerun end to end since the original runs; `m0_threshold.py` (Monte Carlo sampling) and `m3_learned.py` (training on the GPU) may not reproduce bit for bit.

## Without Google's archive

Not possible yet: every analysis reads the per-shot logical outcomes from the archive, and `p1` reads the detection events. Adding the outcomes to the cache bundle (about 2.6 MB for all 420 experiments) would remove that need for every step except `p1`; this is planned for the Zenodo deposit.
