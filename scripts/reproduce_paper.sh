#!/usr/bin/env bash
# Regenerate every committed table and figure in results/ and compare them with the committed versions.
#
#   bash scripts/reproduce_paper.sh               # all steps from the per-shot cache, then compare
#   bash scripts/reproduce_paper.sh --from-raw    # first rebuild the cache by decoding the raw archive (hours)
#   bash scripts/reproduce_paper.sh start m4 m5   # chosen steps only; finish with: ... compare
#
# Inputs (docs/reproduce.md): Google's archive under data/raw/ (or QECCAL_DATA_ROOT), and, unless --from-raw,
# the cache bundle extracted into results/cache/ (soft/, learned/, prefix/, sim/, sim_prefix/).
# Run it in a fresh clone: it overwrites files in results/, and it refuses to start if results/ has
# uncommitted changes. The report goes to results/cache/reproduce_report.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
STAMP=results/cache/reproduce_started
# Outputs that only the raw-archive path (--from-raw) rebuilds.
RAW_ONLY="results/m0_threshold.csv results/m0_threshold.png results/m1_baselines.csv results/m2_soft_outputs.csv
results/m2_belief_gap.csv results/m3_learned.csv results/m3_training.csv"

run() { echo "+ $PY $*"; "$PY" "$@"; }

step_start() {
  if [ -n "$(git -c safe.directory='*' status --porcelain -- results/ | grep -v '^?? results/cache/' || true)" ]; then
    echo "results/ has uncommitted changes; commit or discard them first (git status results/)"; exit 1
  fi
  "$PY" -c "from qeccal.data import DEFAULT_ROOT as r; assert r.exists(), f'{r} not found: see docs/data.md'"
  for d in p1 p1b p3; do
    [ -e "results/cache/$d" ] && echo "note: results/cache/$d exists and will be reused; a fresh clone recomputes it"
  done
  mkdir -p results/cache && date +%s > "$STAMP"
}
step_raw() {                      # rebuild the per-shot cache from the raw archive
  run scripts/m0_threshold.py
  run scripts/m1_baselines.py
  run scripts/m2_soft_outputs.py
  run scripts/m2_belief_gap.py
  run scripts/m3_learned.py all   # needs torch (MPS on Apple silicon)
  run scripts/m6_prefix_gaps.py
}
step_check_cache() {
  for d in soft/mwpm_gap soft/bm_gap soft/nn prefix; do
    [ -e "results/cache/$d" ] || { echo "results/cache/$d missing: extract the cache bundle (docs/reproduce.md) or use --from-raw"; exit 1; }
  done
}
step_m1()  { run scripts/m1_summary.py; run scripts/alpha_floor.py; run scripts/m2_summary.py; }
step_m4()  { run scripts/m4_calibrate_certify.py; run scripts/m4_grid_sensitivity.py; run scripts/m4_summary.py; }
step_m5()  { run scripts/m5_drift.py; run scripts/m5_summary.py; }
step_m6()  { run scripts/m6_early_abort.py; run scripts/m6_drift.py; run scripts/m6_summary.py; run scripts/m6_informativeness.py; }
step_p1()  { run scripts/p1_shot_order.py; run scripts/p1b_bitstring_blocks.py; }
step_p2()  { run scripts/p2_blocked_split.py --split both; }
step_p3()  { run scripts/p3_validity.py; }
step_p4()  { run scripts/p4_baselines.py; }
step_p5()  { run scripts/p5_shift_stats.py; }
step_p6()  {                      # the preregistered run refuses to overwrite its outputs: remove them first
  rm -f results/p6_confirmatory_r13.csv results/p6_confirmatory_r13.md results/p6_confirmatory_r13_pairs.csv
  run scripts/p6_confirmatory_r13.py --run
}
step_p7()  { run scripts/p7_budget.py; }
step_p8()  { run scripts/p8_paper_extras.py; }   # derived numbers for the paper, from the result files above
step_p9()  { run scripts/p9_reliability.py; }    # binned Test reliability for the paper figure (needs the cache)
step_figs() { run scripts/paper_figures.py; }    # the paper figures (paper/figs), from the result files
step_compare() {
  [ -e "$STAMP" ] || { echo "run the start step first"; exit 1; }
  # shellcheck disable=SC2086
  run scripts/compare_results.py --since "$(cat "$STAMP")" --skip $RAW_ONLY
  [ -e paper/claims.csv ] && run scripts/paper_numbers.py --check
}

ALL="m1 m4 m5 m6 p1 p2 p3 p4 p5 p6 p7 p8 p9 figs"
if [ $# -eq 0 ]; then set -- start check_cache $ALL compare; fi
if [ "$1" = "--from-raw" ]; then shift; RAW_ONLY=""; set -- start raw $ALL compare; fi
for s in "$@"; do
  declare -F "step_$s" > /dev/null || { echo "unknown step: $s (steps: start raw check_cache $ALL compare)"; exit 1; }
  echo "== $s"; "step_$s"
done
