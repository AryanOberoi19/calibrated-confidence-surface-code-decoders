"""How much the prefix gap at mid-run says about the final keep decision, as a result file.

The table is the one scripts/m6_summary.py prints under "How much the prefix says about the final decision" in
results/m6_summary.md, from the same function (informativeness), written to a CSV so that the paper can quote it.
Per (distance, rounds), mean over the experiments: the checkpoint round t, the Spearman correlation between the
prefix gap at t and the final gap on Test shots, and the lift (how often a shot in the lowest fifth of prefix gaps
is kept by a top-20% final-gap rule, relative to the average shot).

    python scripts/m6_informativeness.py
Writes results/m6_informativeness.csv. Needs the prefix and soft caches (scripts/m6_prefix_gaps.py,
scripts/m2_soft_outputs.py) and the raw archive.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from m6_summary import RES, informativeness  # noqa: E402


def main() -> None:
    informativeness().to_csv(RES / "m6_informativeness.csv", index=False)


if __name__ == "__main__":
    main()
