"""Reliability on Test of the MWPM gap before and after recalibration, for the paper's reliability figure.

For each distance at r = 10 (RL-optimized prior), every experiment's calibrators are fitted on its own Train shots
(qeccal.calibration.CALIBRATORS, as in scripts/m4_calibrate_certify.py) and applied to its Test shots. Test shots
are then pooled over the experiments of that distance (patches and bases) and cut into ten equal-mass bins of q
(qeccal.calibration.reliability, the binning of the ECE). Per bin: shots, errors, mean q, observed error rate and
its two-sided 95% Clopper-Pearson interval.

    python scripts/p9_reliability.py
Writes results/p9_reliability.csv. Needs the per-shot cache (results/cache/soft) and the raw archive.
"""
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import beta

from qeccal.calibration import CALIBRATORS, reliability
from qeccal.data import list_experiments, split_indices
from qeccal.soft.cache import load

REPO = pathlib.Path(__file__).resolve().parents[1]
RES = REPO / "results"
ROUNDS = 10
CALS = ("raw", "temperature", "platt", "isotonic")
N_BINS = 10


def clopper_pearson(e: int, n: int, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo = 0.0 if e == 0 else float(beta.ppf(a, e, n - e + 1))
    hi = 1.0 if e == n else float(beta.ppf(1 - a, e + 1, n - e))
    return lo, hi


def main() -> None:
    rows = []
    for d in (3, 5, 7):
        exps = list_experiments(distance=d, rounds=ROUNDS)
        qs = {c: [] for c in CALS}
        ws = []
        for e in exps:
            idx = split_indices(e)
            o = load("mwpm_gap", "rl", e.key)
            wrong = o["pred"] != e.observable_flips()
            s = o["gap"].astype(np.float64)
            for c in CALS:
                qs[c].append(CALIBRATORS[c]().fit(s[idx["train"]], wrong[idx["train"]]).predict(s[idx["test"]]))
            ws.append(wrong[idx["test"]])
        w = np.concatenate(ws)
        for c in CALS:
            q = np.concatenate(qs[c])
            mq, mw, cnt = reliability(q, w, n_bins=N_BINS)
            for b in range(N_BINS):
                err = int(round(mw[b] * cnt[b]))
                lo, hi = clopper_pearson(err, int(cnt[b]))
                rows.append({"distance": d, "rounds": ROUNDS, "method": "mwpm_gap", "prior": "rl", "calibrator": c,
                             "n_exp": len(exps), "bin": b, "n": int(cnt[b]), "errors": err, "mean_q": mq[b],
                             "err_rate": mw[b], "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(RES / "p9_reliability.csv", index=False)
    print(f"wrote results/p9_reliability.csv: {len(rows)} rows")


if __name__ == "__main__":
    main()
