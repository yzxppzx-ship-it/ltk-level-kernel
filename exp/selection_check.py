"""The top-1 pair is selected on the same seed means used to test it. How bad is that?

an earlier round (statistics review): the manuscript tests the top-two gap on the seed means that also
selected the pair, so its exact p-value is post-selection.  The manuscript discloses this but
then uses the word "detectable".  This stage runs the check the manuscript declines: split the
seeds in half, select the top two on one half, test their gap on the other half.

With S = 12 seeds there are C(12,6) = 924 splits.  For each split we record
  * whether the selected pair is the full-sample top-two pair (pair stability),
  * the held-out gap in accuracy points,
  * whether a paired t-test on the held-out seeds is significant at 5%.
A pair that is stable in every split and significant in few is exactly the "selectable but not
resolvable" state the paper describes.

Output: results/selection_check.json
"""
import glob
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import RESULTS_ROOT  # noqa: E402

POOLS = [("cifar10", "cross"), ("cifar100", "cross"), ("cifar100", "sep2"),
         ("cifar100", "vit")]


def load(ds, pool):
    by = {}
    for d in glob.glob(str(RESULTS_ROOT / "runs" / f"{ds}_{pool}_*")):
        fin = os.path.join(d, "final.json")
        if not os.path.exists(fin):
            continue
        p = os.path.basename(d).split("_")
        by.setdefault(int(p[2]), {})[int(p[3][1:])] = float(
            json.load(open(fin, encoding="utf-8"))["final_test_acc"])
    if not by:
        return {}, []
    common = sorted(set.intersection(*[set(v) for v in by.values()]))
    return by, common


def main():
    out = {}
    for ds, pool in POOLS:
        by, seeds = load(ds, pool)
        if len(seeds) < 6 or len(by) < 2:
            continue
        idxs = sorted(by)
        A = np.array([[by[i][s] for s in seeds] for i in idxs])       # configs x seeds
        full_mean = A.mean(1)
        full_pair = tuple(sorted(np.argsort(-full_mean)[:2].tolist()))
        n_stable = n_sig = n_split = 0
        gaps = []
        for half in combinations(range(len(seeds)), len(seeds) // 2):
            rest = [j for j in range(len(seeds)) if j not in half]
            mA, mB = A[:, list(half)].mean(1), A[:, list(rest)].mean(1)
            ordered = np.argsort(-mA)[:2].tolist()          # order matters for the gap
            pair = tuple(sorted(ordered))
            n_split += 1
            n_stable += int(pair == full_pair)
            a, b = int(ordered[0]), int(ordered[1])
            d = A[a, rest] - A[b, rest]
            gaps.append(float(d.mean()))
            if np.std(d) > 0:
                n_sig += int(stats.ttest_1samp(d, 0).pvalue < 0.05)
        out[f"{ds}/{pool}"] = dict(
            n_seeds=len(seeds), n_configs=len(idxs), n_splits=n_split,
            pair_stable_pct=round(100 * n_stable / n_split, 2),
            held_out_significant_pct=round(100 * n_sig / n_split, 2),
            mean_held_out_gap=round(float(np.mean(gaps)), 6),
            mean_held_out_gap_pp=round(100 * float(np.mean(gaps)), 3))
        print(f"{ds}/{pool}: splits={n_split} pair-stable={out[f'{ds}/{pool}']['pair_stable_pct']}% "
              f"held-out significant={out[f'{ds}/{pool}']['held_out_significant_pct']}% "
              f"gap={out[f'{ds}/{pool}']['mean_held_out_gap_pp']}pp")
    (RESULTS_ROOT / "selection_check.json").write_text(json.dumps(out, indent=2),
                                                       encoding="utf-8")
    print("wrote results/selection_check.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
