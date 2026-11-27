"""Early-window sensitivity of the kernel-vs-baseline comparison.

Reviewer an earlier round: Table 7 averages checkpoints 10-40, but at t=40 the baseline ranks by the
quantity it is predicting (validation accuracy at the horizon) and its regret is ~0, so late
checkpoints can dominate.  This stage recomputes the paired difference on the early window
(t <= 20) and on the full grid, per pool and operationalisation, with the same rankers as
exp/endpoints.py and the config-mean truth.

Output: results/early_arm.json
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import RESULTS_ROOT  # noqa: E402
from lpk import kpca_scores, krr_predict, lpk_kernel  # noqa: E402
from reliability import exact_signflip  # noqa: E402

POOLS = [("cifar10", "cross"), ("cifar100", "cross"), ("cifar100", "sep2"),
         ("cifar100", "vit")]
EARLY = (10, 12, 14, 16, 18, 20)
FULL = tuple(range(10, 41, 2))


def load(ds, pool):
    by = {}
    for d in glob.glob(str(RESULTS_ROOT / "runs" / f"{ds}_{pool}_*")):
        f, fin = os.path.join(d, "metrics.jsonl"), os.path.join(d, "final.json")
        if not (os.path.exists(f) and os.path.exists(fin)):
            continue
        rows = [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]
        if len(rows) < 40:
            continue
        p = os.path.basename(d).split("_")
        by.setdefault(int(p[2]), {})[int(p[3][1:])] = dict(
            loss=np.array([r["train_loss"] for r in rows], float),
            val=np.array([r["val_acc"] for r in rows], float),
            final=float(json.load(open(fin, encoding="utf-8"))["final_test_acc"]))
    common = sorted(set.intersection(*[set(v) for v in by.values()])) if by else []
    return by, common


def main():
    out = {}
    for ds, pool in POOLS:
        by, seeds = load(ds, pool)
        if not by:
            continue
        idxs = sorted(by)
        y = np.array([np.mean([by[i][s]["final"] for s in seeds]) for i in idxs])
        res = {}
        for op in ("kpca", "krr"):
            win = {"early": [], "full": []}
            for s in seeds:
                P = np.stack([by[i][s]["loss"] for i in idxs])
                dl = {"early": [], "full": []}
                for t in FULL:
                    K = lpk_kernel(P, t)
                    va = np.array([by[i][s]["val"][t - 1] for i in idxs], float)
                    M = len(idxs)
                    if op == "kpca":
                        sc = kpca_scores(K)
                        if np.std(sc) > 1e-12 and np.std(va) > 1e-12 and \
                                np.corrcoef(sc, va)[0, 1] < 0:
                            sc = -sc
                    else:
                        sc = np.zeros(M)
                        for a in range(M):
                            cal = np.array([b for b in range(M) if b != a])
                            sc[a] = krr_predict(K[np.ix_(cal, cal)], K[a, cal], va[cal])
                    sr = float(y.max() - y[int(np.argmax(sc))])
                    sr_b0 = float(y.max() - y[int(np.argmax(va))])
                    dl["full"].append(sr - sr_b0)
                    if t in EARLY:
                        dl["early"].append(sr - sr_b0)
                win["early"].append(float(np.mean(dl["early"])))
                win["full"].append(float(np.mean(dl["full"])))
            e = np.array(win["early"])
            f = np.array(win["full"])
            res[op] = dict(early_pp=round(100 * float(e.mean()), 3),
                           early_p=round(float(exact_signflip(e)), 5),
                           full_pp=round(100 * float(f.mean()), 3),
                           full_p=round(float(exact_signflip(f)), 5),
                           n_seeds=len(seeds))
            print(f"{ds}/{pool} {op}: early {res[op]['early_pp']:+.3f}pp p={res[op]['early_p']} "
                  f"| full {res[op]['full_pp']:+.3f}pp p={res[op]['full_p']}")
        out[f"{ds}/{pool}"] = res
    (RESULTS_ROOT / "early_arm.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote results/early_arm.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
