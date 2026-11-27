"""Is the KRR deficit a ridge-penalty artefact?  (Reviewer E1 raised it; chair rejected the
4-checkpoint version and asked for a defensive table on the paper's own grid.)

Re-runs the deployable LTK--KRR ranker with lambda in {1e-3, 1e-2, 1e-1, 1.0}, everything
else identical (same kernel, same bandwidth, same leave-one-out, same 16-checkpoint grid),
and reports the paired delta against B0 with the exact sign-flip p.

Output: results/krr_lambda.json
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
from lpk import krr_predict, lpk_kernel  # noqa: E402
from reliability import exact_signflip  # noqa: E402

POOLS = [("cifar10", "cross"), ("cifar100", "cross"), ("cifar100", "sep2"),
         ("cifar100", "vit")]
TS = tuple(range(10, 41, 2))
LAMS = (1e-3, 1e-2, 1e-1, 1.0)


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
        for lam in LAMS:
            per_seed = []
            for s in seeds:
                P = np.stack([by[i][s]["loss"] for i in idxs])
                dl = []
                for t in TS:
                    K = lpk_kernel(P, t)
                    va = np.array([by[i][s]["val"][t - 1] for i in idxs])
                    M = len(idxs)
                    sc = np.zeros(M)
                    for a in range(M):
                        cal = np.array([b for b in range(M) if b != a])
                        sc[a] = krr_predict(K[np.ix_(cal, cal)], K[a, cal], va[cal], lam=lam)
                    sr = y.max() - y[int(np.argmax(sc))]
                    b0 = y.max() - y[int(np.argmax(va))]
                    dl.append(sr - b0)
                per_seed.append(float(np.mean(dl)))
            d = np.array(per_seed)
            res[f"{lam:g}"] = dict(delta_pct=round(100 * float(d.mean()), 3),
                                   p=round(float(exact_signflip(d)), 5),
                                   n_seeds=len(d))
            print(f"{ds}/{pool} lam={lam:g}: delta={100 * d.mean():+.3f}pp "
                  f"p={exact_signflip(d):.4f}")
        out[f"{ds}/{pool}"] = res
    (RESULTS_ROOT / "krr_lambda.json").write_text(json.dumps(out, indent=2),
                                                  encoding="utf-8")
    print("wrote results/krr_lambda.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
