"""Same-modality control: the identical kPCA/KRR rankers on pool-standardised
validation-accuracy prefixes instead of training-loss prefixes.

Motivation (an earlier review): the main comparison gives the kernel the training-loss
prefix and the baseline the validation-accuracy value, so a reviewer can attribute the
deficit to the input modality.  This stage holds the kernel and the ranker fixed and
switches only the input, which is the missing input x structure cell.

Output: results/valacc_kernel.json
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
from reliability import exact_signflip, holm  # noqa: E402

POOLS = [("cifar10", "cross"), ("cifar100", "cross"), ("cifar100", "sep2"),
         ("cifar100", "vit")]
TS = tuple(range(10, 41, 2))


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


def zcols(X, t):
    A = X[:, :t].astype(float)
    mu = A.mean(axis=0)
    sd = A.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return (A - mu) / sd


def main():
    out = dict(ts=list(TS), pools={})
    ps = {"kpca": [], "krr": []}
    picks_same = []
    for ds, pool in POOLS:
        by, seeds = load(ds, pool)
        if not by:
            continue
        idxs = sorted(by)
        y = np.array([np.mean([by[i][s]["final"] for s in seeds]) for i in idxs])
        rec = {}
        for op in ("kpca", "krr"):
            per_seed = []
            for s in seeds:
                P = np.stack([by[i][s]["val"] for i in idxs])
                L = np.stack([by[i][s]["loss"] for i in idxs])
                dl = []
                for t in TS:
                    K = lpk_kernel(zcols(P, t), t)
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
                    dl.append(sr - sr_b0)
                    # pick identity between the val-acc kernel and the loss kernel
                    Kl = lpk_kernel(zcols(L, t), t)
                    if op == "kpca":
                        sl = kpca_scores(Kl)
                        if np.std(sl) > 1e-12 and np.std(va) > 1e-12 and \
                                np.corrcoef(sl, va)[0, 1] < 0:
                            sl = -sl
                        picks_same.append(float(np.argmax(sc) == np.argmax(sl)))
                per_seed.append(float(np.mean(dl)))
            arr = np.array(per_seed)
            rec[op] = dict(delta_pp=round(100 * float(arr.mean()), 3),
                           p=round(float(exact_signflip(arr)), 5),
                           per_seed=[round(float(v), 6) for v in arr])
            ps[op].append(rec[op]["p"])
            print(f"{ds}/{pool} {op}: {rec[op]['delta_pp']:+.3f}pp p={rec[op]['p']}")
        # rho1 of the val-acc matrix at t=20, first seed
        s0 = seeds[0]
        Pv = np.stack([by[i][s0]["val"] for i in idxs])
        A = zcols(Pv, 20)
        sv = np.linalg.svd(A, compute_uv=False)
        rec["rho1_valacc_t20"] = round(float((sv[0] ** 2) / (sv ** 2).sum()), 4)
        out["pools"][f"{ds}/{pool}"] = rec

    for op in ("kpca", "krr"):
        if ps[op]:
            adj = holm(np.asarray(ps[op], float))
            for (ds, pool), a in zip(POOLS, adj):
                k = f"{ds}/{pool}"
                if k in out["pools"]:
                    out["pools"][k][f"holm_{op}"] = round(float(a), 5)
    out["pick_same_share"] = round(float(np.mean(picks_same)), 4) if picks_same else None
    (RESULTS_ROOT / "valacc_kernel.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("pick identical share:", out["pick_same_share"])
    print("wrote results/valacc_kernel.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
