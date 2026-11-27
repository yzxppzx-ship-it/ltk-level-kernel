"""Audit the identities that the paper's comparison rests on, cell by cell.

Three claims in the manuscript are about *every* (pool, seed, checkpoint) cell, not about an
average, and a reader cannot check them from a table of means:

  * LTK-anchor returns the current validation leader for any RBF, because k(i,i)=1 is the
    maximum of the kernel.  Claim: anchor pick == B0 pick in every cell.
  * LTK-kPCA is the constant "lowest mean loss" ranker.  Claim: kPCA pick == level pick in
    every cell.
  * Power-law extrapolation makes the same pick as kPCA.  Claim: EXTRAP pick == kPCA pick in
    every cell.

This script recomputes all three from the raw per-run logs, using exactly the ranker
definitions of exp/endpoints.py, and writes the cell counts plus three descriptive constants
that the prose quotes (parameter range, the loss-vs-log-learning-rate correlation, and the
validation-carve-out size).

Output: results/identity_audit.json
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS_ROOT  # noqa: E402
from lpk import kpca_scores, lpk_kernel  # noqa: E402

POOLS = [("cifar10", "cross"), ("cifar100", "cross"), ("cifar100", "sep2"),
         ("cifar100", "vit")]


def load(ds, pool):
    by = {}
    for d in glob.glob(str(RESULTS_ROOT / "runs" / f"{ds}_{pool}_*")):
        f, fin = os.path.join(d, "metrics.jsonl"), os.path.join(d, "final.json")
        if not (os.path.exists(f) and os.path.exists(fin)):
            continue
        rows = [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()]
        if len(rows) < 40:
            continue
        parts = os.path.basename(d).split("_")
        idx, seed = int(parts[2]), int(parts[3][1:])
        final = json.load(open(fin, encoding="utf-8"))
        by.setdefault(idx, {})[seed] = dict(
            loss=np.array([r["train_loss"] for r in rows], float),
            val=np.array([r["val_acc"] for r in rows], float),
            final=float(final["final_test_acc"]),
            n_params=int(final["n_params"]),
            lr=float(final["cfg"]["lr"]),
            wd=float(final["cfg"]["wd"]))
    if not by:
        return {}
    common = sorted(set.intersection(*[set(v) for v in by.values()]))
    return by, common


def picks(pi, idxs, t):
    P = np.stack([pi[i]["loss"] for i in idxs])
    va = np.array([pi[i]["val"][t - 1] for i in idxs])
    K = lpk_kernel(P, t)
    s = kpca_scores(K)
    if np.std(s) > 1e-12 and np.std(va) > 1e-12 and np.corrcoef(s, va)[0, 1] < 0:
        s = -s
    kp = int(np.argmax(s))
    a = int(np.argmax(va))
    lv = int(np.argmin(np.array([pi[i]["loss"][:t].mean() for i in idxs])))
    ex = []
    for i in idxs:
        y = np.maximum(pi[i]["loss"][:t], 1e-6)
        x = np.log(np.arange(1, t + 1, dtype=float))
        A = np.column_stack([np.ones_like(x), x])
        coef, *_ = np.linalg.lstsq(A, np.log(y), rcond=None)
        T = len(pi[i]["loss"])
        ex.append(float(np.exp(coef[0] + coef[1] * np.log(T))))
    ex = int(np.argmin(ex))
    return dict(kpca=kp, b0=a, level=lv, extrap=ex, anchor=int(np.argmax(K[:, a])))


def main():
    out = dict(pools={}, params={}, tau_log_lr={}, n_val_images=None, dmin_val={})
    tot = dict(cells=0, anchor_same_b0=0, kpca_same_level=0, extrap_same_kpca=0)
    params = []
    for ds, pool in POOLS:
        loaded = load(ds, pool)
        if not loaded:
            continue
        by, seeds = loaded
        idxs = sorted(by)
        T = min(min(len(by[i][s]["loss"]) for s in seeds) for i in idxs)
        c = dict(cells=0, anchor_same_b0=0, kpca_same_level=0, extrap_same_kpca=0)
        for s in seeds:
            pi = by_s = {i: by[i][s] for i in idxs}
            for t in range(10, T + 1):
                p = picks(pi, idxs, t)
                c["cells"] += 1
                c["anchor_same_b0"] += int(p["anchor"] == p["b0"])
                c["kpca_same_level"] += int(p["kpca"] == p["level"])
                c["extrap_same_kpca"] += int(p["extrap"] == p["kpca"])
        out["pools"][f"{ds}/{pool}"] = c
        for k in tot:
            tot[k] += c[k]
        params += [by[i][s]["n_params"] for i in idxs for s in seeds]
        # loss level vs log learning rate, across configurations (seed-averaged)
        lev = np.array([np.mean([by[i][s]["loss"].mean() for s in seeds]) for i in idxs])
        lr = np.array([np.log10(by[i][seeds[0]]["lr"]) for i in idxs])
        out["tau_log_lr"][f"{ds}/{pool}"] = dict(
            tau=round(float(stats.kendalltau(lev, lr)[0]), 4),
            n_lr_levels=int(len(set(lr.tolist()))))
        print(f"{ds}/{pool}: {c}")

    out["total"] = tot
    out["params"] = dict(min_m=round(min(params) / 1e6, 3), max_m=round(max(params) / 1e6, 3),
                         n_runs=len(params))
    taus = [v["tau"] for v in out["tau_log_lr"].values()]
    out["tau_log_lr_min"] = min(taus)
    out["tau_log_lr_max"] = max(taus)

    # validation carve-out: val_size = min(5000, n_train // 5) = 5000 on CIFAR; the discordance
    # rates are the measured ones, so the design minimum detectable difference follows.
    n_val = 5000
    out["n_val_images"] = n_val
    nulls = RESULTS_ROOT / "nulls.json"
    if nulls.exists():
        nj = json.loads(nulls.read_text(encoding="utf-8"))
        for ds, pool in POOLS:
            # nulls.json stores discordance under a pool key; fall back to the paper's values
            key = f"{ds}/{pool}"
            rho = None
            for cand in (nj.get(key), (nj.get("discordance") or {}).get(key)):
                if isinstance(cand, dict) and cand.get("rho_d") is not None:
                    rho = float(cand["rho_d"])
                    break
            if rho is not None:
                out["dmin_val"][key] = round(100 * 2.8016 * (rho / n_val) ** 0.5, 3)
    (RESULTS_ROOT / "identity_audit.json").write_text(json.dumps(out, indent=2),
                                                      encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "pools"}, indent=2))
    print("wrote results/identity_audit.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
