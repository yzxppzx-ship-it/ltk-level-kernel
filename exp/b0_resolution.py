"""Why does the free baseline win?  Its own resolution at t predicts the gap.

Reviewers C and E1 argued that the paper's explanation (the kernel is a level rule) is
sufficient but not the cause: the baseline ranks by the prefix of the very observable it is
trying to predict, so it wins wherever its own early ranking has resolved.  This stage measures
that resolution directly and tests whether it explains more than rho1 or tau_la do.

Per (pool, seed, checkpoint):
  tau_b0    Kendall tau between the validation-accuracy ranking at t and the final ranking
  b0_nr     the baseline's normalised regret at t
  k_nr      the kernel's normalised regret at t
  gap_nr    k_nr - b0_nr
Reported: the per-pool tau_b0 trajectory, and Spearman correlations across all cells of
tau_b0 with b0_nr, k_nr and gap_nr, next to the same correlations for rho1 and tau_la.

Output: results/b0_resolution.json
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import RESULTS_ROOT  # noqa: E402
from lpk import fixed_sigma, kpca_scores, lpk_kernel  # noqa: E402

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


def main():
    rows = []
    per_pool = {}
    for ds, pool in POOLS:
        by, seeds = load(ds, pool)
        if not by:
            continue
        idxs = sorted(by)
        y = np.array([np.mean([by[i][s]["final"] for s in seeds]) for i in idxs])
        spread = float(y.max() - y.min())
        traj = {t: [] for t in TS}
        for s in seeds:
            P = np.stack([by[i][s]["loss"] for i in idxs])
            sig = fixed_sigma(P)
            for t in TS:
                va = np.array([by[i][s]["val"][t - 1] for i in idxs])
                if np.std(va) <= 1e-12 or np.std(y) <= 1e-12:
                    continue
                tau_b0 = float(kendalltau(va, y, variant="b")[0])
                kb = int(np.argmax(va))
                b0_nr = float((y.max() - y[kb]) / spread) if spread > 1e-9 else 0.0
                K = lpk_kernel(P, t, sigma=sig)
                sc = kpca_scores(K)
                if np.std(sc) > 1e-12 and np.corrcoef(sc, va)[0, 1] < 0:
                    sc = -sc
                kp = int(np.argmax(sc))
                k_nr = float((y.max() - y[kp]) / spread) if spread > 1e-9 else 0.0
                lev = P[:, :t].mean(axis=1)
                tau_la = float(kendalltau(lev, y, variant="b")[0])
                Z = (P[:, :t] - P[:, :t].mean(0)) / (P[:, :t].std(0) + 1e-12)
                ev = np.linalg.svd(Z, compute_uv=False) ** 2
                rho1 = float(ev[0] / ev.sum()) if ev.sum() > 0 else 0.0
                rows.append(dict(pool=f"{ds}/{pool}", seed=s, t=t, tau_b0=tau_b0,
                                 b0_nr=b0_nr, k_nr=k_nr, gap_nr=k_nr - b0_nr,
                                 tau_la=tau_la, rho1=rho1))
                traj[t].append(tau_b0)
        per_pool[f"{ds}/{pool}"] = {str(t): round(float(np.mean(v)), 4)
                                    for t, v in traj.items() if v}
        print(f"{ds}/{pool}: tau_b0(t=10)={np.mean(traj[10]):+.3f} "
              f"tau_b0(t=40)={np.mean(traj[40]):+.3f}")

    def sp(a, b):
        va = [r[a] for r in rows]
        vb = [r[b] for r in rows]
        return float(spearmanr(va, vb)[0])

    out = dict(n_cells=len(rows),
               tau_b0_trajectory=per_pool,
               spearman=dict(
                   tau_b0_vs_b0_nr=sp("tau_b0", "b0_nr"),
                   tau_b0_vs_kernel_nr=sp("tau_b0", "k_nr"),
                   tau_b0_vs_gap_nr=sp("tau_b0", "gap_nr"),
                   rho1_vs_b0_nr=sp("rho1", "b0_nr"),
                   rho1_vs_gap_nr=sp("rho1", "gap_nr"),
                   tau_la_vs_b0_nr=sp("tau_la", "b0_nr"),
                   tau_la_vs_gap_nr=sp("tau_la", "gap_nr")))
    (RESULTS_ROOT / "b0_resolution.json").write_text(json.dumps(out, indent=2),
                                                    encoding="utf-8")
    print(json.dumps(out["spearman"], indent=2))
    print("wrote results/b0_resolution.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
