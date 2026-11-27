"""Design-time diagnostic: which pools can a trajectory kernel help on?

The paper's negative result was, in the an earlier review, vulnerable to one objection: the
four pools are all rank-one and all have a monotone (or anti-monotone) relation between the
training-loss level and the final accuracy, so a level ranker is either perfect or
disabled *by construction*, and "the kernel does not beat the free baseline" is then a
statement about the pools rather than about kernels.

This script answers that objection with the data already on disk, and turns the answer into
a quantity a practitioner can compute before trusting an early-selection method:

  rho1        the share of variance carried by the first singular value of the
              pool-standardised loss matrix. rho1 ~ 1 means every run's curve is a
              constant offset, so *any* whole-curve comparator is a level comparator.
  tau_la      Kendall tau between the mean training-loss level and the final accuracy.
              tau_la = -1 means "lower loss is better" holds exactly and the level rule is
              perfect; tau_la = +1 means the level rule points the wrong way.

Both are computed over every M-subset of every pool (M = 4, 5), which turns four pools into
a few hundred dependent observations, and the kernel-minus-baseline regret difference is
regressed on them. The subsets are NOT independent (they share configurations), so the
relation is reported as an exploratory trend with a within-pool sign check, not as a
significance test.

Output: results/rank_diagnostic.json
"""
import glob
import itertools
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
        idx = int(os.path.basename(d).split("_")[2])
        e = by.setdefault(idx, dict(loss=[], val=[], final=[]))
        e["loss"].append(np.array([r["train_loss"] for r in rows]))
        e["val"].append(np.array([r["val_acc"] for r in rows]))
        e["final"].append(float(json.load(open(fin, encoding="utf-8"))["final_test_acc"]))
    return {i: dict(loss=np.mean(v["loss"], 0), val=np.mean(v["val"], 0),
                    final=float(np.mean(v["final"]))) for i, v in by.items()
            if len(v["final"]) >= 2}


def rho1(P):
    Z = (P - P.mean(0)) / (P.std(0) + 1e-12)
    s = np.linalg.svd(Z, compute_uv=False)
    e = s ** 2
    return float(e[0] / e.sum())


def kernel_pick(P, va, t):
    """The paper's ranker: leading kPCA axis of the LTK, sign fixed by val accuracy."""
    s = kpca_scores(lpk_kernel(P, t))
    if np.std(s) > 1e-12 and np.std(va) > 1e-12 and np.corrcoef(s, va)[0, 1] < 0:
        s = -s
    return int(np.argmax(s))


def subset_row(C, idxs, ts):
    P = np.stack([C[i]["loss"] for i in idxs])
    y = np.array([C[i]["final"] for i in idxs])
    lev = np.array([C[i]["loss"].mean() for i in idxs])
    spread = float(y.max() - y.min())
    tau = float(stats.kendalltau(lev, y)[0]) if spread > 1e-9 else 0.0
    km, bm, dm = [], [], []
    mism = 0
    ncell = 0
    for t in ts:
        va = np.array([C[i]["val"][t - 1] for i in idxs])
        kp = kernel_pick(P, va, t)
        bp = int(np.argmax(va))
        # an earlier round: the closed-form cost (Eq. 6) is exact only if the kernel's pick is the
        # level extreme. Count the cells where it is not, so the paper can report the gap
        # between the oracle identity and the actual ranker.
        lp = int(np.argmin(np.array([C[i]["loss"][:t].mean() for i in idxs])))
        ncell += 1
        mism += int(kp != lp)
        # an earlier round: report the kernel's OWN normalised regret, Eq. (4), not only its excess
        # over the free baseline.  The old field was labelled "normalised kernel regret" but
        # held the difference, which understated the ViT kernel regret by exactly 2x.
        km.append(float(y.max() - y[kp]))
        bm.append(float(y.max() - y[bp]))
        dm.append(float(y[bp] - y[kp]))
    return dict(rho1=round(rho1(P[:, :max(ts)]), 4), tau_la=round(tau, 3),
                spread=round(spread, 4),
                kernel_regret=round(float(np.mean(km)), 5),
                b0_regret=round(float(np.mean(bm)), 5),
                delta=round(float(np.mean(dm)), 5),
                kernel_regret_norm=round(float(np.mean(km)) / spread, 4) if spread > 1e-9 else 0.0,
                b0_regret_norm=round(float(np.mean(bm)) / spread, 4) if spread > 1e-9 else 0.0,
                delta_norm=round(float(np.mean(dm)) / spread, 4) if spread > 1e-9 else 0.0,
                level_pick_mismatch=mism, n_cells=ncell)


def main():
    rows, pools = [], {}
    for ds, pool in POOLS:
        C = load(ds, pool)
        if len(C) < 4:
            continue
        T = min(len(C[i]["loss"]) for i in C)
        ts = [t for t in (10, 20, 30, 40) if t <= T]
        pools[f"{ds}/{pool}"] = subset_row(C, sorted(C), ts)
        for M in (4, 5):
            if len(C) < M:
                continue
            for combo in itertools.combinations(sorted(C), M):
                r = subset_row(C, list(combo), ts)
                r.update(pool=f"{ds}/{pool}", M=M, members=list(combo))
                rows.append(r)

    X = np.array([r["rho1"] for r in rows], float)
    T = np.array([r["tau_la"] for r in rows], float)
    Y = np.array([r["delta_norm"] for r in rows], float)
    YK = np.array([r["kernel_regret_norm"] for r in rows], float)
    YB = np.array([r["b0_regret_norm"] for r in rows], float)
    fit = {}
    if len(rows) > 5:
        A = np.column_stack([np.ones_like(T), T])
        beta, *_ = np.linalg.lstsq(A, Y, rcond=None)
        pred = A @ beta
        ss_res = float(np.sum((Y - pred) ** 2))
        ss_tot = float(np.sum((Y - Y.mean()) ** 2))
        fit["delta_norm_on_tau"] = dict(slope=round(float(beta[1]), 4),
                                        intercept=round(float(beta[0]), 4),
                                        r2=round(1 - ss_res / ss_tot, 4),
                                        spearman=round(float(stats.spearmanr(T, Y)[0]), 4),
                                        n=len(rows))
        fit["delta_norm_on_rho1"] = dict(
            spearman=round(float(stats.spearmanr(X, Y)[0]), 4), n=len(rows))
        # an earlier round: the diagnostic is supposed to predict what the KERNEL costs, and to be
        # specific to the kernel.  Both are now reported: the kernel's own Eq. (4) regret,
        # and the free baseline's, on the same subsets.
        fit["kernel_norm_on_tau"] = dict(
            spearman=round(float(stats.spearmanr(T, YK)[0]), 4),
            max=round(float(YK.max()), 4), n=len(rows))
        fit["b0_norm_on_tau"] = dict(
            spearman=round(float(stats.spearmanr(T, YB)[0]), 4),
            max=round(float(YB.max()), 4), n=len(rows))
        # Cluster bootstrap over pools: the 119 subsets share configurations, so the
        # percentile interval over subsets is not a 95% interval.  Resampling pools is the
        # coarsest honest unit available (4 clusters, so it is itself approximate).
        rng = np.random.default_rng(20260101)
        pool_ids = np.array([r["pool"] for r in rows])
        uniq = sorted(set(pool_ids))
        boots = []
        for _ in range(1000):
            pick = rng.choice(len(uniq), len(uniq), replace=True)
            sel = np.concatenate([np.where(pool_ids == uniq[j])[0] for j in pick])
            if len(set(T[sel])) > 1 and len(set(Y[sel])) > 1:
                boots.append(float(stats.spearmanr(T[sel], Y[sel])[0]))
        if boots:
            fit["delta_norm_on_tau_pool_bootstrap"] = dict(
                lo=round(float(np.percentile(boots, 2.5)), 3),
                hi=round(float(np.percentile(boots, 97.5)), 3),
                B=len(boots))
        # leave-one-pool-out: is the trend carried by one pool?
        loo = {}
        for p_ in uniq:
            m = pool_ids != p_
            if len(set(T[m])) > 1 and len(set(Y[m])) > 1:
                loo[p_] = round(float(stats.spearmanr(T[m], Y[m])[0]), 3)
        fit["leave_one_pool_out_spearman"] = loo
    # does the relation hold inside every pool separately, or only between pools?
    within = {}
    for key in pools:
        sub = [r for r in rows if r["pool"] == key]
        if len(sub) >= 8:
            taus_sub = [r["tau_la"] for r in sub]
            dns = [r["delta_norm"] for r in sub]
            sp = (float(stats.spearmanr(taus_sub, dns)[0])
                  if len(set(taus_sub)) > 1 and len(set(dns)) > 1 else None)
            within[key] = dict(
                spearman_tau_delta=round(sp, 3) if sp is not None and np.isfinite(sp) else None,
                rho1_range=[min(r["rho1"] for r in sub), max(r["rho1"] for r in sub)],
                n=len(sub))

    out = dict(full_pools=pools, subsets=rows, fit=fit, within_pool=within,
               note=("subsets share configurations and are therefore dependent; the "
                     "Spearman and R^2 are descriptive. within_pool checks that the "
                     "relation is not an artefact of pooling pools with different "
                     "accuracy spreads."))
    (RESULTS_ROOT / "rank_diagnostic.json").write_text(json.dumps(out, indent=2),
                                                      encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "subsets"}, indent=2))
    print(f"\nwrote results/rank_diagnostic.json ({len(rows)} subsets)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
