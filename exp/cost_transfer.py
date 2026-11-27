"""Does a pilot price the level rule on a pool you have not run?  (Reviewer C/D/E2.)

Eq. (6) is an oracle decomposition: it needs the target pool's own final accuracies.  The
practitioner question is whether statistics available at t = 10 -- the level rule's normalised
regret, rho1 and tau_la -- predict the level rule's regret at t = 50 on a *different* pool.
This stage answers it on LCBench, leave-one-dataset-out, which is the closest available
approximation to "pilot on pool A, deploy on pool B".

Models compared (all linear, intercept fitted, evaluated out-of-dataset):
  mean only            (reference, R^2 = 0 by construction)
  NR*(10)              the level rule's own earlier regret
  NR*(10) + tau_la(10) + rho1(10)

Output: results/cost_transfer.json
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import RESULTS_ROOT  # noqa: E402


def nr_level(P, y, t):
    lev = P[:, :t].mean(axis=1)
    pick = int(np.argmin(lev))
    spread = float(y.max() - y.min())
    return (float(y.max() - y[pick]) / spread) if spread > 1e-9 else 0.0


def rho1(P, t):
    Z = (P[:, :t] - P[:, :t].mean(0)) / (P[:, :t].std(0) + 1e-12)
    ev = np.linalg.svd(Z, compute_uv=False) ** 2
    return float(ev[0] / ev.sum()) if ev.sum() > 0 else 0.0


def tau_la(P, y, t):
    lev = P[:, :t].mean(axis=1)
    if np.std(lev) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0
    v = float(kendalltau(lev, y, variant="b")[0])
    return v if np.isfinite(v) else 0.0


def main():
    try:
        import lcbench_replication as lr
    except Exception as e:
        print(f"LCBench helpers unavailable: {e}")
        return 1
    datasets = sorted(d.name for d in (HERE.parent / "data" / "lcbench").iterdir()
                      if d.is_dir())
    rec = []
    for ds in datasets:
        d = lr.load_dataset(ds)
        rng = np.random.default_rng(lr.POOL_SEED)
        pools, _ = lr.make_pools(d["fin"], rng)
        for fam, pid, members, _band in pools:
            y = np.asarray([d["fin"][j] for j in members], float)
            P = np.stack([d["loss"][j] for j in members])
            rec.append(dict(ds=ds,
                            nr10=nr_level(P, y, 10), nr50=nr_level(P, y, 50),
                            tau10=tau_la(P, y, 10), rho10=rho1(P, 10)))
    print(f"{len(rec)} pools, {len(datasets)} datasets")
    y = np.array([r["nr50"] for r in rec])
    groups = np.array([r["ds"] for r in rec])

    def loso(feats):
        X = np.asarray([[r[f] for f in feats] for r in rec], float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        pred = np.full(len(rec), np.nan)
        for g in np.unique(groups):
            tr = groups != g
            A = np.column_stack([np.ones(tr.sum()), X[tr]])
            coef, *_ = np.linalg.lstsq(A, y[tr], rcond=None)
            pred[~tr] = np.column_stack([np.ones((~tr).sum()), X[~tr]]) @ coef
        ss = float(np.sum((y - pred) ** 2))
        tot = float(np.sum((y - y.mean()) ** 2))
        return dict(r2=round(1 - ss / tot, 4) if tot > 0 else None,
                    mae=round(float(np.mean(np.abs(y - pred))), 4),
                    spearman=round(float(np.corrcoef(
                        np.argsort(np.argsort(pred)), np.argsort(np.argsort(y)))[0, 1]), 4))

    out = dict(n_pools=len(rec), n_datasets=len(np.unique(groups)),
               nr50_mean=round(float(y.mean()), 4), nr50_sd=round(float(y.std()), 4),
               models=dict(
                   mean_only=dict(r2=0.0, mae=round(float(np.mean(np.abs(y - y.mean()))), 4)),
                   nr10=loso(["nr10"]),
                   full=loso(["nr10", "tau10", "rho10"])))
    import json
    (RESULTS_ROOT / "cost_transfer.json").write_text(json.dumps(out, indent=2),
                                                     encoding="utf-8")
    print(json.dumps(out, indent=2))
    print("wrote results/cost_transfer.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
