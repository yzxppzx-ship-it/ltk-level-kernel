"""P2 (table form): can Davis-Kahan certify the top-pick invariance at the measured premise?

an earlier round.  The paper's theorem is exact at rank one and the invariance is measured at
rho1=0.985-0.991.  An earlier review asked: can a perturbation bound certify it?  This stage computes the
bound honestly and reports whether any cell is certified.

Setup (per pool, seed; t=10 vs t=40):
  K_t   = LTK at t (raw);  Kc_t = J K_t J (what the ranker consumes)
  E     = K_10 - K_40;     Ec = J E J
  delta = lambda_1 - lambda_2 of Kc_40;  sin(theta) <= ||Ec||_2 / delta   (Davis-Kahan)
  v     = leading eigenvector of Kc_40 (the kPCA score vector the pipeline uses)
  m     = v_(1) - v_(2), the top-two oriented score gap
  bound = 2 * ||Ec||_2 / delta   (a pick can flip only if the margin is below it)
  certified = m > bound
Also reported: raw and centred Frobenius drift, and the required ||Ec||_2 for certification,
m * delta / 2, against the measured ||Ec||_2.

Output: results/near_rank_one.json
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
from lpk import fixed_sigma, lpk_kernel  # noqa: E402

POOLS = [("cifar10", "cross"), ("cifar100", "cross"), ("cifar100", "sep2"),
         ("cifar100", "vit")]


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
            val=np.array([r["val_acc"] for r in rows], float))
    common = sorted(set.intersection(*[set(v) for v in by.values()])) if by else []
    return by, common


def centered(K):
    M = K.shape[0]
    J = np.eye(M) - np.ones((M, M)) / M
    return J @ K @ J


def main():
    out = {}
    allrec = []
    for ds, pool in POOLS:
        by, seeds = load(ds, pool)
        if not by:
            continue
        idxs = sorted(by)
        recs = []
        for s in seeds:
            P = np.stack([by[i][s]["loss"] for i in idxs])
            va40 = np.array([by[i][s]["val"][39] for i in idxs], float)
            sig = fixed_sigma(P)
            K10 = lpk_kernel(P, 10, sigma=sig)
            K40 = lpk_kernel(P, 40, sigma=sig)
            Kc10, Kc40 = centered(K10), centered(K40)
            E, Ec = K10 - K40, Kc10 - Kc40
            w, V = np.linalg.eigh(Kc40)
            o = np.argsort(w)[::-1]
            w, V = w[o], V[:, o]
            v = V[:, 0]
            # the released ranker signs the axis by the current validation accuracy;
            # the margin must be measured on the signed score, not on the raw eigenvector
            va40 = np.array([by[i][s]["val"][39] for i in idxs], float)
            if np.std(v) > 1e-12 and np.std(va40) > 1e-12 and np.corrcoef(v, va40)[0, 1] < 0:
                v = -v
            delta = float(max(w[0] - w[1], 1e-12))
            sin_b = min(1.0, float(np.linalg.norm(Ec, 2) / delta))
            gap = np.sort(v)[::-1]
            m = float(gap[0] - gap[1])
            certified = bool(m > 2.0 * sin_b)
            need = m * delta / 2.0
            recs.append(dict(
                raw_drift=float(np.linalg.norm(E) / max(np.linalg.norm(K40), 1e-12)),
                cen_drift=float(np.linalg.norm(Ec) / max(np.linalg.norm(Kc40), 1e-12)),
                eig_ratio=float(w[1] / max(w[0], 1e-12)),
                sin_bound=sin_b, margin=m,
                required_norm=need, measured_norm=float(np.linalg.norm(Ec, 2)),
                ratio=float(np.linalg.norm(Ec, 2) / max(need, 1e-12)),
                certified=certified))
        keys = recs[0].keys()
        agg = {k: (bool(np.all([r[k] for r in recs])) if k == "certified"
                   else float(np.mean([r[k] for r in recs]))) for k in keys}
        out[f"{ds}/{pool}"] = dict(n_seeds=len(seeds), **{
            k: (v if isinstance(v, bool) else round(v, 6)) for k, v in agg.items()})
        out[f"{ds}/{pool}"]["by_seed"] = [
            {k: (v if isinstance(v, bool) else round(v, 6)) for k, v in r.items()}
            for r in recs]
        allrec.extend(recs)
        print(f"{ds}/{pool}: raw={agg['raw_drift']:.4f} centred={agg['cen_drift']:.4f} "
              f"eig={agg['eig_ratio']:.3f} sinB={agg['sin_bound']:.3f} m={agg['margin']:.4f} "
              f"ratio={agg['ratio']:.1f}x certified={agg['certified']}")
    out["_summary"] = dict(
        n_cells=len(allrec),
        n_certified=int(sum(r["certified"] for r in allrec)),
        worst_ratio=round(max(r["ratio"] for r in allrec), 1),
        best_ratio=round(min(r["ratio"] for r in allrec), 1))
    (RESULTS_ROOT / "near_rank_one.json").write_text(json.dumps(out, indent=2),
                                                     encoding="utf-8")
    print(json.dumps(out["_summary"], indent=2))
    print("wrote results/near_rank_one.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
