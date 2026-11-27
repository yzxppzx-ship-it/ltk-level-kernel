"""How much does the Gram matrix actually move? Prop. 1 is exact at rank one; the pools are not.

an earlier round (panel): the manuscript said "the Gram matrix does not change with the checkpoint",
which is true only at rank Z = 1.  At the measured premise the matrix does change, and the
paper must report by how much rather than assert invariance.  This stage quantifies the gap
between the exact theorem and the measured pools, per seed:

  rho1(t)                      first singular share at t = 10 and t = 40
  frob_drift                   ||K_10 - K_40||_F / ||K_40||_F
  max_entry_drift              max_{ij} |K_10 - K_40|
  axis_angle_deg               angle between the leading eigenvectors at the two checkpoints
  eig_ratio                    lambda_2 / lambda_1 at t = 40
  dk_bound_deg                 Davis-Kahan: arcsin(||E||_2 / (lambda_1 - lambda_2)) in degrees,
                               an upper bound on the axis rotation caused by E = K_10 - K_40

Output: results/kernel_drift.json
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
T_REF, T_LATE = 10, 40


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
        by.setdefault(int(p[2]), {})[int(p[3][1:])] = np.array(
            [r["train_loss"] for r in rows], float)
    if not by:
        return {}, []
    common = sorted(set.intersection(*[set(v) for v in by.values()]))
    return by, common


def leading(K):
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    w, V = np.linalg.eigh(H @ K @ H)
    o = np.argsort(w)[::-1]
    return w[o], V[:, o]


def main():
    out = {}
    for ds, pool in POOLS:
        by, seeds = load(ds, pool)
        if not by:
            continue
        idxs = sorted(by)
        recs = []
        for s in seeds:
            P = np.stack([by[i][s] for i in idxs])
            sig = fixed_sigma(P)
            K10 = lpk_kernel(P, T_REF, sigma=sig)
            K40 = lpk_kernel(P, T_LATE, sigma=sig)
            E = K10 - K40
            M = K40.shape[0]
            J = np.eye(M) - np.ones((M, M)) / M
            Ec = J @ E @ J
            Kc10, Kc40 = J @ K10 @ J, J @ K40 @ J
            wc, Vc = leading(Kc40)
            w, V = leading(K40)
            gap_K = float(max(w[0] - w[1], 1e-12))
            gap_c = float(max(wc[0] - wc[1], 1e-12))
            v40 = V[:, 0]
            w10, V10 = leading(K10)
            v10 = V10[:, 0]
            if float(v10 @ v40) < 0:
                v10 = -v10
            ang = float(np.degrees(np.arccos(np.clip(abs(v10 @ v40), -1.0, 1.0))))
            gap = float(max(w[0] - w[1], 1e-12))
            sin_bound = min(1.0, float(np.linalg.norm(E, 2) / gap))
            recs.append(dict(
                rho1_t10=float(np.linalg.svd(
                    (P[:, :T_REF] - P[:, :T_REF].mean(0))
                    / (P[:, :T_REF].std(0) + 1e-12), compute_uv=False)[0] ** 2
                    / np.sum(np.linalg.svd(
                        (P[:, :T_REF] - P[:, :T_REF].mean(0))
                        / (P[:, :T_REF].std(0) + 1e-12), compute_uv=False) ** 2)),
                rho1_t40=float(np.linalg.svd(
                    (P[:, :T_LATE] - P[:, :T_LATE].mean(0))
                    / (P[:, :T_LATE].std(0) + 1e-12), compute_uv=False)[0] ** 2
                    / np.sum(np.linalg.svd(
                        (P[:, :T_LATE] - P[:, :T_LATE].mean(0))
                        / (P[:, :T_LATE].std(0) + 1e-12), compute_uv=False) ** 2)),
                frob_drift=float(np.linalg.norm(E) / max(np.linalg.norm(K40), 1e-12)),
                max_entry_drift=float(np.max(np.abs(E))),
                axis_angle_deg=ang,
                eig_ratio=float(w[1] / max(w[0], 1e-12)),
                dk_bound_deg=float(np.degrees(np.arcsin(sin_bound))),
                cen_drift=float(np.linalg.norm(Ec) / max(np.linalg.norm(Kc40), 1e-12)),
                norm_E2=float(np.linalg.norm(E, 2)),
                norm_Ec2=float(np.linalg.norm(Ec, 2)),
                gap_K=gap_K,
                gap_c=gap_c,
                dk_bound_c_deg=float(np.degrees(np.arcsin(min(1.0, np.linalg.norm(Ec, 2) / gap_c)))),
            ))
        keys = recs[0].keys()
        agg = {k: float(np.mean([r[k] for r in recs])) for k in keys}
        # R-16: the (10,40) pair is not the only comparison; sweep adjacent pairs.
        adj = []
        for s in seeds[:6]:
            P = np.stack([by[i][s] for i in idxs])
            sig = fixed_sigma(P)
            ks = {t: lpk_kernel(P, t, sigma=sig) for t in range(10, 41, 2)}
            for a, b in zip(range(10, 40, 2), range(12, 42, 2)):
                if b not in ks:
                    continue
                Eab = ks[a] - ks[b]
                wa, Va = leading(ks[a])
                wb, Vb = leading(ks[b])
                va, vb = Va[:, 0], Vb[:, 0]
                if float(va @ vb) < 0:
                    va = -va
                adj.append(dict(t_from=a, t_to=b,
                                frob=float(np.linalg.norm(Eab) / max(np.linalg.norm(ks[b]), 1e-12)),
                                angle=float(np.degrees(np.arccos(np.clip(abs(va @ vb), -1, 1))))))
        if adj:
            pairs = {}
            for r in adj:
                pairs.setdefault((r["t_from"], r["t_to"]), []).append(r)
            pair_means = [dict(t_from=k[0], t_to=k[1],
                               frob=float(np.mean([x["frob"] for x in v])),
                               angle=float(np.mean([x["angle"] for x in v])))
                          for k, v in sorted(pairs.items())]
            worst = max(pair_means, key=lambda r: r["frob"])
            out_adj = dict(max_adjacent_drift=round(worst["frob"], 6),
                           max_adjacent_angle_deg=round(worst["angle"], 6),
                           argmax_pair=[worst["t_from"], worst["t_to"]],
                           pairs=[{k: (round(v, 6) if isinstance(v, float) else v)
                                   for k, v in r.items()} for r in pair_means])
        else:
            out_adj = {}
        out[f"{ds}/{pool}"] = dict(
            n_seeds=len(seeds), n_configs=len(idxs),
            **{k: round(v, 6) for k, v in agg.items()},
            adjacent=out_adj,
            by_seed=[{k: round(r[k], 6) for k in keys} for r in recs])
        print(f"{ds}/{pool}: rho1(t10)={agg['rho1_t10']:.4f} rho1(t40)={agg['rho1_t40']:.4f} "
              f"drift={agg['frob_drift']:.4f} maxentry={agg['max_entry_drift']:.3f} "
              f"angle={agg['axis_angle_deg']:.2f} eig_ratio={agg['eig_ratio']:.3f} "
              f"DK={agg['dk_bound_deg']:.1f}")
    (RESULTS_ROOT / "kernel_drift.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote results/kernel_drift.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
