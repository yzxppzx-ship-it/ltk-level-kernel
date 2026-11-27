"""P1 (reframed): the level-free ablation on the full external benchmark.

an earlier round.  The 4-pool ablation says the level-free kernel is catastrophic on three pools and
perfect on the transformer pool.  Reviewers asked whether that is a second positive result
("level-free helps on low-rho1 pools").  The feasibility probe said 12.8% wins; the code audit
said: add the level-rule comparator, remove the tau feature that reads final accuracy, ablate
the accuracy-based sign, freeze sigma, and report dataset-cluster intervals.

This stage does exactly that on all 35 LCBench datasets (3500 pools):
  B0       current validation accuracy
  level    argmin mean training loss over the prefix
  full     the released LTK--kPCA (accuracy-signed)
  shape    level-free (row-mean removed from z), accuracy-signed
  shape+   same, sign fixed +1;  shape-  sign fixed -1
Per-checkpoint normalised regret, win rates vs B0, win rates vs the level rule, per-family and
per-dataset heterogeneity, and a dataset-cluster bootstrap interval on the pooled win rate.

Output: results/shape_lcbench.json
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import RESULTS_ROOT  # noqa: E402


def nr(y, pick):
    spread = float(y.max() - y.min())
    return (float(y.max() - y[pick]) / spread) if spread > 1e-9 else 0.0


def shape_score(P, t, sigma_sh):
    from lpk import kpca_scores, mean_sq_dist, standardize_paths
    Z = standardize_paths(P[:, :t])
    Z = Z - Z.mean(axis=1, keepdims=True)
    K = np.exp(-mean_sq_dist(Z) / (2.0 * sigma_sh ** 2))
    return kpca_scores(K)


def sign_fix(s, va):
    if np.std(s) <= 1e-12 or np.std(va) <= 1e-12:
        return s
    return s if np.corrcoef(s, va)[0, 1] >= 0 else -s


def main():
    import lcbench_replication as lr
    from lpk import fixed_sigma, kpca_scores, mean_sq_dist, standardize_paths

    lcb = HERE.parent / "data" / "lcbench"
    datasets = sorted(d.name for d in lcb.iterdir() if d.is_dir())
    ranks = ("B0", "level", "full", "shape", "shapeP", "shapeM")
    rows = []
    for ds in datasets:
        d = lr.load_dataset(ds)
        rng = np.random.default_rng(lr.POOL_SEED)
        pools, _ = lr.make_pools(d["fin"], rng)
        for fam, pid, members, _band in pools:
            y = np.asarray([d["fin"][j] for j in members], float)
            P = np.stack([d["loss"][j] for j in members])
            if float(y.max() - y.min()) <= 1e-9:
                continue
            sig = lr.fixed_sigma(P)
            # sigma for the level-free representation, FROZEN on the first 10 epochs
            Z10 = standardize_paths(P[:, :10])
            Z10 = Z10 - Z10.mean(axis=1, keepdims=True)
            iu = np.triu_indices(len(Z10), k=1)
            med = float(np.median(mean_sq_dist(Z10)[iu])) if len(iu[0]) else 1.0
            sig_sh = float(np.sqrt(max(med, 1e-12)))
            rec = dict(ds=ds, fam=fam, M=len(members), spread=float(y.max() - y.min()))
            for t in lr.CKPTS:
                va = np.array([d["val"][j][t - 1] for j in members], float)
                lev = P[:, :t].mean(axis=1)
                full = sign_fix(kpca_scores(lr.ltk_kernel(P, t, sig)), va)
                sh = shape_score(P, t, sig_sh)
                shs = sign_fix(sh, va)
                rec[f"B0_{t}"] = nr(y, int(np.argmax(va)))
                rec[f"level_{t}"] = nr(y, int(np.argmin(lev)))
                rec[f"full_{t}"] = nr(y, int(np.argmax(full)))
                rec[f"shape_{t}"] = nr(y, int(np.argmax(shs)))
                rec[f"shapeP_{t}"] = nr(y, int(np.argmax(sh)))
                rec[f"shapeM_{t}"] = nr(y, int(np.argmax(-sh)))
            y10 = y
            from scipy.stats import kendalltau
            rec["tau10"] = float(kendalltau(P[:, :10].mean(1), y10, variant="b")[0])
            rows.append(rec)
        if (datasets.index(ds) + 1) % 10 == 0:
            print(f"  {datasets.index(ds) + 1}/{len(datasets)} datasets, {len(rows)} pools")

    def arr(rk, t):
        return np.array([r[f"{rk}_{t}"] for r in rows], float)

    out = dict(n_pools=len(rows), n_datasets=len(datasets), by_t={}, win={})
    for t in lr.CKPTS:
        out["by_t"][str(t)] = {rk: round(float(arr(rk, t).mean()), 4) for rk in ranks}
    # per-pool mean over the SAME checkpoints as the paper table (10-40), then win rates
    TS_MAIN = (10, 20, 30, 40)
    mean = {rk: np.mean([arr(rk, t) for t in TS_MAIN], axis=0) for rk in ranks}
    b0 = mean["B0"]
    ties = np.isclose
    win = {rk: (mean[rk] < b0 - 1e-9) for rk in ranks if rk != "B0"}
    for rk, w in win.items():
        out["win"][rk] = round(float(w.mean()), 4)
    # shape vs the level rule, and per-t decay of the shape win rate
    out["win"]["shape_vs_level"] = round(float((mean["shape"] < mean["level"] - 1e-9).mean()), 4)
    out["win_by_t"] = {str(t): round(float((arr("shape", t) < arr("B0", t) - 1e-9).mean()), 4)
                       for t in lr.CKPTS}
    # dataset-cluster bootstrap on the shape-vs-B0 win rate
    rng = np.random.default_rng(20261124)
    idx = {}
    for i, r in enumerate(rows):
        idx.setdefault(r["ds"], []).append(i)
    wvec = win["shape"]
    groups = [np.array(v) for v in idx.values()]
    reps = []
    for _ in range(2000):
        pick = rng.integers(0, len(groups), len(groups))
        vals = np.concatenate([wvec[groups[g]] for g in pick])
        reps.append(vals.mean())
    out["shape_win_ci"] = [round(float(np.percentile(reps, 2.5)), 4),
                           round(float(np.percentile(reps, 97.5)), 4)]
    # heterogeneity and the uninformative-level bin
    per_ds = {ds: round(float(wvec[np.array(v)].mean()), 4) for ds, v in idx.items()}
    out["per_dataset"] = per_ds
    tau = np.array([r["tau10"] for r in rows], float)
    for lo, hi, name in ((0.0, 0.05, "tau_near_zero"), (-0.3, 0.3, "tau_small")):
        m = (np.abs(tau) <= hi) if name == "tau_near_zero" else ((tau >= lo) & (tau <= hi))
        if m.sum():
            out[f"bin_{name}"] = dict(n=int(m.sum()),
                                      shape=round(float(mean["shape"][m].mean()), 4),
                                      b0=round(float(b0[m].mean()), 4),
                                      level=round(float(mean["level"][m].mean()), 4))
    by_fam = {}
    for fam in ("random6", "random20", "tight6"):
        m = np.array([r["fam"] == fam for r in rows])
        by_fam[fam] = dict(n=int(m.sum()),
                           shape_win=round(float(wvec[m].mean()), 4),
                           level_win=round(float(win["level"][m].mean()), 4),
                           shape=round(float(mean["shape"][m].mean()), 4),
                           b0=round(float(b0[m].mean()), 4))
    out["by_family"] = by_fam
    import json
    (RESULTS_ROOT / "shape_lcbench.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_dataset"}, indent=2))
    print("wrote results/shape_lcbench.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
