"""Three kernels, one ranker: is the trajectory kernel doing anything the level cannot?

The an earlier domain objection argued that the pool-standardised loss-trajectory kernel (LTK) is
a loss-level kernel in disguise. A correlation is suggestive; a decisive test keeps the
paper's *exact* ranker (RBF kernel on pool-standardised loss prefixes, kPCA first axis,
sign fixed by observable validation accuracy) and changes only the input representation:

  level : each run's curve is replaced by its mean loss level (a constant curve).
  shape : each run's curve has its own mean removed, so only the trajectory shape remains.
  full  : the paper's kernel, unchanged.

If full matches level on every pool, the kernel is a level kernel. If shape ranks as well
as full, the kernel is a trajectory kernel. If shape collapses to the random ranker's
regret, trajectory shape carries no usable signal in this regime.

Output: results/kernel_variants.json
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


def discover():
    """Every pool with at least six configurations and two seeds."""
    found = {}
    for d in glob.glob(str(RESULTS_ROOT / "runs" / "*")):
        if not os.path.isdir(d):
            continue
        m = os.path.basename(d).split("_")
        if len(m) < 4:
            continue
        try:
            idx, seed = int(m[2]), int(m[3][1:])
        except (ValueError, IndexError):
            continue
        found.setdefault((m[0], m[1]), {}).setdefault(idx, set()).add(seed)
    return sorted(k for k, v in found.items() if len(v) >= 6)


def load_pool(ds, pool):
    runs = {}
    for d in glob.glob(str(RESULTS_ROOT / "runs" / f"{ds}_{pool}_*")):
        f = os.path.join(d, "metrics.jsonl")
        fin = os.path.join(d, "final.json")
        if not (os.path.exists(f) and os.path.exists(fin)):
            continue
        rows = [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()]
        if len(rows) < 40:
            continue
        parts = os.path.basename(d).split("_")
        idx, seed = int(parts[2]), int(parts[3][1:])
        runs.setdefault(idx, {})[seed] = dict(
            loss=np.array([r["train_loss"] for r in rows], float),
            val_acc=np.array([r["val_acc"] for r in rows], float),
            final=json.load(open(fin, encoding="utf-8"))["final_test_acc"])
    return runs


def score(runs, idxs, t, mode):
    """Faithful to endpoints.rank_LTK_kpca: one ranking per seed, then averaged.

    The paper's ranker is evaluated per seed on individual runs; averaging the curves first
    and ranking once would be a different object, so we replicate the per-seed loop and
    aggregate the scores across seeds exactly as the pipeline does.

    an earlier round: the old `shape` mode removed each run's mean from the RAW loss curve.  Under a
    rank-one pool that is not a level removal at all: writing l_i(t) = c_t + u_i d_t, the
    raw-mean-removed curve is (c_t - m_i) + u_i d_t, and re-standardising its columns gives
    back z_i(t) up to sign -- the level comes straight back.  That is why the old shape-only
    row reproduced the full-kernel row (CIFAR-100 cross, control).  The representation the
    kernel actually sees is z, so the honest ablation removes the level THERE:
    z_i - mean_t z_i.  Both variants are now reported: `shape` is the old one (kept for the
    record) and `shape_z` is the level removed from the kernel's own input.
    """
    seeds = sorted({s for i in idxs for s in runs[i]})
    per_seed = []
    for seed in seeds:
        P = np.stack([runs[i][seed]["loss"] for i in idxs])
        if mode == "level":
            P = np.repeat(P.mean(1, keepdims=True), P.shape[1], axis=1)
        elif mode == "shape":
            P = P - P.mean(1, keepdims=True)
        if mode == "shape_z":
            from lpk import fixed_sigma, mean_sq_dist, standardize_paths
            Z = standardize_paths(P[:, :t])
            Z = Z - Z.mean(1, keepdims=True)
            # bandwidth from the same fixed window, on the shape representation itself
            w = min(10, Z.shape[1])
            Zw = Z[:, :w]
            iu = np.triu_indices(len(Zw), k=1)
            med = float(np.median(mean_sq_dist(Zw)[iu])) if len(iu[0]) else 1.0
            sig = float(np.sqrt(max(med, 1e-12)))
            K = np.exp(-mean_sq_dist(Z) / (2.0 * sig ** 2))
            sc = kpca_scores(K)
        else:
            sc = kpca_scores(lpk_kernel(P, t))
        va = np.array([runs[i][seed]["val_acc"][t - 1] for i in idxs])
        if np.std(sc) > 1e-12 and np.std(va) > 1e-12 and np.corrcoef(sc, va)[0, 1] < 0:
            sc = -sc
        per_seed.append(sc)
    return np.array(per_seed)          # [n_seeds, M]: one score vector per seed


def main():
    out = {}
    for ds, pool in discover():
        runs = load_pool(ds, pool)
        if not runs:
            continue
        idxs = sorted(runs)
        truth = np.array([np.mean([v["final"] for v in runs[i].values()]) for i in idxs])
        entry = {}
        for mode in ("level", "shape_raw", "shape_z", "full"):
            srs, taus = [], []
            for t in (10, 20, 40):
                S = score(runs, idxs, t, "shape" if mode == "shape_raw" else mode)
                # an earlier round: evaluate exactly as the main pipeline does — one pick per SEED,
                # regret averaged over seeds — instead of averaging the score vectors and
                # taking a single pick. Averaging scores is a different ranker (it is a
                # consensus ordering), and the old Table 1 mixed the two protocols.
                srs.append(float(np.mean([truth.max() - truth[int(np.argmax(s))] for s in S])))
                taus.append(float(np.mean([stats.kendalltau(s, truth)[0] for s in S])))
            entry[mode] = dict(sr_mean=round(float(np.mean(srs)), 5),
                               sr_by_t=[round(x, 5) for x in srs],
                               tau_mean=round(float(np.mean(taus)), 3))
            print(f"{ds}/{pool} {mode:5s}: SR {entry[mode]['sr_mean']:.5f} by t={entry[mode]['sr_by_t']} "
                  f"tau {entry[mode]['tau_mean']:+.3f}")
        out[f"{ds}/{pool}"] = entry
    (RESULTS_ROOT / "kernel_variants.json").write_text(json.dumps(out, indent=2),
                                                       encoding="utf-8")
    print("\nwrote results/kernel_variants.json")
    print("reading: full == level on every pool means the kernel is a level kernel; "
          "shape matching full would mean it is a trajectory kernel; shape at the random "
          "ranker's regret means trajectory shape carries no usable signal here.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
