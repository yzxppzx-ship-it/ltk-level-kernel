"""Is the trajectory kernel measuring trajectory shape, or just loss level?

DEPRECATED (an earlier round code audit). This module is not on the live path and writes no
artifact the paper reads. It computes the level-vs-distance correlation on *val_loss*,
whereas the kernel's actual input is *train_loss*; that mismatch was fixed in
stats_corrected.agreement_and_spectral (key `kernel_proxy_trainloss`, which is the version
the manuscript cites). Kept only as the historical implementation -- do not cite it.

The an earlier domain objection claims the pool-standardised loss-trajectory kernel (LTK) is a
loss-level kernel in disguise. This is testable from the artifacts, so we test it:

  1. Reconstruct each run's pool-standardised loss curve and compute the pairwise LTK-like
     distance matrix.
  2. Correlate those distances with the simple difference in each run's mean loss level.
     A high R^2 means the kernel separates runs by level, not by shape.
  3. Correlate mean loss level with log learning rate (the dominant hyperparameter axis).
  4. Build a *level-only* kernel (each run represented by a single number, its mean level)
     and ask whether it picks the same top-1 configuration as the full kernel.

Output: results/kernel_proxy.json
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


def load_pool(ds, pool):
    runs = {}
    for d in glob.glob(str(RESULTS_ROOT / "runs" / f"{ds}_{pool}_*")):
        f = os.path.join(d, "metrics.jsonl")
        if not os.path.exists(f):
            continue
        rows = [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()]
        if len(rows) < 40:
            continue
        parts = os.path.basename(d).split("_")
        idx, seed = int(parts[2]), int(parts[3][1:])
        runs.setdefault(idx, {})[seed] = rows
    return runs


def main():
    out = {}
    for ds, pool in [("cifar10", "cross"), ("cifar100", "cross")]:
        runs = load_pool(ds, pool)
        idxs = sorted(runs)
        T = min(min(len(v) for v in runs[i].values()) for i in idxs)
        level = {i: float(np.mean([np.mean([r["val_loss"] for r in runs[i][s][:T]])
                                   for s in runs[i]])) for i in idxs}
        lv = np.array([level[i] for i in idxs])
        curves = np.array([[np.mean([runs[i][s][t]["val_loss"] for s in runs[i]])
                            for t in range(T)] for i in idxs])
        z = (curves - curves.mean(0)) / (curves.std(0) + 1e-12)
        D = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=2)
        Dl = np.abs(lv[:, None] - lv[None, :])
        iu = np.triu_indices(len(idxs), k=1)
        r_level = float(stats.pearsonr(D[iu], Dl[iu])[0])
        lrs = np.array([runs[i][sorted(runs[i])[0]][0]["lr"] for i in idxs])
        r_lr = float(stats.pearsonr(np.log10(lrs), lv)[0])
        truth = np.array([np.mean([runs[i][s][-1]["val_acc"] for s in runs[i]]) for i in idxs])
        # level-only ranker: lower mean loss is better
        pick_level = int(np.argsort(lv)[0])
        pick_full = int(np.argmax([-np.sum(D[k]) for k in range(len(idxs))]))  # most central
        out[f"{ds}/{pool}"] = dict(
            n_configs=len(idxs), n_epochs=T,
            r_distance_vs_level=round(r_level, 4),
            r2_distance_explained_by_level=round(r_level ** 2, 4),
            r_loglr_vs_level=round(r_lr, 4),
            level_only_top1=pick_level, truth_top1=int(np.argmax(truth)),
            level_only_top1_regret=round(float(truth.max() - truth[pick_level]), 6),
            truth_top1_acc=round(float(truth.max()), 4),
        )
        print(ds, pool, out[f"{ds}/{pool}"])
    (RESULTS_ROOT / "kernel_proxy.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote results/kernel_proxy.json")
    print("reading: R^2 near 1 means the trajectory distance is essentially the difference in "
          "mean loss level, i.e. the kernel is a level kernel; if the level-only ranker picks "
          "the same configuration, no trajectory shape information is being used.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
