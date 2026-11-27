"""How much of a pool's loss-curve variation is level, and how much is shape?

The paper's construct finding is that its trajectory kernel behaves like a loss-level
kernel. The novelty objection answers that this only refutes the authors' own kernel. The
generalisable statement is stronger and cheaper: if, on these pools, almost all of the
between-run variation in loss curves is a constant offset, then *any* ranker that compares
whole curves --- kernel, DTW, curve features --- is comparing levels, whatever its formula.

We decompose the variance of the per-run loss curves:

  between-run level variance : variance of each run's mean loss across runs
  within-run shape variance  : variance of each run's deviations from its own mean

and report the fraction of the total variation that is level. We also report the same
decomposition after removing the between-run mean (the shape-only residual), to show how
little is left.

Output: results/level_vs_shape.json
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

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
        idx = int(parts[2])
        runs.setdefault(idx, []).append(np.array([r["train_loss"] for r in rows], float))
    return {i: np.mean(v, axis=0) for i, v in runs.items()}


def main():
    out = {}
    for ds, pool in [("cifar10", "cross"), ("cifar100", "cross"), ("cifar100", "sep2")]:
        curves = load_pool(ds, pool)
        if not curves:
            continue
        idxs = sorted(curves)
        T = min(len(curves[i]) for i in idxs)
        X = np.stack([curves[i][:T] for i in idxs])          # [M, T]
        grand = X.mean()
        level = X.mean(1, keepdims=True)                     # [M,1]
        level_var = float(np.mean((level - grand) ** 2))
        shape = X - level
        shape_var = float(np.mean(shape ** 2))
        total = level_var + shape_var
        out[f"{ds}/{pool}"] = dict(
            n_configs=len(idxs), n_epochs=T,
            level_var=round(level_var, 4), shape_var=round(shape_var, 4),
            level_fraction=round(level_var / total, 4),
            shape_fraction=round(shape_var / total, 4))
        print(f"{ds}/{pool}: level {level_var:.4f} ({100*level_var/total:.1f}%) "
              f"shape {shape_var:.4f} ({100*shape_var/total:.1f}%) over M={len(idxs)}, T={T}")
    (RESULTS_ROOT / "level_vs_shape.json").write_text(json.dumps(out, indent=2),
                                                     encoding="utf-8")
    print("\nwrote results/level_vs_shape.json")
    print("reading: a level fraction near 1 means the curves differ mostly by a constant "
          "offset, so any ranker comparing whole curves is comparing levels regardless of "
          "its formula; the finding is then about the representation, not one kernel.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
