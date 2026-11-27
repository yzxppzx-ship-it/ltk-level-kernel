"""Diagnostic: does the pool actually contain early-vs-final crossovers?

Run while experiments are still going; it only reads finished runs. The point is to
detect a dead pool EARLY (internal review gate G6) instead of after 36 runs.
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import RUN_RE  # noqa: E402
from common import RESULTS_ROOT  # noqa: E402


def main():
    runs_root = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_ROOT / "runs"
    recs = {}
    for d in sorted(runs_root.iterdir()):
        if not d.is_dir():
            continue
        m = RUN_RE.match(d.name)
        fin, met = d / "final.json", d / "metrics.jsonl"
        if not (m and fin.exists() and met.exists()):
            continue
        with open(fin, encoding="utf-8") as f:
            final = json.load(f)
        rows = [json.loads(x) for x in open(met, encoding="utf-8") if x.strip()]
        tag = m.group("tag")
        pool = m["pool"] + (f"_{tag}" if tag else "")
        recs.setdefault((m["ds"], pool), {}).setdefault(int(m["idx"]), {})[int(m["seed"])] = dict(
            final_acc=final["final_test_acc"],
            val_acc=np.array([r["val_acc"] for r in rows]),
            train_loss=np.array([r["train_loss"] for r in rows]),
        )

    for (ds, pool), per_idx in sorted(recs.items()):
        complete = {i: v for i, v in per_idx.items() if len(v) >= 1}
        if not complete:
            continue
        idxs = sorted(complete)
        print(f"\n=== {ds}/{pool}: {len(idxs)} configs, "
              f"seeds per config {[len(complete[i]) for i in idxs]}")
        print(f"{'cfg':>3} {'n':>2} {'acc':>7} {'final':>7} {'ep10':>7} "
              f"{'ep1':>7} {'d_eff':>6}")
        for i in idxs:
            vs = complete[i]
            acc = float(np.mean([v["final_acc"] for v in vs.values()]))
            fa = float(np.mean([v["val_acc"][-1] for v in vs.values()]))
            e10 = float(np.mean([v["val_acc"][min(9, len(v["val_acc"]) - 1)]
                                 for v in vs.values()]))
            e1 = float(np.mean([v["val_acc"][0] for v in vs.values()]))
            print(f"{i:>3} {len(vs):>2} {acc:>7.4f} {fa:>7.4f} {e10:>7.4f} {e1:>7.4f}")

        # crossover check on every pair with complete final accuracies
        if len(idxs) >= 2:
            pairs = 0
            cross = 0
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    ia, ib = idxs[a], idxs[b]
                    ya = np.mean([v["final_acc"] for v in complete[ia].values()])
                    yb = np.mean([v["final_acc"] for v in complete[ib].values()])
                    ea = np.mean([v["val_acc"][min(9, len(v["val_acc"]) - 1)]
                                  for v in complete[ia].values()])
                    eb = np.mean([v["val_acc"][min(9, len(v["val_acc"]) - 1)]
                                  for v in complete[ib].values()])
                    pairs += 1
                    if (ya > yb) != (ea > eb):
                        cross += 1
            print(f"crossover at t=10: {cross}/{pairs} pairs inverted "
                  f"(rho_cross={cross/max(1,pairs):.2f})")
            if cross == 0:
                print("WARNING: no inversion yet -- pool may be dead (gate G6). "
                      "Check whether marathoner configs have finished.")


if __name__ == "__main__":
    main()
