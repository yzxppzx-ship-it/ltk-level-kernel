"""Within-cluster model selection: is the free baseline's near-zero regret trivial?

A pool whose configurations fall into well-separated accuracy clusters lets any ranker
score almost zero simple regret by picking *some* configuration from the top cluster.
That would make "the free baseline already pays the price" an artefact of the pool's
cluster structure rather than a statement about ranking quality.

This script restricts the problem to the top cluster (configurations within a margin of
the best) and asks the harder question: does the ranker pick the *winner inside the
cluster*? A ranker that is perfect only at cluster level will show large within-cluster
regret, which is the honest reading of the pool.

Output: results/top_cluster.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS_ROOT  # noqa: E402
from endpoints import collect, rank_B0_valacc, rank_EXTRAP, rank_LTK_kpca  # noqa: E402

MARGIN = 0.02   # 2 accuracy points defines the top cluster


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS_ROOT / "runs"))
    ap.add_argument("--min-t", type=int, default=10)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--min-configs", type=int, default=6)
    ap.add_argument("--margin", type=float, default=MARGIN)
    args = ap.parse_args()

    data = collect(Path(args.runs))
    rows = []
    for (ds, pool), per_seed in sorted(data.items()):
        seeds = sorted(per_seed)
        common = set.intersection(*[set(per_seed[s]) for s in seeds])
        if len(common) < args.min_configs:
            continue
        idxs = sorted(common)
        T = min(min(len(per_seed[s][i]["val_acc"]) for i in idxs) for s in seeds)
        y = np.array([float(np.mean([per_seed[s][i]["final_acc"] for s in seeds]))
                      for i in idxs])
        best = y.max()
        cluster = [k for k in range(len(idxs)) if y[k] >= best - args.margin]
        if len(cluster) < 2:
            print(f"{ds}/{pool}: top cluster has {len(cluster)} config(s); "
                  f"no within-cluster question")
            continue
        c_best = max(y[k] for k in cluster)
        print(f"\n=== {ds}/{pool}: {len(cluster)} of {len(idxs)} configs in top cluster "
              f"(within {args.margin:.2f}), cluster gap {c_best - min(y[k] for k in cluster):.4f}")
        for t in range(args.min_t, T + 1, args.stride):
            vals = defaultdict(list)
            for s in seeds:
                pi = per_seed[s]
                scores = {"B0_valacc": rank_B0_valacc(pi, idxs, t),
                          "LTK_kpca": rank_LTK_kpca(pi, idxs, t),
                          "EXTRAP": rank_EXTRAP(pi, idxs, t)}
                for name, sc in scores.items():
                    order = np.argsort(-np.asarray(sc, float), kind="stable")
                    pick = next((int(o) for o in order if o in cluster), None)
                    if pick is None:
                        continue
                    vals[name].append(c_best - y[pick])
            rows.append(dict(dataset=ds, pool=pool, t=t, cluster_size=len(cluster),
                             **{f"regret_{k}": round(float(np.mean(v)), 5)
                                for k, v in vals.items()}))
        # summary over checkpoints
        sub = [r for r in rows if r["dataset"] == ds and r["pool"] == pool]
        for k in ("B0_valacc", "LTK_kpca", "EXTRAP"):
            m = float(np.mean([r[f"regret_{k}"] for r in sub if f"regret_{k}" in r]))
            print(f"    {k:10s} mean within-cluster regret: {m:.5f}")

    if not rows:
        print("no pools with a non-trivial top cluster", file=sys.stderr)
        return 1
    out = RESULTS_ROOT / "top_cluster.json"
    out.write_text(json.dumps(dict(margin=args.margin, rows=rows), indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    print("reading: if within-cluster regret is large while overall simple regret is near "
          "zero, the free baseline is only getting the cluster right, and the hard "
          "question (which configuration wins inside the cluster) remains open.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
