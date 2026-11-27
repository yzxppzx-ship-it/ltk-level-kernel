"""Pool saturation: is "the free baseline already pays the price" a finding or a tautology?

The an earlier round methods review makes a sharp point that the paper must answer: if the loss
ordering of a pool is fixed from the first few epochs, then any ranker that reads the loss
will appear near-perfect, and "the free baseline is already at the ceiling" says nothing
about the ranker. This script measures that directly.

For every pool it reports:
  S1  Kendall tau between mean training loss and final accuracy across configurations
      (a ranker that only knows the loss level would attain this).
  S2  stability of the loss ordering: Kendall tau between the ordering at epoch 5 and at
      the final epoch, across configurations.
  S3  whether the pool is *saturated*: the free baseline's regret is already at its
      floor, so a ranker comparison has no headroom.
  S4  the free baseline's regret against the MDE that the same analysis reports -- if the
      regret is smaller than the detectable difference, no ranker can be distinguished.

Output: results/pool_saturation.json
"""
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS_ROOT  # noqa: E402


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
            train_loss=np.array([r["train_loss"] for r in rows], float),
            final=json.load(open(fin, encoding="utf-8"))["final_test_acc"])
    return runs


def main():
    ident = json.loads((RESULTS_ROOT / "identifiability.json").read_text(encoding="utf-8"))
    med = {(r["dataset"], r["pool"]): r for r in ident.get("pools", [])}
    sc = json.loads((RESULTS_ROOT / "stats_corrected.json").read_text(encoding="utf-8"))
    mde = sc.get("seed_paired_identifiability", {})
    aurc = {}
    import csv
    for r in csv.DictReader(open(RESULTS_ROOT / "aurc.csv", encoding="utf-8")):
        if r["ranker"] == "B0_valacc" and r["t"] == "10":
            aurc[(r["dataset"], r["pool"])] = float(r["sr_top1"])

    out = {}
    for (ds, pool) in med:
        runs = load_pool(ds, pool)
        if not runs:
            continue
        idxs = sorted(runs)
        T = min(min(len(v["train_loss"]) for v in runs[i].values()) for i in idxs)
        level = {i: float(np.mean([np.mean(v["train_loss"][:T]) for v in runs[i].values()]))
                 for i in idxs}
        fin = {i: float(np.mean([v["final"] for v in runs[i].values()])) for i in idxs}
        early = {i: float(np.mean([v["train_loss"][4] for v in runs[i].values()]))
                 for i in idxs}
        x = [level[i] for i in idxs]; y = [fin[i] for i in idxs]
        e = [early[i] for i in idxs]
        s1 = float(stats.kendalltau(x, y)[0])
        s2 = float(stats.kendalltau(e, x)[0])
        key = f"{ds}/{pool}"
        regret = aurc.get((ds, pool))
        m = mde.get(key, {})
        out[key] = dict(
            n_configs=len(idxs),
            tau_level_vs_final=round(s1, 3),
            tau_early_vs_full_loss_order=round(s2, 3),
            b0_regret_at_10=regret,
            paired_mde=m.get("mde_80"),
            regret_below_mde=bool(regret is not None and m.get("mde_80")
                                  and regret < m["mde_80"]),
            saturated=bool(regret is not None and regret < 1e-6),
        )
        print(f"{key}: M={len(idxs)} tau(level,final)={s1:+.3f} "
              f"tau(epoch5,full-loss-order)={s2:+.3f} "
              f"B0 regret@10={regret} MDE={m.get('mde_80')} "
              f"regret<MDE={out[key]['regret_below_mde']} saturated={out[key]['saturated']}")

    (RESULTS_ROOT / "pool_saturation.json").write_text(json.dumps(out, indent=2),
                                                       encoding="utf-8")
    print("\nwrote results/pool_saturation.json")
    print("reading: tau_level_vs_final near -1 means the loss level already fixes the "
          "final ordering, so a loss-reading ranker is perfect by construction and "
          "'the free baseline is at the ceiling' is a property of the pool. "
          "regret_below_mde means the ranker comparison is below the analysis's own "
          "resolution.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
