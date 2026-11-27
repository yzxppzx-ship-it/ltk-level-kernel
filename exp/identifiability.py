"""Pool identifiability: can this pool's final ranking even be measured reliably?

Motivated by an earlier internal review (statistician F-05): if the ground-truth ordering is not
stable across independent measurements, then any Kendall tau or FCR computed against it
is dominated by truth noise, and the pool cannot test a ranking hypothesis at all.

Because per-sample test predictions are not stored for the current runs, we measure
identifiability with SEED split-half: split the seeds of a pool into two disjoint sets,
rank the configurations by mean final accuracy within each half, and correlate the two
rankings. Pools below the threshold are excluded from inference (pre-registered gate).
"""
import argparse
import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS_ROOT  # noqa: E402
from kendall_ref import kendall_b  # noqa: E402

RHO_MIN = 0.70          # pre-registered: below this the pool is not identifiable
MIN_GAP = 0.005         # 0.5 accuracy point


def load_accs(runs_root: Path):
    """-> {(dataset, pool): {idx: {seed: final_test_acc}}}"""
    from analyze import RUN_RE
    out = defaultdict(lambda: defaultdict(dict))
    for d in sorted(runs_root.iterdir()):
        if not d.is_dir():
            continue
        m = RUN_RE.match(d.name)
        if not m:
            continue
        fin = d / "final.json"
        if not fin.exists():
            continue
        with open(fin, encoding="utf-8") as f:
            final = json.load(f)
        tag = m.group("tag")
        pool = m["pool"] + (f"_{tag}" if tag else "")
        out[(m["ds"], pool)][int(m["idx"])][int(m["seed"])] = float(final["final_test_acc"])
    return out


def split_half_rho(per_idx, seeds):
    """Mean Kendall tau between rankings from two disjoint seed subsets."""
    idxs = sorted(per_idx)
    rhos = []
    for r in range(1, len(seeds)):
        for combo in itertools.combinations(seeds, r):
            a = list(combo)
            b = [s for s in seeds if s not in a]
            if not b:
                continue
            ra = [np.mean([per_idx[i][s] for s in a if s in per_idx[i]]) for i in idxs]
            rb = [np.mean([per_idx[i][s] for s in b if s in per_idx[i]]) for i in idxs]
            rhos.append(kendall_b(ra, rb))
    return float(np.mean(rhos)) if rhos else float("nan"), len(rhos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS_ROOT / "runs"))
    ap.add_argument("--out", default=str(RESULTS_ROOT / "identifiability.json"))
    ap.add_argument("--rho-min", type=float, default=RHO_MIN)
    ap.add_argument("--min-gap", type=float, default=MIN_GAP)
    args = ap.parse_args()

    data = load_accs(Path(args.runs))
    rows = []
    for (ds, pool), per_idx in sorted(data.items()):
        complete = {i: v for i, v in per_idx.items() if len(v) >= 2}
        if len(complete) < 4:
            continue
        seeds = sorted({s for v in complete.values() for s in v})
        rho, n_pairs = split_half_rho(complete, seeds)
        mean_acc = {i: float(np.mean(list(v.values()))) for i, v in complete.items()}
        vals = sorted(mean_acc.values(), reverse=True)
        gaps = [vals[k] - vals[k + 1] for k in range(len(vals) - 1)]
        med_gap = float(np.median(gaps))
        rows.append(dict(
            dataset=ds, pool=pool, n_configs=len(complete), n_seeds=len(seeds),
            seed_split_half_rho=round(rho, 4), n_pairs=n_pairs,
            top1_gap=round(gaps[0], 4), median_gap=round(med_gap, 4),
            min_gap=round(min(gaps), 4), acc_range=round(vals[0] - vals[-1], 4),
            identifiable=bool(np.isfinite(rho) and rho >= args.rho_min
                              and med_gap >= args.min_gap),
        ))

    if not rows:
        print("no pools with >=4 complete configs", file=sys.stderr)
        return 1
    out = Path(args.out)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dict(rho_min=args.rho_min, min_gap=args.min_gap, pools=rows), f, indent=2)
    print(json.dumps(rows, indent=2))
    print(f"\nwrote {out}")
    bad = [r for r in rows if not r["identifiable"]]
    if bad:
        print(f"NOT IDENTIFIABLE (excluded from inference): "
              f"{[r['pool'] for r in bad]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
