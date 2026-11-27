"""Does the trajectory-kernel ranking carry information beyond the free baseline?

Mechanism analysis for the negative result (internal review-driven): if the kernel ordering is
mostly a noisy copy of the validation-accuracy ordering, then its failure to improve on
the baseline is explained rather than merely observed.

Reported per (dataset, pool, checkpoint):
  tau(LTK, B0)      agreement between the kernel ordering and the free validation ordering
  tau(LTK, final)   reliability of the kernel ordering
  tau(B0,  final)   reliability of the free ordering
  partial           tau(LTK, final) controlling for tau(B0, final) via the standard
                    partial-correlation formula on ranks (a rough read of incremental
                    rank information; reported as descriptive only)

Everything is CPU-only and reads the same per-run artifacts as exp/endpoints.py.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS_ROOT  # noqa: E402
from endpoints import (collect, rank_B0_valacc, rank_EXTRAP,  # noqa: E402
                       rank_LTK_kpca)
from kendall_ref import kendall_b  # noqa: E402


def partial_corr(x, y, z):
    """Partial correlation of rank vectors x,y controlling for z."""
    def resid(a, b):
        A = np.column_stack([np.ones_like(b), b])
        return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
    ex, ey = resid(x, z), resid(y, z)
    if np.std(ex) < 1e-12 or np.std(ey) < 1e-12:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS_ROOT / "runs"))
    ap.add_argument("--min-t", type=int, default=10)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--min-configs", type=int, default=6)
    args = ap.parse_args()

    data = collect(Path(args.runs))
    if not data:
        print("no runs", file=sys.stderr)
        return 1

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
        for t in range(args.min_t, T + 1, args.stride):
            lt_b0, lt_y, b0_y, inc = [], [], [], []
            for s in seeds:
                pi = per_seed[s]
                lt = rank_LTK_kpca(pi, idxs, t)
                b0 = rank_B0_valacc(pi, idxs, t)
                lt_b0.append(kendall_b(lt, b0))
                lt_y.append(kendall_b(lt, y))
                b0_y.append(kendall_b(b0, y))
                inc.append(partial_corr(lt, y, b0))
            rows.append(dict(dataset=ds, pool=pool, t=t, n_seeds=len(seeds),
                             n_configs=len(idxs),
                             tau_ltk_b0=round(float(np.nanmean(lt_b0)), 4),
                             tau_ltk_final=round(float(np.nanmean(lt_y)), 4),
                             tau_b0_final=round(float(np.nanmean(b0_y)), 4),
                             partial_ltk_final_given_b0=round(float(np.nanmean(inc)), 4)))

    if not rows:
        print("no usable groups", file=sys.stderr)
        return 1
    out = RESULTS_ROOT / "agreement.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")

    by = defaultdict(list)
    for r in rows:
        by[(r["dataset"], r["pool"])].append(r)
    summary = {}
    for k, rs in by.items():
        summary["/".join(k)] = dict(
            mean_tau_ltk_b0=round(float(np.mean([r["tau_ltk_b0"] for r in rs])), 4),
            mean_tau_ltk_final=round(float(np.mean([r["tau_ltk_final"] for r in rs])), 4),
            mean_tau_b0_final=round(float(np.mean([r["tau_b0_final"] for r in rs])), 4),
            mean_partial=round(float(np.nanmean(
                [r["partial_ltk_final_given_b0"] for r in rs])), 4))
    with open(RESULTS_ROOT / "agreement_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("\nreading: if tau_ltk_b0 is high and mean_partial is near zero, the kernel "
          "ordering is largely a noisy copy of the free ranking and carries no "
          "incremental rank information.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
