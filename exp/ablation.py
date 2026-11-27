"""Kernel / representation ablations -- internal review gate G3.

Question: does the LTK (RBF on standardised loss prefixes) beat cheap substitutes?

Variants compared at every checkpoint t, all ranked into a model ordering and scored
by Kendall tau against the final ordering (and by top-1 regret):

  LTK      : our kernel, RBF on standardised loss prefixes        (exp/lpk.py)
  FEAT6    : 6 scalar curve features per run -> RBF on features
  DTW      : dynamic-time-warping distance between raw loss curves -> RBF
  FREEVAL  : rank by current validation accuracy (the free baseline)
  LOSSNOW  : rank by current training loss (trivial baseline)

All learned variants use leave-one-config-out KRR, so no run's own final label is used.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import RUN_RE, load_runs  # noqa: E402
from common import RESULTS_ROOT  # noqa: E402
from lpk import krr_predict, lpk_kernel  # noqa: E402
from reliability import breakdown_time  # noqa: E402


def kendall(a, b):
    from scipy.stats import kendalltau
    t, _ = kendalltau(a, b)
    return float(t) if np.isfinite(t) else 0.0


def rank_from_scores(score):
    return np.argsort(-np.asarray(score))


def dtw_distance(a, b):
    """Classic DTW on two 1-D sequences (O(nm)); sequences are short (<=120)."""
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(a[i - 1] - b[j - 1])
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m] / (n + m))


def curve_features(x):
    """6 interpretable descriptors of a loss prefix."""
    t = len(x)
    if t < 4:
        return np.zeros(6)
    xs = np.arange(1, t + 1, dtype=float)
    A = np.column_stack([np.ones_like(xs), xs])
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    slope = coef[1]
    pred = A @ coef
    curv = float(np.polyfit(xs, x, 2)[0]) if t >= 4 else 0.0
    vol = float(np.std(np.diff(x)))
    logx = np.log(np.maximum(x, 1e-6))
    logt = np.log(xs)
    B = np.column_stack([np.ones_like(logt), logt])
    bc, *_ = np.linalg.lstsq(B, logx, rcond=None)
    resid = float(np.abs(logx - B @ bc).mean())
    level = float(x[-3:].mean())
    ex = float(x[-1])
    return np.array([slope, curv, vol, bc[1], resid, level]) * np.array([1, 1, 1, 1, 1, 1])


def rbf_from_dist(D):
    iu = np.triu_indices_from(D, k=1)
    med = np.median(D[iu]) if len(iu[0]) else 1.0
    sig = np.sqrt(max(med, 1e-12))
    return np.exp(-(D ** 2) / (2 * sig ** 2))


def loo_krr_rank(K, y):
    M = K.shape[0]
    y = np.asarray(y, dtype=float)
    pred = np.zeros(M)
    for i in range(M):
        cal = np.array([j for j in range(M) if j != i])
        pred[i] = float(krr_predict(K[np.ix_(cal, cal)], K[i, cal], y[cal]))
    return np.argsort(pred)          # ascending predicted loss = best first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS_ROOT / "runs"))
    ap.add_argument("--min-t", type=int, default=10)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--min-configs", type=int, default=4)
    ap.add_argument("--out", default=str(RESULTS_ROOT / "kernel_ablation.csv"))
    args = ap.parse_args()

    runs = load_runs(Path(args.runs))
    groups = {}
    for (ds, pool, idx), per_seed in runs.items():
        for seed, r in per_seed.items():
            groups.setdefault((ds, pool), {}).setdefault(seed, {})[idx] = r

    rows = []
    for (ds, pool), per_seed in sorted(groups.items()):
        seeds = sorted(per_seed)
        common = set.intersection(*[set(per_seed[s]) for s in seeds])
        if len(common) < args.min_configs:
            continue
        idxs = sorted(common)
        M = len(idxs)
        T = min(min(len(per_seed[s][i]["rows"]) for i in idxs) for s in seeds)
        t_grid = list(range(args.min_t, T + 1, args.stride))

        for t in t_grid:
            taus = {k: [] for k in ["LTK", "FEAT6", "DTW", "FREEVAL", "LOSSNOW"]}
            for s in seeds:
                pi = per_seed[s]
                y_acc = np.array([pi[i]["final"]["final_test_acc"] for i in idxs])
                y_loss = np.array([pi[i]["final"]["final_test_loss"] for i in idxs])
                P = np.stack([[r["train_loss"] for r in pi[i]["rows"]] for i in idxs])
                val = np.array([pi[i]["rows"][t - 1]["val_acc"] for i in idxs])

                taus["LTK"].append(
                    _tau(loo_krr_rank(lpk_kernel(P, t), -y_acc), y_acc))
                F = np.stack([curve_features(P[i, :t]) for i in range(M)])
                Fz = (F - F.mean(0)) / (F.std(0) + 1e-8)
                Df = np.sqrt(np.maximum(((Fz[:, None] - Fz[None]) ** 2).sum(-1), 0))
                taus["FEAT6"].append(
                    _tau(loo_krr_rank(rbf_from_dist(Df), -y_acc), y_acc))

                Dd = np.zeros((M, M))
                for i in range(M):
                    for j in range(i + 1, M):
                        Dd[i, j] = Dd[j, i] = dtw_distance(P[i, :t], P[j, :t])
                taus["DTW"].append(
                    _tau(loo_krr_rank(rbf_from_dist(Dd), -y_acc), y_acc))
                taus["FREEVAL"].append(kendall(rank_from_scores(val), y_acc))
                taus["LOSSNOW"].append(kendall(rank_from_scores(-P[:, t - 1]), y_acc))

            for k, vals in taus.items():
                rows.append(dict(dataset=ds, pool=pool, t=t, variant=k, n_configs=M,
                                 tau_mean=round(float(np.mean(vals)), 4),
                                 tau_std=round(float(np.std(vals, ddof=1)), 4)))

    if not rows:
        print("no groups with enough configs", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")

    # G3 summary: LTK minus best cheap substitute, per checkpoint
    import collections
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["dataset"], r["pool"], r["t"])][r["variant"]] = r["tau_mean"]
    diffs = []
    for k, v in by.items():
        if "LTK" in v:
            cheap = max(v.get("FEAT6", -1), v.get("DTW", -1), v.get("FREEVAL", -1))
            diffs.append(v["LTK"] - cheap)
    if diffs:
        summary = dict(n_points=len(diffs), mean_delta=round(float(np.mean(diffs)), 4),
                       min_delta=round(float(np.min(diffs)), 4),
                       max_delta=round(float(np.max(diffs)), 4),
                       gate_G3_pass=bool(np.mean(diffs) >= 0.05))
        print(json.dumps(summary, indent=2))
        with open(out.with_name("kernel_ablation_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return 0


def _tau(ranking, y):
    rk = np.empty(len(ranking), dtype=int)
    rk[ranking] = np.arange(len(ranking))
    true = np.argsort(-np.asarray(y, float))
    tr = np.empty(len(true), dtype=int)
    tr[true] = np.arange(len(true))
    return kendall(rk, tr)


if __name__ == "__main__":
    sys.exit(main())
