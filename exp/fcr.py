"""Free baselines and the false-confidence rate (FCR).

an earlier internal review fixes:
  * `--alpha` now actually controls the McNemar threshold (was hard-coded 1.96) [R1-02];
  * `min_t` default 10, matching the protocol [R1-12];
  * FCR is reported with a Wilson interval, and pooled with a cluster bootstrap over
    POOLS (not over checkpoints, which would be pseudo-replication) [R1-02];
  * B0+ is actually implemented: six cheap scalars -> logistic regression, evaluated
    leave-one-pool-out, so the pre-registered gate G1 can be computed [R1-02].
  * the paired McNemar test requires IDENTICAL validation samples across runs; this is
    guaranteed by data.SPLIT_SEED (fixed), not by the run seed [repro F1].
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import RUN_RE, load_runs  # noqa: E402
from common import RESULTS_ROOT  # noqa: E402
from kendall_ref import kendall_b  # noqa: E402  (thin wrapper, kept separate)


def zcrit(alpha):
    from scipy.stats import norm
    return float(norm.ppf(1 - alpha / 2))


def mcnemar_z(a: np.ndarray, b: np.ndarray) -> float:
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    return float((n01 - n10) / np.sqrt(n01 + n10 + 1e-12))


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def load_correct(run_dir: Path):
    p = run_dir / "val_correct.npy"
    return np.load(p) if p.exists() else None


def collect(runs_root: Path):
    out = defaultdict(lambda: defaultdict(dict))
    for d in sorted(runs_root.iterdir()):
        if not d.is_dir():
            continue
        m = RUN_RE.match(d.name)
        if not m:
            continue
        corr = load_correct(d)
        fin = d / "final.json"
        met = d / "metrics.jsonl"
        if corr is None or not fin.exists() or not met.exists():
            continue
        with open(fin, encoding="utf-8") as f:
            final = json.load(f)
        rows = [json.loads(line) for line in open(met, encoding="utf-8") if line.strip()]
        if len(rows) != corr.shape[0]:
            continue
        tag = m.group("tag")
        pool = m["pool"] + (f"_tag" if False else (f"_{tag}" if tag else ""))
        out[(m["ds"], pool)][int(m["seed"])][int(m["idx"])] = dict(
            correct=corr,
            final_acc=final["final_test_acc"],
            val_acc=np.array([r["val_acc"] for r in rows]),
            train_loss=np.array([r["train_loss"] for r in rows]),
            deff=np.array([r["deff"] for r in rows]),
        )
    return out


def retro_consistency(pi, idxs, t, w=3):
    t0 = max(1, t - w)
    a = [pi[i]["val_acc"][t - 1] for i in idxs]
    b = [pi[i]["val_acc"][t0 - 1] for i in idxs]
    return kendall_b(a, b)


def boot_stability(pi, idxs, t, B=100, seed=0):
    rng = np.random.default_rng(seed)
    accs = np.array([pi[i]["val_acc"][t - 1] for i in idxs])
    # an earlier round: the resampling sd was the literal 1/sqrt(5000), which is 2.5x the binomial
    # sd of an accuracy near 0.8 on 5000 images (sqrt(p(1-p)/n)). Use the actual val-set
    # size and each configuration's own accuracy. This only feeds the B0+ feature table.
    n_val = int(next(iter(pi.values()))["correct"].shape[1])
    p = np.clip(accs, 1e-6, 1 - 1e-6)
    sd = np.sqrt(p * (1 - p) / n_val)
    taus = []
    for _ in range(B):
        noisy = accs + rng.normal(0, 1.0, size=len(idxs)) * sd
        taus.append(kendall_b(accs, noisy))
    return float(np.std(taus))


def acc_slope(pi, idxs, t, w=3):
    t0 = max(1, t - w)
    s = []
    for i in idxs:
        s.append((pi[i]["val_acc"][t - 1] - pi[i]["val_acc"][t0 - 1]) / max(1, t - t0))
    return float(np.mean(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS_ROOT / "runs"))
    ap.add_argument("--min-t", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--min-configs", type=int, default=4)
    args = ap.parse_args()
    zc = zcrit(args.alpha)

    data = collect(Path(args.runs))
    if not data:
        print("no runs with val_correct.npy found", file=sys.stderr)
        return 1

    rows, b0_rows = [], []
    for (ds, pool), per_seed in sorted(data.items()):
        seeds = sorted(per_seed)
        common = set.intersection(*[set(per_seed[s]) for s in seeds])
        if len(common) < args.min_configs:
            print(f"skip {ds}/{pool}: only {len(common)} configs complete")
            continue
        idxs = sorted(common)
        M = len(idxs)
        T = min(min(len(per_seed[s][i]["val_acc"]) for i in idxs) for s in seeds)

        for t in range(args.min_t, T + 1):
            conf = wrong = 0
            flips = 0
            taus = []
            for s in seeds:
                pi = per_seed[s]
                va = np.array([pi[i]["val_acc"][t - 1] for i in idxs])
                rank = np.argsort(-va, kind="stable")
                y = np.array([pi[i]["final_acc"] for i in idxs])
                final_best = int(np.argmax(y))
                if rank[0] != final_best:
                    flips += 1
                taus.append(kendall_b(-va, y))
                z = mcnemar_z(pi[rank[0]]["correct"][t - 1], pi[rank[1]]["correct"][t - 1])
                if abs(z) > zc:
                    conf += 1
                    if rank[0] != final_best:
                        wrong += 1
                # B0+ features, one row per (pool, seed, t)
                b0_rows.append(dict(
                    dataset=ds, pool=pool, seed=s, t=t,
                    acc_top1=float(va[rank[0]]), margin_z=float(z),
                    retro=retro_consistency(pi, idxs, t),
                    boot_sd=boot_stability(pi, idxs, t),
                    slope=acc_slope(pi, idxs, t),
                    label_flip=int(rank[0] != final_best),
                ))
            lo, hi = wilson(wrong, conf)
            rows.append(dict(dataset=ds, pool=pool, t=t, n_configs=M, n_seeds=len(seeds),
                             n_confident=conf, n_wrong=wrong,
                             fcr=round(wrong / conf, 4) if conf else "",
                             fcr_lo=round(lo, 4) if conf else "",
                             fcr_hi=round(hi, 4) if conf else "",
                             flip_rate=round(flips / len(seeds), 4),
                             tau_free_mean=round(float(np.mean(taus)), 4),
                             tau_free_std=round(float(np.std(taus, ddof=1)), 4)))

    def write(path, rs):
        if not rs:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0].keys()))
            w.writeheader()
            w.writerows(rs)
        print(f"wrote {path} ({len(rs)} rows)")

    write(RESULTS_ROOT / "fcr.csv", rows)
    write(RESULTS_ROOT / "b0_features.csv", b0_rows)

    # ---- pooled FCR with cluster bootstrap over pools ----
    by_pool = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["n_confident"]:
            by_pool[(r["dataset"], r["pool"])][0] += r["n_wrong"]
            by_pool[(r["dataset"], r["pool"])][1] += r["n_confident"]
    tot_c = sum(v[1] for v in by_pool.values())
    tot_w = sum(v[0] for v in by_pool.values())
    summary = dict(n_pools=len(by_pool), n_confident=tot_c, n_wrong=tot_w,
                   fcr_pooled=round(tot_w / tot_c, 4) if tot_c else None,
                   alpha=args.alpha, horizon=args.horizon, min_t=args.min_t)
    if len(by_pool) >= 2:
        rng = np.random.default_rng(0)
        keys = list(by_pool)
        boots = []
        for _ in range(1000):
            pick = rng.choice(len(keys), size=len(keys), replace=True)
            c = sum(by_pool[keys[i]][1] for i in pick)
            w_ = sum(by_pool[keys[i]][0] for i in pick)
            if c:
                boots.append(w_ / c)
        if boots:
            summary["fcr_ci95"] = [round(float(np.quantile(boots, 0.025)), 4),
                                   round(float(np.quantile(boots, 0.975)), 4)]
    with open(RESULTS_ROOT / "fcr_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    # ---- B0+ : six cheap scalars -> logistic regression, leave-one-pool-out ----
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    b0 = pd.DataFrame(b0_rows)
    if not b0.empty and b0["label_flip"].nunique() > 1:
        feats = ["acc_top1", "margin_z", "retro", "boot_sd", "t", "slope"]
        b0["pool_key"] = b0["dataset"] + "/" + b0["pool"]
        aucs = []
        for g in sorted(b0["pool_key"].unique()):
            tr = b0[b0["pool_key"] != g]
            te = b0[b0["pool_key"] == g]
            if tr["label_flip"].nunique() < 2 or te["label_flip"].nunique() < 2:
                continue
            sc = StandardScaler().fit(tr[feats].values)
            clf = LogisticRegression(max_iter=2000, class_weight="balanced")
            clf.fit(sc.transform(tr[feats].values), tr["label_flip"].values)
            p = clf.predict_proba(sc.transform(te[feats].values))[:, 1]
            aucs.append(float(roc_auc_score(te["label_flip"].values, p)))
        b0_summary = dict(n_rows=len(b0), n_pools=int(b0["pool_key"].nunique()),
                          folds=sorted(b0["pool_key"].unique()),
                          auc_mean=round(float(np.mean(aucs)), 4) if aucs else None,
                          auc_std=round(float(np.std(aucs, ddof=1)), 4) if len(aucs) > 1 else 0.0,
                          positive_rate=round(float(b0["label_flip"].mean()), 4))
        with open(RESULTS_ROOT / "b0plus.json", "w", encoding="utf-8") as f:
            json.dump(b0_summary, f, indent=2)
        print("B0+:", json.dumps(b0_summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
