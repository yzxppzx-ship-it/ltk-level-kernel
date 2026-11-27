"""an earlier round: does the finding survive architecture heterogeneity and capacity?

Reads the two supplementary pools trained by exp/queue_r13.py (in a SEPARATE run root,
results/runs_r13, so no paper macro changes) and repeats the paper's protocol: rho1, tau_la,
the free baseline (B0), the deployable kernel uses (kPCA, KRR, anchor), the identity checks,
and exact paired sign-flip tests on the per-seed difference against B0.

Truth convention (--truth, default pool): the ranking target is the config-mean final
accuracy, which is the convention of exp/delta_paired.py and therefore the one the paper's
numbers use; --truth seed uses each run's own final accuracy instead and is reported as a
sensitivity check.  SR is computed in accuracy points and normalised by the pool spread, so
NR and the pp difference use the same denominator.

The ranker code paths mirror exp/lpk.py and exp/endpoints.py; the final accuracy enters
only through the score, never through a ranker.

Output: results/arch_replication.json
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from lpk import fixed_sigma, kpca_scores, krr_predict, lpk_kernel  # noqa: E402
from reliability import exact_signflip  # noqa: E402

TS = tuple(range(10, 41, 2))


def load(runs_root, ds, pool):
    by = {}
    for d in glob.glob(str(Path(runs_root) / f"{ds}_{pool}_*")):
        f, fin = os.path.join(d, "metrics.jsonl"), os.path.join(d, "final.json")
        if not (os.path.exists(f) and os.path.exists(fin)):
            continue
        rows = [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]
        if len(rows) < 40:
            continue
        loss = np.array([r["train_loss"] for r in rows], float)
        val = np.array([r["val_acc"] for r in rows], float)
        final = float(json.load(open(fin, encoding="utf-8"))["final_test_acc"])
        if not (np.all(np.isfinite(loss)) and np.all(np.isfinite(val)) and np.isfinite(final)):
            print(f"  SKIP non-finite run {os.path.basename(d)}")
            continue
        p = os.path.basename(d).split("_")
        by.setdefault(int(p[2]), {})[int(p[3][1:])] = dict(loss=loss, val=val, final=final)
    common = sorted(set.intersection(*[set(v) for v in by.values()])) if by else []
    return by, common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", default=["hetero8", "wide8"])
    ap.add_argument("--dataset", default="cifar100")
    ap.add_argument("--runs", default=str(ROOT / "results" / "runs_r13"))
    ap.add_argument("--truth", choices=("pool", "seed"), default="pool")
    ap.add_argument("--out-json", default=str(ROOT / "results" / "arch_replication.json"))
    args = ap.parse_args()

    out = {}
    for pool in args.pools:
        by, seeds = load(args.runs, args.dataset, pool)
        if not by or len(seeds) < 2:
            print(f"{args.dataset}/{pool}: not enough runs ({len(seeds)} seeds)")
            continue
        idxs = sorted(by)
        assert len(idxs) == 8 and len(seeds) == 6, (
            f"{args.dataset}/{pool}: expected 8 configs x 6 seeds, got {len(idxs)} x {len(seeds)}; run incomplete")
        y_pool = np.array([np.mean([by[i][s]["final"] for s in seeds]) for i in idxs])
        spread_pool = float(y_pool.max() - y_pool.min())
        # pool-level curve statistics (seed-mean curves), matching exp/curve_geometry.py
        Pbar = np.mean([np.stack([by[i][s]["loss"] for i in idxs]) for s in seeds], axis=0)
        Z = (Pbar - Pbar.mean(0)) / (Pbar.std(0) + 1e-12)
        ev = np.linalg.svd(Z, compute_uv=False) ** 2
        rho1_pool = float(ev[0] / ev.sum())
        tau_pool = float(kendalltau(Pbar.mean(1), y_pool, variant="b")[0])

        per_t = {str(t): {"B0": [], "kpca": [], "level": [], "krr": [], "anchor": []}
                 for t in TS}
        d_kpca, d_krr = [], []
        n_inv = n_level = n_anchor = 0
        picks_union = set()
        for s in seeds:
            ys = y_pool.copy() if args.truth == "pool" else \
                np.array([by[i][s]["final"] for i in idxs], float)
            spread = spread_pool if args.truth == "pool" else float(ys.max() - ys.min())
            P = np.stack([by[i][s]["loss"] for i in idxs])
            va = {t: np.array([by[i][s]["val"][t - 1] for i in idxs], float) for t in TS}
            sig = fixed_sigma(P)
            sr_k, sr_r, sr_b = [], [], []
            kp_picks, an_picks, b0_picks = [], [], []
            for t in TS:
                K = lpk_kernel(P, t, sigma=sig)
                sc = kpca_scores(K)
                if np.std(sc) > 1e-12 and np.std(va[t]) > 1e-12 and \
                        np.corrcoef(sc, va[t])[0, 1] < 0:
                    sc = -sc
                kp = int(np.argmax(sc))
                b0 = int(np.argmax(va[t]))
                lv = int(np.argmin(P[:, :t].mean(1)))
                an = int(np.argmax(K[:, b0]))
                M = len(idxs)
                sc_krr = np.zeros(M)
                for a in range(M):
                    cal = np.array([b for b in range(M) if b != a])
                    sc_krr[a] = krr_predict(K[np.ix_(cal, cal)], K[a, cal], va[t][cal])
                kr = int(np.argmax(sc_krr))
                kp_picks.append(kp)
                b0_picks.append(b0)
                an_picks.append(an)
                sr_k.append(float(ys.max() - ys[kp]))
                sr_r.append(float(ys.max() - ys[kr]))
                sr_b.append(float(ys.max() - ys[b0]))
                for key, pick in (("B0", b0), ("kpca", kp), ("level", lv),
                                  ("krr", kr), ("anchor", an)):
                    per_t[str(t)][key].append(float(ys.max() - ys[pick]) / max(spread, 1e-12))
            n_inv += int(len(set(kp_picks)) == 1)
            n_level += int(kp_picks == [int(np.argmin(P[:, :t].mean(1))) for t in TS])
            n_anchor += int(an_picks == b0_picks)
            picks_union.update(kp_picks)
            d_kpca.append(float(np.mean(sr_k) - np.mean(sr_b)))
            d_krr.append(float(np.mean(sr_r) - np.mean(sr_b)))

        dk, dr = np.array(d_kpca), np.array(d_krr)
        out[f"{args.dataset}/{pool}"] = dict(
            n_seeds=len(seeds), n_configs=len(idxs), truth=args.truth,
            rho1_pool=round(rho1_pool, 4),
            tau_la_pool=round(tau_pool, 3),
            invariant_pct=round(100 * n_inv / len(seeds), 1),
            level_all_pct=round(100 * n_level / len(seeds), 1),
            anchor_all_pct=round(100 * n_anchor / len(seeds), 1),
            kpca_distinct_picks=sorted(int(x) for x in picks_union),
            delta_kpca_pp=round(100 * float(dk.mean()), 3),
            delta_kpca_p=round(float(exact_signflip(dk)), 5),
            delta_krr_pp=round(100 * float(dr.mean()), 3),
            delta_krr_p=round(float(exact_signflip(dr)), 5),
            by_t={t: {k: round(float(np.mean(v)), 4) for k, v in vals.items()}
                  for t, vals in per_t.items()},
            per_seed_delta_kpca=[round(float(v), 6) for v in dk])
        r = out[f"{args.dataset}/{pool}"]
        print(f"{args.dataset}/{pool} [{args.truth}]: M={len(idxs)} seeds={len(seeds)} "
              f"rho1={r['rho1_pool']:.3f} tau={r['tau_la_pool']:+.2f} "
              f"inv={r['invariant_pct']}% level={r['level_all_pct']}% "
              f"anchor={r['anchor_all_pct']}% dkpca={r['delta_kpca_pp']:+.2f}pp "
              f"p={r['delta_kpca_p']} dkrr={r['delta_krr_pp']:+.2f}pp")

    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
