"""Null distributions that make FCR interpretable (an earlier internal review, R1-25).

Two nulls are required before any FCR number may be reported:

1. ORACLE-WITH-TEST-NOISE floor. Even a selector that ranks candidates by their true
   accuracy can pick the wrong winner, because the final accuracies themselves are
   measured on a finite test set. We simulate that floor directly: draw each candidate's
   test accuracy as Binomial(n_test, a_i)/n_test around its observed value, take the
   argmax, and record how often it differs from the noiseless argmax.

2. PERMUTATION null. Shuffle the mapping between the selected candidate and the final
   accuracies, keeping the set of "confident" checkpoints fixed; the resulting FCR is
   what an uninformative ranker would achieve at the same event rate.

Both are computed per pool from `results/fcr_split.csv` plus the run finals, so nothing
here depends on the analysis code that produced the observed rate.
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import RUN_RE  # noqa: E402
from common import RESULTS_ROOT  # noqa: E402


def final_accs_by_pool(runs_root: Path):
    out = defaultdict(lambda: defaultdict(dict))
    for d in sorted(runs_root.iterdir()):
        if not d.is_dir():
            continue
        m = RUN_RE.match(d.name)
        fin = d / "final.json"
        if not (m and fin.exists()):
            continue
        with open(fin, encoding="utf-8") as f:
            final = json.load(f)
        tag = m.group("tag")
        pool = m["pool"] + (f"_{tag}" if tag else "")
        out[(m["ds"], pool)][int(m["idx"])][int(m["seed"])] = float(final["final_test_acc"])
    return out


def oracle_floor(accs, n_test=10000, n_sim=4000, seed=0):
    """P(noisy argmax != true argmax) for a selector that knows the true accuracies."""
    rng = np.random.default_rng(seed)
    a = np.asarray(accs, float)
    true_best = int(np.argmax(a))
    wrong = 0
    for _ in range(n_sim):
        noisy = rng.binomial(n_test, np.clip(a, 1e-6, 1 - 1e-6)) / n_test
        if int(np.argmax(noisy)) != true_best:
            wrong += 1
    return wrong / n_sim


def oracle_floor_pairwise(gap, n_test=10000):
    """Closed-form flavour for the top-2 pair: P(noisy ordering flips) via normal approx."""
    from scipy.stats import norm
    if gap <= 0:
        return 1.0
    # sd of an accuracy estimate at ~0.8 is sqrt(p(1-p)/n); difference sd = sqrt(2)*that
    p = 0.8
    sd = np.sqrt(2 * p * (1 - p) / n_test)
    return float(norm.cdf(-gap / sd))



def load_correct_matrix(runs_root: Path):
    """Per pool: (config_idx, seed) -> per-image correctness bits at the final epoch.

    All runs share one fixed validation split, so the columns are the same images in every
    run. That is what makes a *paired* oracle floor possible: a selector reads both
    candidates' accuracies off the same resampled set of images, exactly as a real test set
    would.
    """
    out = {}
    for d in sorted(runs_root.iterdir()):
        if not d.is_dir():
            continue
        m = RUN_RE.match(d.name)
        f = d / "val_correct.npy"
        if not (m and f.exists()):
            continue
        tag = m.group("tag")
        pool = m["pool"] + (f"_{tag}" if tag else "")
        arr = np.load(f)
        out.setdefault((m["ds"], pool), {})[(int(m["idx"]), int(m["seed"]))] = arr[-1]
    return out


def oracle_floor_paired(correct, n_test=10000, n_sim=4000, seed=0):
    """P(noisy argmax != true argmax) when candidates are scored on the SAME images.

    `correct` is (n_candidates, n_images) of 0/1 correctness. Resampling columns preserves
    the per-image correlation between candidates, which the independent-binomial model
    ignores, and that correlation is large: the same image tends to be easy or hard for
    every network in the pool.
    """
    rng = np.random.default_rng(seed)
    C = np.asarray(correct, dtype=np.float32)
    true_acc = C.mean(axis=1)
    true_best = int(np.argmax(true_acc))
    n_img = C.shape[1]
    wrong = 0
    for _ in range(n_sim):
        idx = rng.integers(0, n_img, n_test)
        noisy = C[:, idx].mean(axis=1)
        if int(np.argmax(noisy)) != true_best:
            wrong += 1
    return wrong / n_sim


def discordance_and_mde(correct_a, correct_b, n_test=10000):
    """Paired minimum detectable difference: (z_{1-a/2}+z_b)*sqrt(rho/n)."""
    ca = np.asarray(correct_a, dtype=np.int8)
    cb = np.asarray(correct_b, dtype=np.int8)
    n = len(ca)
    rho = float(np.mean(ca != cb))
    z = 1.959963985 + 0.841621234
    return rho, float(z * np.sqrt(rho / n)), float(z * np.sqrt(rho / n_test))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS_ROOT / "runs"))
    ap.add_argument("--fcr", default=str(RESULTS_ROOT / "fcr_split.csv"))
    ap.add_argument("--n-test", type=int, default=10000)
    args = ap.parse_args()

    accs = final_accs_by_pool(Path(args.runs))
    corrects = load_correct_matrix(Path(args.runs))
    rows = []
    for (ds, pool), per_idx in sorted(accs.items()):
        # mean final accuracy per config over seeds, then the top-1/top-2 gap
        means = {i: float(np.mean(list(v.values()))) for i, v in per_idx.items() if v}
        if len(means) < 2:
            continue
        vals = np.sort(np.array(list(means.values()), float))[::-1]
        gap = float(vals[0] - vals[1])
        # paired floor from the retained per-image correctness bits
        paired = None
        mde = None
        rho = None
        cm = corrects.get((ds, pool))
        if cm:
            seeds = sorted({s for (_i, s) in cm})
            seed0 = seeds[0]
            idxs = sorted(i for (i, s) in cm if s == seed0)
            if len(idxs) >= 2:
                M = np.stack([cm[(i, seed0)] for i in idxs])
                truth = M.mean(axis=1)
                top2 = np.argsort(-truth)[:2]
                rho, mde5000, mde = discordance_and_mde(M[top2[0]], M[top2[1]], args.n_test)
                paired = round(oracle_floor_paired(M, args.n_test), 4)
        rows.append(dict(
            dataset=ds, pool=pool, n_configs=len(means),
            top1_minus_top2=round(gap, 5),
            oracle_fcr_floor=round(oracle_floor(list(means.values()), args.n_test), 4),
            oracle_fcr_floor_paired=paired,
            paired_discordance=round(rho, 4) if rho is not None else None,
            paired_mde_10k=round(mde, 5) if mde is not None else None,
            oracle_fcr_pairwise=round(oracle_floor_pairwise(gap, args.n_test), 4),
            identifiable_gap=bool(gap > 0.02),
        ))

    if not rows:
        print("need >=2 completed configs per pool", file=sys.stderr)
        return 1

    # permutation null over observed confident events
    perm = {}
    p = Path(args.fcr)
    if p.exists():
        import csv as _csv
        with open(p, encoding="utf-8") as f:
            fcr_rows = list(_csv.DictReader(f))
        rng = np.random.default_rng(0)
        by_pool = defaultdict(lambda: [0, 0])
        for r in fcr_rows:
            key = (r["dataset"], r["pool"])
            by_pool[key][0] += int(r["n_confident"])
            by_pool[key][1] += int(r["n_wrong"])
        for key, (c, w_) in by_pool.items():
            if c == 0:
                continue
            obs = w_ / c
            # under permutation, the winner is random among the M candidates
            n_cfg = next((r["n_configs"] for r in rows
                          if (r["dataset"], r["pool"]) == key), 12)
            sims = [rng.binomial(c, 1 - 1 / max(1, n_cfg)) / c for _ in range(2000)]
            perm["/".join(key)] = dict(observed_fcr=round(obs, 4),
                                       permutation_fcr_mean=round(float(np.mean(sims)), 4),
                                       permutation_fcr_ci=[round(float(np.quantile(sims, 0.025)), 4),
                                                           round(float(np.quantile(sims, 0.975)), 4)])

    out = dict(n_test=args.n_test, pools=rows, permutation=perm,
               interpretation="A reported FCR must exceed oracle_fcr_floor; otherwise "
                              "it is explained by test-set noise alone. An FCR near the "
                              "permutation null indicates an uninformative ranker.")
    with open(RESULTS_ROOT / "nulls.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(rows, indent=2))
    if perm:
        print(json.dumps(perm, indent=2))
    print(f"\nwrote {RESULTS_ROOT / 'nulls.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
