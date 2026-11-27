"""Does the sign convention matter?  Prop. 1(iii) is exact only up to the eigenvector's sign.

The released ranker re-derives the kPCA sign at every checkpoint from the current validation
accuracy.  The paper's corrected proposition says: with the sign fixed ONCE, the pick is
invariant on a rank-one pool; with a checkpoint-dependent rule it may switch extremes.  This
stage measures the difference between the two conventions on the four CIFAR pools and on the
external benchmark, so the paper can report both instead of asserting a convention the released
code does not implement.

For each (pool, seed) and checkpoint t:
  s_per_t   = sign_t * kpca_scores(K_t), sign_t = sign of corr(scores, val_acc at t)
  s_once    = sign_10 * kpca_scores(K_t)
We record whether the sign ever differs from the t=10 sign (a "flip"), whether the pick differs
between conventions, and whether the pick is the level extreme (argmin mean loss over 1..t).

Output: results/sign_convention.json
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import RESULTS_ROOT  # noqa: E402
from lpk import fixed_sigma, kpca_scores, lpk_kernel  # noqa: E402

CIFAR_POOLS = [("cifar10", "cross"), ("cifar100", "cross"), ("cifar100", "sep2"),
               ("cifar100", "vit")]
TS_CIFAR = tuple(range(10, 41, 2))


def load_cifar(ds, pool):
    by = {}
    for d in glob.glob(str(RESULTS_ROOT / "runs" / f"{ds}_{pool}_*")):
        f, fin = os.path.join(d, "metrics.jsonl"), os.path.join(d, "final.json")
        if not (os.path.exists(f) and os.path.exists(fin)):
            continue
        rows = [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]
        if len(rows) < 40:
            continue
        p = os.path.basename(d).split("_")
        by.setdefault(int(p[2]), {})[int(p[3][1:])] = dict(
            loss=np.array([r["train_loss"] for r in rows], float),
            val=np.array([r["val_acc"] for r in rows], float))
    common = sorted(set.intersection(*[set(v) for v in by.values()])) if by else []
    return by, common


def sign_of(s, va):
    if np.std(s) <= 1e-12 or np.std(va) <= 1e-12:
        return 1.0
    return 1.0 if np.corrcoef(s, va)[0, 1] >= 0 else -1.0


def cifar_block():
    out = {}
    for ds, pool in CIFAR_POOLS:
        by, seeds = load_cifar(ds, pool)
        if not by:
            continue
        idxs = sorted(by)
        cells = flips = pick_diff = 0
        inv_per = inv_once = 0
        for s in seeds:
            P = np.stack([by[i][s]["loss"] for i in idxs])
            va = {t: np.array([by[i][s]["val"][t - 1] for i in idxs]) for t in TS_CIFAR}
            sig = fixed_sigma(P)
            signs = {}
            for t in TS_CIFAR:
                K = lpk_kernel(P, t, sigma=sig)
                signs[t] = (kpca_scores(K), sign_of(kpca_scores(K), va[t]))
            base = signs[TS_CIFAR[0]][1]
            pick_once = []
            pick_per = []
            for t in TS_CIFAR:
                sc, st = signs[t]
                pick_per.append(int(np.argmax(st * sc)))
                pick_once.append(int(np.argmax(base * sc)))
                cells += 1
                flips += int(st != base)
            inv_per += int(len(set(pick_per)) == 1)
            inv_once += int(len(set(pick_once)) == 1)
            pick_diff += sum(a != b for a, b in zip(pick_per, pick_once))
        out[f"{ds}/{pool}"] = dict(
            n_seeds=len(seeds), cells=cells, sign_flips=flips, pick_diff_cells=pick_diff,
            invariant_percheckpoint_share=round(inv_per / len(seeds), 4),
            invariant_signonce_share=round(inv_once / len(seeds), 4))
        print(f"{ds}/{pool}: cells={cells} sign-flips={flips} pick-diff={pick_diff} "
              f"inv(per-ckpt)={inv_per}/{len(seeds)} inv(sign-once)={inv_once}/{len(seeds)}")
    return out


def lcbench_block():
    try:
        import lcbench_replication as lr
    except Exception as e:                                    # pragma: no cover
        print(f"LCBench helpers unavailable: {e}")
        return {}
    datasets = sorted(d.name for d in (HERE.parent / "data" / "lcbench").iterdir()
                      if d.is_dir())
    if not datasets:
        return {}
    rows = []
    for i, ds in enumerate(datasets):
        d = lr.load_dataset(ds)
        rng = np.random.default_rng(lr.POOL_SEED)
        pools, _ = lr.make_pools(d["fin"], rng)
        for fam, pid, members, _band in pools:
            y = np.asarray([d["fin"][j] for j in members], float)
            P = np.stack([d["loss"][j] for j in members])
            sig = lr.fixed_sigma(P)
            va = {t: np.array([d["val"][j][t - 1] for j in members], float)
                  for t in lr.CKPTS}
            signs, scores = {}, {}
            for t in lr.CKPTS:
                sc = lr.kpca_scores(lr.ltk_kernel(P, t, sig))
                scores[t] = sc
                signs[t] = sign_of(sc, va[t])
            base = signs[lr.CKPTS[0]]
            pick_per = [int(np.argmax(signs[t] * scores[t])) for t in lr.CKPTS]
            pick_once = [int(np.argmax(base * scores[t])) for t in lr.CKPTS]
            lev = [int(np.argmin(P[:, :t].mean(axis=1))) for t in lr.CKPTS]
            rows.append(dict(
                family=fam, n=len(members),
                flips=int(sum(signs[t] != base for t in lr.CKPTS)),
                invariant_per=int(len(set(pick_per)) == 1),
                invariant_once=int(len(set(pick_once)) == 1),
                level_once=int(all(p == q for p, q in zip(pick_once, lev))),
                changed=int(pick_per != pick_once)))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(datasets)} datasets")
    def share(key, subset=None):
        rr = [r for r in rows if subset is None or r["family"] == subset]
        return round(float(np.mean([r[key] for r in rr])), 4) if rr else None
    out = dict(n_pools=len(rows),
               share_invariant_percheckpoint=share("invariant_per"),
               share_invariant_signonce=share("invariant_once"),
               share_level_signonce=share("level_once"),
               share_convention_changes=share("changed"),
               share_pools_with_a_flip=round(float(np.mean([r["flips"] > 0 for r in rows])), 4),
               by_family={f: dict(
                   n=sum(1 for r in rows if r["family"] == f),
                   share_invariant_percheckpoint=share("invariant_per", f),
                   share_invariant_signonce=share("invariant_once", f),
                   share_level_signonce=share("level_once", f))
                   for f in ("random6", "random20", "tight6")})
    print(json.dumps({k: v for k, v in out.items() if k != "by_family"}, indent=2))
    return out


def main():
    out = dict(cifar=cifar_block(), lcbench=lcbench_block())
    (RESULTS_ROOT / "sign_convention.json").write_text(json.dumps(out, indent=2),
                                                       encoding="utf-8")
    print("wrote results/sign_convention.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
