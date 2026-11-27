"""Deliverable 2 (an earlier round): does ONE heterogeneous CIFAR-100 pool break the rank-one premise?

Pool construction
-----------------
18 candidates from existing runs only:
    all 6 configurations of ("cifar100", "cross")   (ResNet r14, width 1.0, 12 seeds)
  + all 6 configurations of ("cifar100", "sep2")    (ResNet r14, width 1.0 / 0.5, 6 seeds)
  + all 6 configurations of ("cifar100", "vit")     (ViT, 12 seeds)
They differ in architecture (ResNet w=1.0 / ResNet w=0.5 / ViT), lr (1e-4 .. 5e-3),
wd (0 .. 1e-1), augmentation and warmup. Truth y_i = mean over the seeds every candidate
shares of final_test_acc (paper/protocol.md S2). Sanity: every run must belong to
cifar100 with split_seed=12345 -- asserted in code below, per run, not per pool.

Quantities per checkpoint t in {10,...,40}
------------------------------------------
  rho1    : first singular-value share of the pool-standardised train-loss prefix matrix
            (same construction as exp/curve_geometry.py: seed-mean curves, z-score per
            checkpoint, SVD, e_1 / sum e)
  tau_la  : tie-aware Kendall tau between the mean train-loss level (mean over epochs
            1..t of the seed-mean curve) and y. Lower loss should mean higher accuracy,
            so a well-behaved pool has NEGATIVE tau_la.
  spread  : max_i y_i - min_i y_i
  SR      : simple regret of B0 / level (argmin mean loss) / LTK-kPCA / LTK-KRR / EXTRAP,
            per seed, averaged over the pool's seeds. Rankers are imported from
            exp/endpoints.py; 'level' is the curve_geometry level rule.
  distinct picks of kPCA over t (union over seeds, plus the per-seed count).

Then 200 random M=6 subsets of the 18, reporting the share with rho1 > 0.97, the share
where the kPCA pick equals the level pick, and the share where it equals B0's pick. The
same quantities are computed for the four homogeneous pools so the contrast is explicit;
for a pool with exactly six configurations an M=6 subset is the whole pool (degenerate),
which is reported rather than hidden, and an M=5 supplementary is added so the
homogeneous pools still have a non-degenerate subset distribution.

Output: results/hetero_pool.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from baselines_extra import POOLS, TS, collect_runs  # noqa: E402
from endpoints import (rank_B0_valacc, rank_EXTRAP, rank_LTK_kpca,  # noqa: E402
                       rank_LTK_krrval)
from lpk import standardize_paths  # noqa: E402

RESULTS_ROOT = HERE.parent / "results"
HET_POOLS = ("cross", "sep2", "vit")
SPLIT_SEED = 12345
SUBSET_M = 6
N_DRAWS = 200
RHO1_THRESHOLD = 0.97
SUBSET_SEED = 20260101


def rank_level(pi, idxs, t):
    """Level rule: rank by the LOWEST mean train loss over the prefix 1..t."""
    return -np.array([pi[i]["train_loss"][:t].mean() for i in idxs], dtype=float)


RANKERS = {
    "B0": rank_B0_valacc,
    "level": rank_level,
    "LTK_kpca": rank_LTK_kpca,
    "LTK_krrval": rank_LTK_krrval,
    "EXTRAP": rank_EXTRAP,
}


# ------------------------------------------------------------------ pool assembly
def config_table(data):
    """-> {(ds,pool): (config keys, seeds, {seed: {cfg: run}})}"""
    out = {}
    for ds, pool in POOLS:
        per = data[(ds, pool)]
        seeds = sorted(per)
        idxs = sorted(set.intersection(*[set(per[s]) for s in seeds]))
        out[(ds, pool)] = (idxs, seeds, per)
    return out


def cfg_key(cfg):
    return tuple(str(cfg.get(k)) for k in ("model", "depth", "width", "lr", "wd", "aug",
                                          "warmup_epochs", "label_smoothing",
                                          "batch_size", "epochs"))


def build_candidates(data, spec):
    """spec: [(ds, pool), ...] -> (cands, seeds, y, meta).

    cands[j][seed] = run dict; seeds = the seeds every candidate shares; y = config-mean
    truth. Each run's dataset and split_seed are asserted here.
    """
    cands, meta, per_cand_seeds = [], [], []
    for ds, pool in spec:
        idxs, seeds, per = config_table(data)[(ds, pool)]
        for i in idxs:
            by_seed = {}
            for s in seeds:
                r = per[s][i]
                assert r["split_seed"] == SPLIT_SEED, (
                    f"split_seed mismatch in {ds}_{pool}_{i}_s{s}: {r['split_seed']}")
                assert r["cfg"].get("dataset") == ds, (
                    f"dataset mismatch in {ds}_{pool}_{i}_s{s}: {r['cfg'].get('dataset')}")
                assert r["n_rows"] >= 40
                by_seed[s] = r
            cands.append(by_seed)
            meta.append(dict(dataset=ds, pool=pool, idx=i, cfg=cands[-1][seeds[0]]["cfg"]))
            per_cand_seeds.append(set(by_seed))
    seeds = sorted(set.intersection(*per_cand_seeds))
    cands = [{s: c[s] for s in seeds} for c in cands]
    y = np.array([float(np.mean([c[s]["final_acc"] for s in seeds])) for c in cands])
    # duplicate hyper-parameter points inside the pool (identical cfg -> identical run
    # when the seed and the split are also identical) are a real property of this pool
    keys = [cfg_key(m["cfg"]) for m in meta]
    groups = defaultdict(list)
    for j, k in enumerate(keys):
        groups[k].append(j)
    dups = [dict(candidates=[f"{meta[j]['pool']}_{meta[j]['idx']}" for j in g],
                 n=len(g)) for g in groups.values() if len(g) > 1]
    for j, m in enumerate(meta):
        m["cfg_key"] = str(keys[j])
    return cands, seeds, y, dict(meta=meta, duplicates=dups)


# ------------------------------------------------------------------ per-checkpoint
def pool_at(cands, seeds, ts, y):
    """rho1 / tau_la / spread / SR per ranker / distinct picks, at each checkpoint."""
    M = len(cands)
    per_t = {}
    picks_over_t = defaultdict(list)          # ranker -> list of arrays over seeds
    rho1_by_t = {}
    for t in ts:
        P = np.stack([np.mean([c[s]["train_loss"][:t] for s in seeds], axis=0)
                      for c in cands])
        Z = standardize_paths(P)
        _, sv, _ = np.linalg.svd(Z, full_matrices=False)
        e = sv ** 2
        rho1 = float(e[0] / e.sum())
        level = P.mean(axis=1)
        tau_la = float(stats.kendalltau(level, y)[0])
        sr = defaultdict(list)
        picks = defaultdict(list)
        for s in seeds:
            pi = {j: cands[j][s] for j in range(M)}
            idxs = list(range(M))
            for rk, fn in RANKERS.items():
                sc = np.asarray(fn(pi, idxs, t), dtype=float)
                p = int(np.argmax(sc))
                picks[rk].append(p)
                sr[rk].append(float(y.max() - y[p]))
        rho1_by_t[t] = rho1
        for rk in RANKERS:
            picks_over_t[rk].append(np.asarray(picks[rk]))
        per_t[str(t)] = dict(
            rho1=round(rho1, 5),
            tau_la=round(tau_la, 5),
            spread=round(float(y.max() - y.min()), 5),
            mean_loss_level=[round(float(v), 5) for v in level],
            picks={rk: dict(mode=int(max(set(picks[rk]), key=picks[rk].count)),
                            n_distinct=int(len(set(picks[rk]))))
                   for rk in RANKERS},
            sr={rk: round(float(np.mean(sr[rk])), 6) for rk in RANKERS},
            sr_sd={rk: round(float(np.std(sr[rk], ddof=1)), 6) if len(seeds) > 1 else 0.0
                   for rk in RANKERS},
        )
    distinct = {}
    for rk in RANKERS:
        union = set()
        per_seed_counts = []
        modes = []
        for s_i in range(len(seeds)):
            row = [int(picks_over_t[rk][t_i][s_i]) for t_i in range(len(ts))]
            union.update(row)
            per_seed_counts.append(len(set(row)))
        for t_i in range(len(ts)):
            vals = [int(v) for v in picks_over_t[rk][t_i]]
            modes.append(int(max(set(vals), key=vals.count)))
        distinct[rk] = dict(union_over_seeds_and_t=sorted(union),
                            n_union=len(union),
                            per_seed_distinct_mean=round(float(np.mean(per_seed_counts)), 3),
                            per_t_mode=modes)
    return dict(n_candidates=M, n_seeds=len(seeds), checkpoints=list(ts),
                truth=[round(float(v), 5) for v in y],
                rho1_by_t={str(t): round(rho1_by_t[t], 5) for t in ts},
                distinct_picks=distinct, per_t=per_t)


# ------------------------------------------------------------------ subsets
def pick_triplet(sub, seeds, t):
    """Per-seed picks of kPCA, level and B0 for one subset, at one checkpoint."""
    M = len(sub)
    kp, lv, b0 = [], [], []
    P = np.stack([np.mean([c[s]["train_loss"][:t] for s in seeds], axis=0) for c in sub])
    Z = standardize_paths(P)
    _, sv, _ = np.linalg.svd(Z, full_matrices=False)
    e = sv ** 2
    rho1 = float(e[0] / e.sum())
    for s in seeds:
        pi = {j: sub[j][s] for j in range(M)}
        idxs = list(range(M))
        kp.append(int(np.argmax(rank_LTK_kpca(pi, idxs, t))))
        lv.append(int(np.argmax(rank_level(pi, idxs, t))))
        b0.append(int(np.argmax(rank_B0_valacc(pi, idxs, t))))
    return rho1, np.asarray(kp), np.asarray(lv), np.asarray(b0)


def subset_shares(cands, seeds, ts, M, n_draws=N_DRAWS, seed=SUBSET_SEED):
    """Shares over 200 random M-subsets: rho1 > 0.97, kPCA==level, kPCA==B0."""
    rng = np.random.default_rng(seed)
    seen, draws = set(), []
    for _ in range(n_draws):
        pick = tuple(sorted(rng.choice(len(cands), size=M, replace=False).tolist()))
        if pick in seen:
            continue
        seen.add(pick)
        draws.append(pick)
    n_cells_rho = n_cells_pick = 0
    hit_rho = hit_level = hit_b0 = 0
    rho_vals, kp_distinct = [], set()
    for draw in draws:
        sub = [cands[j] for j in draw]
        for t in ts:
            rho1, kp, lv, b0 = pick_triplet(sub, seeds, t)
            rho_vals.append(rho1)
            n_cells_rho += 1
            hit_rho += int(rho1 > RHO1_THRESHOLD)
            hit_level += int(np.sum(kp == lv))
            hit_b0 += int(np.sum(kp == b0))
            n_cells_pick += len(seeds)
            kp_distinct.update(int(x) for x in kp)
    return dict(
        n_draws_requested=int(n_draws), n_unique_subsets=len(draws), M=int(M),
        degenerate=bool(len(draws) == 1),
        n_cells_rho=n_cells_rho, n_cells_pick=n_cells_pick,
        share_rho1_gt_threshold=round(hit_rho / max(n_cells_rho, 1), 4),
        rho1_threshold=RHO1_THRESHOLD,
        rho1_mean=round(float(np.mean(rho_vals)), 4),
        rho1_min=round(float(np.min(rho_vals)), 4),
        share_kpca_equals_level=round(hit_level / max(n_cells_pick, 1), 4),
        share_kpca_equals_B0=round(hit_b0 / max(n_cells_pick, 1), 4),
        kpca_distinct_picks=int(len(kp_distinct)),
    )


# ------------------------------------------------------------------ driver
def main():
    data = collect_runs()

    print("building the 18-candidate heterogeneous pool ...", flush=True)
    het, het_seeds, het_y, het_meta = build_candidates(
        data, [("cifar100", p) for p in HET_POOLS])
    het_ts = [t for t in TS if t <= min(len(c[s]["train_loss"])
                                        for c in het for s in het_seeds)]
    print(f"  {len(het)} candidates, seeds={het_seeds}, checkpoints={het_ts}")
    print(f"  duplicate hyper-parameter points: {het_meta['duplicates']}")
    fam = {m["cfg"].get("model") for m in het_meta["meta"]}
    print(f"  model families: {sorted(fam)}", flush=True)

    het_res = pool_at(het, het_seeds, het_ts, het_y)
    het_res.update(construction=dict(
        candidates=[f"{m['pool']}_{m['idx']}" for m in het_meta["meta"]],
        datasets=[m["dataset"] for m in het_meta["meta"]],
        split_seeds=sorted({int(c[s]["split_seed"]) for c in het for s in het_seeds}),
        split_seed_asserted=SPLIT_SEED,
        duplicate_config_points=het_meta["duplicates"],
        n_distinct_configs=len({m["cfg_key"] for m in het_meta["meta"]}),
        configs=[dict(name=f"{m['pool']}_{m['idx']}", model=m["cfg"].get("model"),
                      width=m["cfg"].get("width"), lr=m["cfg"].get("lr"),
                      wd=m["cfg"].get("wd"), aug=m["cfg"].get("aug"),
                      warmup=m["cfg"].get("warmup_epochs"),
                      final_test_acc=round(float(np.mean(
                          [c[s]["final_acc"] for s in het_seeds])), 5))
                 for m, c in zip(het_meta["meta"], het)],
    ))
    print("  heterogeneous pool done", flush=True)

    # ---- homogeneous reference pools, same quantities
    hom = {}
    for ds, pool in POOLS:
        idxs, seeds, per = config_table(data)[(ds, pool)]
        cands = [{s: per[s][i] for s in seeds} for i in idxs]
        y = np.array([float(np.mean([c[s]["final_acc"] for s in seeds])) for c in cands])
        ts = [t for t in TS if t <= min(len(c[s]["train_loss"]) for c in cands for s in seeds)]
        res = pool_at(cands, seeds, ts, y)
        res["subset_M6"] = subset_shares(cands, seeds, ts, SUBSET_M)
        res["subset_M5_supplementary"] = subset_shares(cands, seeds, ts, 5)
        hom[f"{ds}/{pool}"] = res
        print(f"  homogeneous {ds}/{pool}: rho1(t)="
              f"{[res['rho1_by_t'][str(t)] for t in ts]} "
              f"kPCA_distinct={res['distinct_picks']['LTK_kpca']['n_union']}", flush=True)

    het_res["subset_M6"] = subset_shares(het, het_seeds, het_ts, SUBSET_M)
    het_res["subset_M5_supplementary"] = subset_shares(het, het_seeds, het_ts, 5)
    print(f"  heterogeneous subsets: {json.dumps({k: v for k, v in het_res['subset_M6'].items() if k.startswith(('share', 'rho1_mean', 'n_unique'))})}",
          flush=True)

    # ---- comparison table
    def brief(res, label):
        ts = res["checkpoints"]
        return dict(
            label=label, n_candidates=res["n_candidates"], n_seeds=res["n_seeds"],
            rho1_by_t=res["rho1_by_t"],
            tau_la_by_t={str(t): res["per_t"][str(t)]["tau_la"] for t in ts},
            spread=res["per_t"][str(ts[0])]["spread"],
            sr_B0_by_t={str(t): res["per_t"][str(t)]["sr"]["B0"] for t in ts},
            sr_level_by_t={str(t): res["per_t"][str(t)]["sr"]["level"] for t in ts},
            sr_LTK_kpca_by_t={str(t): res["per_t"][str(t)]["sr"]["LTK_kpca"] for t in ts},
            sr_LTK_krrval_by_t={str(t): res["per_t"][str(t)]["sr"]["LTK_krrval"] for t in ts},
            sr_EXTRAP_by_t={str(t): res["per_t"][str(t)]["sr"]["EXTRAP"] for t in ts},
            kpca_distinct_picks_over_t=res["distinct_picks"]["LTK_kpca"]["n_union"],
            level_distinct_picks_over_t=res["distinct_picks"]["level"]["n_union"],
            subset_M6={k: v for k, v in res["subset_M6"].items()},
            subset_M5_supplementary={k: v for k, v in res["subset_M5_supplementary"].items()},
        )

    comparison = {"hetero_18": brief(het_res, "cifar100 heterogeneous (cross+sep2+vit)")}
    comparison.update({k: brief(v, k) for k, v in hom.items()})

    het_rho = het_res["rho1_by_t"]
    hom_rho = {k: v["rho1_by_t"] for k, v in hom.items()}
    verdict = dict(
        rank_one_broken=bool(min(het_rho.values()) < RHO1_THRESHOLD),
        hetero_rho1_min=round(float(min(het_rho.values())), 4),
        hetero_rho1_at_t40=het_rho[str(max(het_ts))],
        homogeneous_rho1_min={k: round(float(min(v.values())), 4) for k, v in hom_rho.items()},
        note=("'rank one' here means rho1 > %.2f at every checkpoint of the pool. "
              "The heterogeneous pool is the one the paper SAYS would break the premise."
              % RHO1_THRESHOLD),
    )
    out = dict(
        definitions=dict(
            truth="y_i = mean over shared seeds of final_test_acc",
            endpoint="SR = max_i y_i - y_pick, mean over the pool's seeds at each t",
            rho1="first singular-value share of pool-standardised loss prefixes",
            tau_la="tie-aware Kendall tau between mean train-loss level and y (negative is healthy)",
            checkpoints=list(TS), subset_M=SUBSET_M, n_subset_draws=N_DRAWS,
            rho1_threshold=RHO1_THRESHOLD,
        ),
        heterogeneous=het_res,
        homogeneous=hom,
        comparison=comparison,
        verdict=verdict,
    )
    (RESULTS_ROOT / "hetero_pool.json").write_text(json.dumps(out, indent=2),
                                                   encoding="utf-8")
    print("\nwrote results/hetero_pool.json")
    print(json.dumps(verdict, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
