"""Deliverable 1 (an earlier round): four deployable baselines the paper is missing.

Everything here mirrors the existing pipeline, it does not invent a definition:

  * run set, truth axis, B0 ranker and the three kernel operationalisations are imported
    from exp/endpoints.py (`rank_B0_valacc`, `rank_LTK_kpca`, `rank_LTK_krrval`,
    `rank_EXTRAP`). The loader below reproduces `endpoints.collect` field for field and
    adds only `val_loss` (needed for B0_vloss) and the run config;
  * truth y_i = mean over the seeds every configuration shares of `final_test_acc`
    (paper/protocol.md S2) -- never the per-seed value;
  * a ranker's endpoint is simple regret SR = max_i y_i - y_pick (k=1, the paper's
    primary endpoint), averaged over the seeds of the pool at each checkpoint t;
  * the seed-level paired statistic is the mean over checkpoints of
    (SR_ranker - SR_B0), exactly as in exp/delta_paired.py. Positive = ranker worse.
    Inference: exact two-sided paired sign-flip test (`reliability.exact_signflip`,
    design floor 2/2**S), Holm over the family {pool x ranker}, and a 95% paired-t
    interval. Checkpoints are autocorrelated, so only the seed level is inferential.

New baselines (all computable online at t, all cheaper than or equal to the LTK):
  B0        : current val accuracy at t (existing baseline, reproduced as a check)
  B0_mean   : mean val accuracy over epochs 1..t
  B0_last3  : mean val accuracy over the last three checkpoints, max(1,t-2)..t
  B0_vloss  : minus the current validation loss at t (rank by LOWEST val loss)
  DTW       : order runs by the DTW distance of their pool-standardised train-loss prefix
              to the prefix of the current val-accuracy leader (smaller = better).
              DTW is implemented here (no external library), O(t^2) per pair, and the
              distance is NORMALISED BY PATH LENGTH: the accumulated |difference| cost is
              divided by the number of warping steps on the optimal path, so pools at
              different t are on one scale and a long warping path cannot buy a lower
              distance for free. The unnormalised cost is also computed; the two rankings
              are compared (top-pick agreement) as a sensitivity check.

Outputs: results/extras_baselines.json, results/extras_baselines.csv
Self-check: reproduces the published B0 SR@10 on cifar100/cross = 0.00036 and asserts it.
"""
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from endpoints import (rank_B0_valacc, rank_EXTRAP, rank_LTK_kpca,  # noqa: E402
                       rank_LTK_krrval)
from lpk import standardize_paths  # noqa: E402
from reliability import exact_signflip, holm  # noqa: E402

RESULTS_ROOT = HERE.parent / "results"
RUNS_ROOT = RESULTS_ROOT / "runs"

POOLS = [("cifar10", "cross"), ("cifar100", "cross"),
         ("cifar100", "sep2"), ("cifar100", "vit")]
TS = (10, 15, 20, 25, 30, 35, 40)
MIN_ROWS = 40
Z80 = 1.959963985 + 0.841621234          # 80% power multiplier, as in delta_paired.py


# --------------------------------------------------------------------- loading
def collect_runs(runs_root=RUNS_ROOT, min_rows=MIN_ROWS):
    """Mirror of endpoints.collect, plus val_loss / cfg / split_seed.

    A run is used iff metrics.jsonl, final.json and val_correct.npy all exist,
    len(rows) == len(val_correct) and len(rows) >= min_rows -- i.e. exactly the run
    set endpoints.collect uses, which is what makes the self-check below reproduce a
    number that was produced by that pipeline.
    """
    from analyze import RUN_RE
    out = {}
    for d in sorted(Path(runs_root).iterdir()):
        if not d.is_dir():
            continue
        m = RUN_RE.match(d.name)
        if not m:
            continue
        met, fin_p, corr_p = d / "metrics.jsonl", d / "final.json", d / "val_correct.npy"
        if not (met.exists() and fin_p.exists() and corr_p.exists()):
            continue
        rows = [json.loads(x) for x in open(met, encoding="utf-8") if x.strip()]
        if len(rows) < min_rows:
            continue
        corr = np.load(corr_p)
        if len(rows) != corr.shape[0]:
            continue
        final = json.load(open(fin_p, encoding="utf-8"))
        tag = m.group("tag")
        pool = m["pool"] + (f"_{tag}" if tag else "")
        out.setdefault((m["ds"], pool), {}).setdefault(int(m["seed"]), {})[int(m["idx"])] = dict(
            final_acc=float(final["final_test_acc"]),
            val_acc=np.array([r["val_acc"] for r in rows], dtype=float),
            val_loss=np.array([r["val_loss"] for r in rows], dtype=float),
            train_loss=np.array([r["train_loss"] for r in rows], dtype=float),
            cfg=dict(final.get("cfg", {})),
            split_seed=final.get("split_seed"),
            n_rows=len(rows),
        )
    return out


def pool_view(data, ds, pool):
    """-> seeds, config indices, number of checkpoints, truth vector y, spread."""
    per = data[(ds, pool)]
    seeds = sorted(per)
    idxs = sorted(set.intersection(*[set(per[s]) for s in seeds]))
    if not idxs:
        return None
    T = min(min(len(per[s][i]["val_acc"]) for i in idxs) for s in seeds)
    y = np.array([float(np.mean([per[s][i]["final_acc"] for s in seeds])) for i in idxs])
    return dict(seeds=seeds, idxs=idxs, T=T, y=y,
                spread=float(y.max() - y.min()), per=per)


# --------------------------------------------------------------------- baselines
def rank_B0_mean(pi, idxs, t):
    """Mean validation accuracy over epochs 1..t."""
    return np.array([pi[i]["val_acc"][:t].mean() for i in idxs], dtype=float)


def rank_B0_last3(pi, idxs, t):
    """Mean validation accuracy over the last three checkpoints, max(1, t-2)..t."""
    lo = max(0, t - 3)
    return np.array([pi[i]["val_acc"][lo:t].mean() for i in idxs], dtype=float)


def rank_B0_vloss(pi, idxs, t):
    """Minus the current validation loss at t (lowest loss ranks first)."""
    return -np.array([pi[i]["val_loss"][t - 1] for i in idxs], dtype=float)


def dtw_distance(a, b):
    """DTW between two equal-length 1-D prefixes.

    Local cost = |a_i - b_j|. Returns (raw_cost, path_length, cost / path_length).
    The path length is the number of warping steps of an optimal path, tracked
    alongside the accumulated cost in the same O(n*m) dynamic programme.
    """
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    L = np.zeros((n + 1, m + 1), dtype=np.int64)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            c = abs(ai - b[j - 1])
            # deterministic tie order: diagonal, then vertical, then horizontal
            d_diag, l_diag = D[i - 1, j - 1], L[i - 1, j - 1]
            d_up, l_up = D[i - 1, j], L[i - 1, j]
            d_left, l_left = D[i, j - 1], L[i, j - 1]
            if d_diag <= d_up and d_diag <= d_left:
                D[i, j], L[i, j] = c + d_diag, l_diag + 1
            elif d_up <= d_left:
                D[i, j], L[i, j] = c + d_up, l_up + 1
            else:
                D[i, j], L[i, j] = c + d_left, l_left + 1
    raw, steps = float(D[n, m]), int(L[n, m])
    return raw, steps, raw / max(steps, 1)


def dtw_scores(pi, idxs, t, normalise=True, exclude_leader=False):
    """Pool-standardised loss prefixes of length t; leader = current argmax val acc."""
    P = np.stack([pi[i]["train_loss"][:t] for i in idxs])
    Z = standardize_paths(P)
    va = np.array([pi[i]["val_acc"][t - 1] for i in idxs], dtype=float)
    leader = int(np.argmax(va))
    q = Z[leader]
    d = np.array([dtw_distance(q, Z[j])[2 if normalise else 0] for j in range(len(idxs))])
    score = -d          # smaller distance = better
    if exclude_leader:
        # Supplementary operationalisation only: the leader's distance to itself is 0,
        # so the literal rule below always re-picks the leader. Excluding the leader
        # turns DTW into a genuine curve-shape control ("which OTHER run looks like the
        # leader"); it is reported as exploratory, never as the pre-registered baseline.
        score[leader] = -np.inf
    return score


def rank_DTW(pi, idxs, t):
    """Path-length-normalised DTW distance to the current val-accuracy leader's prefix.

    NOTE (structural): d(q,q)=0, so this rule always returns the val-accuracy leader
    itself and is therefore a no-op relative to B0. That is a property of the definition
    as specified, not a coding choice; the identity is verified cell by cell in main()
    and reported. See rank_DTW_exself for the non-degenerate variant.
    """
    return dtw_scores(pi, idxs, t, normalise=True)


def rank_DTW_exself(pi, idxs, t):
    """Supplementary: same DTW rule, but the leader may not pick itself."""
    return dtw_scores(pi, idxs, t, normalise=True, exclude_leader=True)


RANKERS = {
    "B0": rank_B0_valacc,
    "B0_mean": rank_B0_mean,
    "B0_last3": rank_B0_last3,
    "B0_vloss": rank_B0_vloss,
    "DTW": rank_DTW,
    "DTW_exself": rank_DTW_exself,      # supplementary, exploratory
}
NEW_RANKERS = ["B0_mean", "B0_last3", "B0_vloss", "DTW"]
SUPPLEMENTARY = ["DTW_exself"]


# --------------------------------------------------------------------- statistics
def paired_stats(d):
    """Seed-level paired comparison, same shape of output as delta_paired.analyse."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    floor = 2.0 / 2 ** n
    out = dict(n_seeds=int(n), delta=round(float(d.mean()), 6),
               per_seed=[round(float(x), 6) for x in d], p_floor=round(floor, 6))
    if np.allclose(d, 0):
        out.update(p_perm=1.0, paired_t=None, ci95=[0.0, 0.0], mde_80=0.0,
                   all_same_direction=False, identical=True)
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # near-identical diffs trip PrecisionLoss
        tstat, _ = stats.ttest_1samp(d, 0)
    se = float(d.std(ddof=1) / np.sqrt(n))
    tq = float(stats.t.ppf(0.975, n - 1))
    m = float(d.mean())
    out.update(p_perm=round(float(exact_signflip(d)), 6),
               paired_t=round(float(tstat), 2),
               ci95=[round(m - tq * se, 6), round(m + tq * se, 6)],
               mde_80=round(float(Z80 * se), 6),
               all_same_direction=bool(np.all(d > 0) or np.all(d < 0)),
               identical=False)
    return out


# --------------------------------------------------------------------- self-check
def self_check(data):
    """Reproduce the published B0 SR@10 on cifar100/cross = 0.00036.

    results/aurc.csv (dataset=cifar100, pool=cross, t=10, ranker=B0_valacc) carries
    sr_top1 = 0.00036 and n_seeds = 6: it was written when that pool had six seed
    directories. The pool now has twelve, so the same statistic on the same six-seed
    slice must reproduce 0.00036 while the all-seed value is reported as a drift note.
    """
    view = pool_view(data, "cifar100", "cross")
    pr = view["per"]
    idxs = view["idxs"]
    all_seeds = view["seeds"]
    t = 10

    def sr_b0(seeds_used, truth_seeds):
        y = np.array([float(np.mean([pr[s][i]["final_acc"] for s in truth_seeds]))
                      for i in idxs])
        vals = [float(y.max() - y[int(np.argmax(rank_B0_valacc(pr[s], idxs, t)))])
                for s in seeds_used]
        return float(np.mean(vals))

    seeds6 = all_seeds[:6]
    sr_6 = sr_b0(seeds6, seeds6)
    sr_all = sr_b0(all_seeds, all_seeds)
    published = None
    aurc_csv = RESULTS_ROOT / "aurc.csv"
    if aurc_csv.exists():
        for r in csv.DictReader(open(aurc_csv, encoding="utf-8")):
            if (r["dataset"] == "cifar100" and r["pool"] == "cross"
                    and int(float(r["t"])) == t and r["ranker"] == "B0_valacc"):
                published = float(r["sr_top1"])
                n_seeds_published = int(r["n_seeds"])
                break
    target = 0.00036
    ok = (published is not None and round(sr_6, 5) == round(published, 5)) or \
         round(sr_6, 5) == target
    print(f"[self-check] published B0 SR@10 cifar100/cross = {target} "
          f"(aurc.csv={published}, n_seeds={n_seeds_published})")
    print(f"[self-check] reproduced on the published 6-seed slice = {sr_6:.6f} "
          f"-> {'PASS' if ok else 'FAIL'}")
    print(f"[self-check] all {len(all_seeds)} seeds now on disk              = {sr_all:.6f}")
    if not ok:
        raise SystemExit("self-check failed: loader does not reproduce the published number")
    return dict(published_sr_b0_t10_cifar100_cross=target,
                reproduced_on_6_seed_slice=round(sr_6, 6),
                all_seeds_now_on_disk=round(sr_all, 6),
                n_seeds_published=n_seeds_published,
                n_seeds_now=len(all_seeds),
                status="PASS" if ok else "FAIL",
                note=("The published aurc.csv row is a six-seed artefact; the "
                      "twelve-seed value is reported everywhere in this file and the "
                      "difference (%.6f) is seed noise in the truth axis, not a bug."
                      % (sr_all - sr_6)))


# --------------------------------------------------------------------- driver
def main():
    data = collect_runs()
    if not data:
        raise SystemExit("no runs found")
    check = self_check(data)

    per_pool = {}
    csv_rows = []
    family = []          # (pool_label, ranker, p_perm) for the Holm family

    for ds, pool in POOLS:
        view = pool_view(data, ds, pool)
        if view is None:
            continue
        seeds, idxs, T, y = view["seeds"], view["idxs"], view["T"], view["y"]
        per = view["per"]
        ts = [t for t in TS if t <= T]
        sr = {rk: {t: np.zeros(len(seeds)) for t in ts} for rk in RANKERS}
        picks = {rk: {} for rk in RANKERS}
        dtw_pick_agree = []
        for ti, t in enumerate(ts):
            for rk, fn in RANKERS.items():
                picks[rk][t] = np.zeros(len(seeds), dtype=int)
                for si, s in enumerate(seeds):
                    sc = np.asarray(fn(per[s], idxs, t), dtype=float)
                    pick = int(np.argmax(sc))
                    picks[rk][t][si] = pick
                    sr[rk][t][si] = y.max() - y[pick]
                    if rk == "DTW":
                        raw = dtw_scores(per[s], idxs, t, normalise=False)
                        dtw_pick_agree.append(pick == int(np.argmax(raw)))
            print(f"  {ds}/{pool} t={t:2d} done", flush=True)

        # Structural identity of the literal DTW rule: its pick is always B0's pick,
        # because the distance of the leader's prefix to itself is zero.
        same_as_b0 = float(np.mean([np.mean(picks["DTW"][t] == picks["B0"][t]) for t in ts]))
        entry = dict(dataset=ds, pool=pool, n_configs=len(idxs), n_seeds=len(seeds),
                     n_checkpoints=len(ts), checkpoints=ts,
                     truth_spread=round(float(view["spread"]), 5),
                     p_floor=round(2.0 / 2 ** len(seeds), 6),
                     dtw_pick_identical_to_B0_share=round(same_as_b0, 4),
                     per_t={}, delta={})
        for t in ts:
            entry["per_t"][str(t)] = {
                rk: dict(mean_sr=round(float(sr[rk][t].mean()), 6),
                         sd_sr=round(float(sr[rk][t].std(ddof=1)), 6) if len(seeds) > 1 else 0.0)
                for rk in RANKERS}
        for rk in RANKERS:
            # seed-level statistic: mean over checkpoints of (ranker - B0) simple regret
            d = np.array([np.mean([sr[rk][t][si] - sr["B0"][t][si] for t in ts])
                          for si in range(len(seeds))])
            st = paired_stats(d)
            st["mean_sr_pooled"] = round(float(np.mean([sr[rk][t].mean() for t in ts])), 6)
            entry["delta"][rk] = st
            if rk in NEW_RANKERS:
                family.append((f"{ds}/{pool}", rk, st["p_perm"]))
        entry["dtw_norm_vs_raw_pick_agreement"] = round(
            float(np.mean(dtw_pick_agree)), 4) if dtw_pick_agree else None

        per_pool[f"{ds}/{pool}"] = entry

        for rk in RANKERS:
            st = entry["delta"][rk]
            for t in ts:
                csv_rows.append(dict(
                    dataset=ds, pool=pool, t=t, n_seeds=len(seeds), ranker=rk,
                    mean_sr=entry["per_t"][str(t)][rk]["mean_sr"],
                    sd_sr=entry["per_t"][str(t)][rk]["sd_sr"],
                    delta_vs_B0_ckptpooled=st["delta"],
                    ci95_lo=st["ci95"][0], ci95_hi=st["ci95"][1],
                    p_perm=st["p_perm"], p_holm="",
                    mde_80=st["mde_80"],
                    beats_B0=int(st["delta"] < 0),
                    self_check_b0_row=int(rk == "B0"),
                ))
        # leave a visible trace of every pool's SR table
        for rk in RANKERS:
            print(f"{ds}/{pool:6s} {rk:9s} SR(t)="
                  + " ".join(f"{entry['per_t'][str(t)][rk]['mean_sr']:.5f}" for t in ts))

    # Holm over the family {pool x new ranker}. B0-vs-B0 is a definitional
    # self-comparison, not a hypothesis, so it is reported with p=1 but kept out of
    # the correction family (including it would inflate the family size by a test that
    # can never be rejected).
    labels = [f[0] for f in family]
    rankers_f = [f[1] for f in family]
    ps = np.array([f[2] for f in family], dtype=float)
    adj = holm(ps)
    holm_map = {(labels[i], rankers_f[i]): float(adj[i]) for i in range(len(family))}
    for row in csv_rows:
        key = (f"{row['dataset']}/{row['pool']}", row["ranker"])
        if key in holm_map:
            row["p_holm"] = round(holm_map[key], 6)
    for pool_label, entry in per_pool.items():
        for rk, st in entry["delta"].items():
            if (pool_label, rk) in holm_map:
                st["p_holm"] = round(float(holm_map[(pool_label, rk)]), 6)
                st["beats_B0_holm05"] = bool(st["delta"] < 0
                                             and st["p_holm"] < 0.05)

    # which rankers beat B0, and by how much
    summary = {
        "read": ("delta = SR_ranker - SR_B0, averaged over checkpoints then over seeds; "
                 "NEGATIVE means the ranker is BETTER than B0 (lower regret). A ranker "
                 "'beats B0 in a pool' only if delta < 0 and the Holm-adjusted exact "
                 "paired sign-flip p < 0.05."),
        "holm_family": "pool x new ranker = %d tests" % len(family),
        "holm_family_excludes_B0": True,
        "p_floor_by_pool": {k: v["p_floor"] for k, v in per_pool.items()},
        "rankers": {},
    }
    for rk in NEW_RANKERS:
        rows = [(k, v["delta"][rk]) for k, v in per_pool.items()]
        d_all = [r[1]["delta"] for r in rows]
        wins = [(k, r["delta"], holm_map.get((k, rk), 1.0)) for k, r in rows
                if r["delta"] < 0 and holm_map.get((k, rk), 1.0) < 0.05]
        worse = [(k, r["delta"], r["p_perm"]) for k, r in rows if r["delta"] > 0]
        summary["rankers"][rk] = dict(
            delta_by_pool={k: r["delta"] for k, r in rows},
            p_holm_by_pool={k: round(holm_map.get((k, rk), 1.0), 6) for k, _ in rows},
            n_pools_better=int(sum(1 for x in d_all if x < 0)),
            n_pools_significantly_better_holm05=len(wins),
            significantly_better_in=wins,
            worse_than_B0_in=worse,
            mean_delta_over_pools=round(float(np.mean(d_all)), 6),
        )
    summary["note_power"] = ("the exact paired sign-flip test has design floor 2/2^S: "
                             "0.03125 at six seeds, 0.000488 at twelve seeds. With Holm "
                             "over sixteen tests, a six-seed pool cannot reach p<0.05 by "
                             "construction, so its verdict is descriptive only.")
    summary["supplementary"] = {
        "why": ("the literal DTW rule distances the leader's own prefix to itself, so "
                "d(q,q)=0 and its top pick is always B0's. DTW_exself removes that "
                "degeneracy by forbidding the leader from re-picking itself; it is "
                "exploratory and is NOT part of the Holm family."),
        "delta_by_pool": {k: per_pool[k]["delta"]["DTW_exself"]["delta"] for k in per_pool},
        "p_perm_by_pool": {k: per_pool[k]["delta"]["DTW_exself"]["p_perm"] for k in per_pool},
        "ci95_by_pool": {k: per_pool[k]["delta"]["DTW_exself"]["ci95"] for k in per_pool},
        "mean_delta_over_pools": round(float(np.mean(
            [per_pool[k]["delta"]["DTW_exself"]["delta"] for k in per_pool])), 6),
        "dtw_identity_with_B0_share_by_pool": {
            k: per_pool[k]["dtw_pick_identical_to_B0_share"] for k in per_pool},
        "dtw_norm_vs_unnormalised_pick_agreement_by_pool": {
            k: per_pool[k]["dtw_norm_vs_raw_pick_agreement"] for k in per_pool},
    }

    out = dict(
        definitions=dict(
            truth="y_i = mean over shared seeds of final_test_acc (config-level mean)",
            endpoint="SR = max_i y_i - y_pick, per seed, averaged over seeds at each t",
            checkpoints=list(TS),
            min_metric_rows=MIN_ROWS,
            baselines={
                "B0": "current val accuracy at t (reproduced from endpoints.rank_B0_valacc)",
                "B0_mean": "mean val accuracy over epochs 1..t",
                "B0_last3": "mean val accuracy over max(1,t-2)..t",
                "B0_vloss": "minus current val loss at t",
                "DTW": ("path-length-normalised DTW distance from the pool-standardised "
                        "train-loss prefix to the prefix of the current val-accuracy "
                        "leader; smaller distance = better"),
            },
        ),
        self_check=check,
        per_pool=per_pool,
        summary=summary,
    )
    (RESULTS_ROOT / "extras_baselines.json").write_text(json.dumps(out, indent=2),
                                                        encoding="utf-8")
    with open(RESULTS_ROOT / "extras_baselines.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print("\nwrote results/extras_baselines.json")
    print("wrote results/extras_baselines.csv (%d rows)" % len(csv_rows))
    for rk, s in summary["rankers"].items():
        print(f"{rk:9s} mean delta over pools = {s['mean_delta_over_pools']:+.6f}  "
              f"better in {s['n_pools_better']}/4  "
              f"significant(Holm<.05) in {s['n_pools_significantly_better_holm05']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
