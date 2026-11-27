"""Aggregate finished runs into the paper's core tables.

Outputs (all under results/, every number traceable to these CSVs):
  rank_reliability.csv : tau(t), regret(t), top3(t) per (dataset, pool, variant)
  deff_curve.csv       : d_eff(t) pooled over configs
  breakdown.csv        : per-seed t*_rank and t*_spec  -> decoupling analysis
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS_ROOT, read_jsonl  # noqa: E402
from lpk import evaluate_rankers, paths_from_metrics  # noqa: E402
from reliability import breakdown_time, collapse_time  # noqa: E402

RUN_RE = re.compile(r"^(?P<ds>.+)_(?P<pool>[^_]+)_(?P<idx>\d+)_s(?P<seed>\d+)"
                    r"(?:_(?P<tag>[A-Za-z0-9-]+))?$")


def load_runs(runs_root: Path):
    runs = {}
    for d in sorted(runs_root.iterdir()):
        if not d.is_dir():
            continue
        m = RUN_RE.match(d.name)
        if not m:
            continue
        rows = read_jsonl(d / "metrics.jsonl")
        fin_path = d / "final.json"
        if not rows or not fin_path.exists():
            continue
        with open(fin_path, encoding="utf-8") as f:
            final = json.load(f)
        tag = m.group("tag")
        pool_label = m["pool"] + (f"_{tag}" if tag else "")
        key = (m["ds"], pool_label, int(m["idx"]))
        runs.setdefault(key, {})[int(m["seed"])] = dict(rows=rows, final=final)
    return runs


def build_groups(runs, min_configs=4):
    """-> {(ds,pool): {seed: {idx: {...}}}} restricted to configs present for all seeds."""
    per = defaultdict(dict)
    for (ds, pool, idx), per_seed in runs.items():
        for seed, r in per_seed.items():
            per[(ds, pool, seed)][idx] = r

    groups = defaultdict(dict)
    for (ds, pool, seed), per_idx in per.items():
        groups[(ds, pool)][seed] = per_idx

    out = {}
    for key, per_seed in groups.items():
        common = set.intersection(*[set(v) for v in per_seed.values()])
        if len(common) < min_configs:
            continue
        out[key] = {s: {i: v for i, v in per_seed[s].items() if i in common}
                    for s in per_seed}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS_ROOT / "runs"))
    ap.add_argument("--min-t", type=int, default=10)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--tau0", type=float, default=0.5)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--min-configs", type=int, default=4)
    args = ap.parse_args()

    runs = load_runs(Path(args.runs))
    if not runs:
        print("no finished runs found", file=sys.stderr)
        return 1
    groups = build_groups(runs, args.min_configs)
    if not groups:
        print(f"no group has >= {args.min_configs} configs with all seeds", file=sys.stderr)
        return 1

    rel_rows, deff_rows, brk_rows = [], [], []
    for (ds, pool), per_seed in sorted(groups.items()):
        seeds = sorted(per_seed)
        idxs = sorted(per_seed[seeds[0]])
        T = min(min(r["rows"].__len__() for r in per_seed[s].values()) for s in seeds)
        t_grid = list(range(args.min_t, T + 1, args.stride))
        if t_grid[-1] != T:
            t_grid.append(T)

        def matrices(seed):
            rows = [per_seed[seed][i]["rows"] for i in idxs]
            P = np.stack([paths_from_metrics(r, "train_loss") for r in rows])
            acc = np.array([per_seed[seed][i]["final"]["final_test_acc"] for i in idxs])
            return P, acc, rows

        # ---- ranking reliability per variant ----
        for variant in ["R1_krr", "R2_kpca", "R3_anchor"]:
            for t in t_grid:
                taus, regs, tops = [], [], []
                for seed in seeds:
                    P, acc, _ = matrices(seed)
                    r = evaluate_rankers(P, acc, t, higher_better=True, variants=[variant])
                    taus.append(r[variant]["tau"])
                    regs.append(r[variant]["regret"])
                    tops.append(r[variant]["top3"])
                rel_rows.append(dict(dataset=ds, pool=pool, variant=variant, t=t,
                                     tau_mean=round(float(np.mean(taus)), 4),
                                     tau_std=round(float(np.std(taus, ddof=1)), 4),
                                     regret_mean=round(float(np.mean(regs)), 4),
                                     top3_mean=round(float(np.mean(tops)), 4),
                                     n_seeds=len(seeds)))

        # ---- d_eff curve ----
        for t in t_grid:
            vals = [per_seed[s][i]["rows"][t - 1]["deff"]
                    for s in seeds for i in idxs if t - 1 < len(per_seed[s][i]["rows"])]
            deff_rows.append(dict(dataset=ds, pool=pool, t=t,
                                  deff_mean=round(float(np.mean(vals)), 4),
                                  deff_std=round(float(np.std(vals, ddof=1)), 4)))

        # ---- per-seed breakdown times ----
        r1_tau_by_t = {}
        for r in rel_rows:
            if r["dataset"] == ds and r["pool"] == pool and r["variant"] == "R1_krr":
                r1_tau_by_t[r["t"]] = r["tau_mean"]
        for seed in seeds:
            P, acc, rows = matrices(seed)
            taus = {}
            for t in t_grid:
                rr = evaluate_rankers(P, acc, t, higher_better=True, variants=["R1_krr"])
                taus[t] = rr["R1_krr"]["tau"]
            dmean = {t: float(np.mean([rows[j][t - 1]["deff"] for j in range(len(idxs))
                                      if t - 1 < len(rows[j])]))
                     for t in t_grid}
            brk_rows.append(dict(dataset=ds, pool=pool, seed=seed,
                                 tau_final=r1_tau_by_t.get(T),
                                 t_rank_star=breakdown_time(taus, args.tau0, args.window),
                                 t_spec_star=collapse_time(dmean)))

    def write(path, rows):
        if not rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path} ({len(rows)} rows)")

    write(RESULTS_ROOT / "rank_reliability.csv", rel_rows)
    write(RESULTS_ROOT / "deff_curve.csv", deff_rows)
    write(RESULTS_ROOT / "breakdown.csv", brk_rows)

    # ---- C2 core statistic: is t*_rank related to t*_spec? ----
    from scipy.stats import spearmanr
    from reliability import partial_spearman

    def as_int(v):
        return None if v in ("", "None", None) else int(v)

    rank_obs = [as_int(r["t_rank_star"]) for r in brk_rows]
    spec_obs = [as_int(r["t_spec_star"]) for r in brk_rows]
    both = [(x, y, r["pool"]) for r, x, y in zip(brk_rows, rank_obs, spec_obs)
            if x is not None and y is not None]
    summary = dict(n_units=len(brk_rows),
                   n_rank_observed=sum(v is not None for v in rank_obs),
                   n_spec_observed=sum(v is not None for v in spec_obs),
                   n_paired=len(both))
    if len(both) >= 5:
        x = np.array([b[0] for b in both], float)
        y = np.array([b[1] for b in both], float)
        pools = sorted({b[2] for b in both})
        z = np.array([pools.index(b[2]) for b in both], float)
        rho, p_sp = spearmanr(x, y)
        prho, p_pr = partial_spearman(x, y, z)
        summary.update(spearman_rho=round(float(rho), 4), spearman_p=round(float(p_sp), 4),
                       partial_rho_given_pool=round(float(prho), 4),
                       partial_p_given_pool=round(float(p_pr), 4))
    with open(RESULTS_ROOT / "decoupling.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
