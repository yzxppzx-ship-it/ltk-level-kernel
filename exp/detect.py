"""Build the signal table and train/evaluate the breakdown detector.

Protocol (paper/protocol.md §3):
  * label        : will tau drop below tau0 within the next H checkpoints?
  * features     : W1..W6 (online-computable) + d_eff(t), delta d_eff (competing)
  * evaluation   : leave-one-pool-out (cross-pool transfer), AUC per fold
  * baselines    : d_eff-only model, single-signal W6-only model, full W model
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import build_groups, load_runs  # noqa: E402
from common import RESULTS_ROOT  # noqa: E402
from lpk import evaluate_rankers, paths_from_metrics  # noqa: E402
from signals import SIGNAL_NAMES, fit_detector, signal_row  # noqa: E402


def build_records(groups, min_t=10, stride=1, horizon=5, tau0=0.5, variant="R1_krr"):
    records = []
    for (ds, pool), per_seed in sorted(groups.items()):
        seeds = sorted(per_seed)
        idxs = sorted(per_seed[seeds[0]])
        T = min(min(len(r["rows"]) for r in per_seed[s].values()) for s in seeds)
        t_grid = list(range(min_t, T - horizon + 1, stride))
        for seed in seeds:
            rows = [per_seed[seed][i]["rows"] for i in idxs]
            P = np.stack([paths_from_metrics(r, "train_loss") for r in rows])
            acc = np.array([per_seed[seed][i]["final"]["final_test_acc"] for i in idxs])
            taus = {}
            for t in range(min_t, T + 1):
                rr = evaluate_rankers(P, acc, t, higher_better=True, variants=[variant])
                taus[t] = rr[variant]["tau"]
            for t in t_grid:
                fut = min(taus[u] for u in taus if t < u <= t + horizon)
                sig = signal_row(P, np.array([rows[i][t - 1]["val_acc"]
                                              for i in range(len(idxs))]), t)
                sig["deff"] = float(np.mean([rows[i][t - 1]["deff"] for i in range(len(idxs))]))
                sig["d_deff"] = float(np.mean([rows[i][t - 1]["deff"] - rows[i][max(0, t - 4)]["deff"]
                                               for i in range(len(idxs))]))
                records.append(dict(dataset=ds, pool=pool, seed=seed, t=t,
                                    tau=taus[t], tau_future=fut, signals=sig))
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS_ROOT / "runs"))
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--tau0", type=float, default=0.5)
    ap.add_argument("--min-configs", type=int, default=4)
    ap.add_argument("--out", default=str(RESULTS_ROOT))
    args = ap.parse_args()

    runs = load_runs(Path(args.runs))
    groups = build_groups(runs, args.min_configs)
    if not groups:
        print("no usable groups", file=sys.stderr)
        return 1
    records = build_records(groups, horizon=args.horizon, tau0=args.tau0)
    print(f"{len(records)} (pool, seed, t) records from {len(groups)} pools", flush=True)
    if not records:
        return 1

    import pandas as pd
    rows = []
    for r in records:
        row = dict(dataset=r["dataset"], pool=r["pool"], seed=r["seed"], t=r["t"],
                   tau=r["tau"], tau_future=r["tau_future"],
                   label=int(r["tau_future"] < args.tau0))
        row.update(r["signals"])
        rows.append(row)
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "signals.csv", index=False)
    print(f"wrote {out / 'signals.csv'} ({len(df)} rows, "
          f"positive rate {df['label'].mean():.3f})")

    results = {}
    if df["label"].nunique() > 1:
        results["full_W"] = fit_detector(df, SIGNAL_NAMES)
        results["deff_only"] = fit_detector(df, ["deff", "d_deff"])
        results["W6_only"] = fit_detector(df, ["W6_valmargin"])
        results["W_no_valmargin"] = fit_detector(
            df, [c for c in SIGNAL_NAMES if c != "W6_valmargin"])
    else:
        results["note"] = "single-class labels; detector not trained"
    with open(out / "detector.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: (v.get("auc_mean") if isinstance(v, dict) else v)
                      for k, v in results.items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
