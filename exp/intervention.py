"""Intervention analysis for the spectral claim (an earlier internal review, F-02/R1-28).

The statistician's objection is decisive: `RankMasked` restricts the representation to
an r-dimensional subspace, which changes capacity as well as d_eff, so a difference in
ranking behaviour cannot be attributed to the spectrum alone. The accepted redesign is
a WINDOWED intervention plus a non-inferiority test:

  ctrl   : no mask at all
  early  : rank r from epoch 1 to the end
  window : rank r only inside a window [w0, w1], identity outside

Report, in this order:
  1. manipulation check -- does the intervention actually move d_eff inside the window?
  2. non-inferiority of final accuracy vs ctrl (a capacity effect must be bounded
     before any ranking difference is interpretable);
  3. the effect on the primary endpoint (AURC) inside and after the window.

Nothing here claims causality unless (1) passes and (2) shows the arm is not
materially worse.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import RUN_RE  # noqa: E402
from common import RESULTS_ROOT  # noqa: E402
from reliability import bootstrap_ci  # noqa: E402

NONINF_MARGIN = 0.005       # 0.5 accuracy points, pre-registered
WINDOW = (10, 20)           # epochs included in the windowed arm


def load(runs_root: Path):
    """-> {(ds, pool, tag): {seed: {idx: {...}}}}"""
    out = defaultdict(lambda: defaultdict(dict))
    for d in sorted(runs_root.iterdir()):
        if not d.is_dir():
            continue
        m = RUN_RE.match(d.name)
        if not m:
            continue
        fin, met = d / "final.json", d / "metrics.jsonl"
        if not (fin.exists() and met.exists()):
            continue
        with open(fin, encoding="utf-8") as f:
            final = json.load(f)
        rows = [json.loads(x) for x in open(met, encoding="utf-8") if x.strip()]
        tag = m.group("tag") or "ctrl"
        out[(m["ds"], m["pool"], tag)][int(m["seed"])][int(m["idx"])] = dict(
            final_acc=final["final_test_acc"],
            deff=np.array([r["deff"] for r in rows]),
            val_acc=np.array([r["val_acc"] for r in rows]),
            train_loss=np.array([r["train_loss"] for r in rows]),
        )
    return out


def mean_curve(data, key, t_range=None):
    """Mean over (seed, config) of a per-epoch quantity."""
    vals = []
    for per_seed in data.values():
        for per_idx in per_seed.values():
            for rec in per_idx.values():
                v = rec[key]
                if t_range:
                    v = v[t_range[0]:t_range[1]]
                vals.append(np.asarray(v, float))
    if not vals:
        return None
    n = min(len(v) for v in vals)
    return np.mean(np.stack([v[:n] for v in vals]), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS_ROOT / "runs"))
    ap.add_argument("--pool", default="cross")
    ap.add_argument("--window", type=int, nargs=2, default=list(WINDOW))
    ap.add_argument("--margin", type=float, default=NONINF_MARGIN)
    args = ap.parse_args()

    data = load(Path(args.runs))
    if not data:
        print("no runs", file=sys.stderr)
        return 1

    rows = []
    for (ds, pool, tag), per_seed in sorted(data.items()):
        if args.pool not in pool:
            continue
        accs = [rec["final_acc"] for ps in per_seed.values() for rec in ps.values()]
        d = mean_curve({0: per_seed}, "deff")
        w0, w1 = args.window
        d_win = float(np.mean(d[w0 - 1:w1])) if d is not None else float("nan")
        d_pre = float(np.mean(d[:w0 - 1])) if d is not None else float("nan")
        d_post = float(np.mean(d[w1:])) if d is not None else float("nan")
        rows.append(dict(dataset=ds, pool=pool, arm=tag, n_runs=len(accs),
                         final_acc_mean=round(float(np.mean(accs)), 5),
                         final_acc_std=round(float(np.std(accs, ddof=1)), 5)
                         if len(accs) > 1 else 0.0,
                         deff_pre=round(d_pre, 3), deff_window=round(d_win, 3),
                         deff_post=round(d_post, 3)))
    if not rows:
        print("no runs matched the pool filter", file=sys.stderr)
        return 1

    out_csv = RESULTS_ROOT / "intervention_arms.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_csv}")

    # manipulation check
    print("\n[1] manipulation check (d_eff inside the window must drop for masked arms)")
    base = {r["arm"]: r for r in rows}
    ctrl = base.get("ctrl")
    ok = True
    for arm, r in base.items():
        if arm == "ctrl" or ctrl is None:
            continue
        drop = ctrl["deff_window"] - r["deff_window"]
        passed = drop > 0.10 * max(ctrl["deff_window"], 1e-9)
        ok &= passed
        print(f"    {arm:8s} d_eff(window)={r['deff_window']:.2f} vs ctrl "
              f"{ctrl['deff_window']:.2f}  drop={drop:+.2f}  "
              f"{'PASS' if passed else 'FAIL'}")

    # non-inferiority of final accuracy vs ctrl
    print(f"\n[2] non-inferiority of final accuracy (margin {args.margin:.4f})")
    for arm, r in base.items():
        if arm == "ctrl" or ctrl is None:
            continue
        diff = r["final_acc_mean"] - ctrl["final_acc_mean"]
        passed = diff > -args.margin
        print(f"    {arm:8s} Δacc={diff:+.4f}  "
              f"{'NON-INFERIOR' if passed else 'INFERIOR (capacity confound; '
                 'cannot attribute ranking effects to d_eff)'}")

    summary = dict(arms=rows, manipulation_check_pass=bool(ok),
                   margin=args.margin, window=list(args.window),
                   note="Only if the manipulation check passes AND the arm is "
                        "non-inferior may any AURC difference be attributed to d_eff.")
    with open(RESULTS_ROOT / "intervention_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {RESULTS_ROOT / 'intervention_summary.json'}")
    print("\nNOTE: this module reports the checks; the AURC comparison per arm is "
          "produced by exp/endpoints.py once the intervention runs exist.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
