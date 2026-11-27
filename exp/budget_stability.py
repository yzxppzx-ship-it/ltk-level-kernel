"""Budget stability: is the 40-epoch final ranking the same as a 120-epoch one?

The Threats section of the paper admits that a 40-epoch budget may not be converged, in
which case part of the observed ranking volatility reflects convergence speed rather than
a property of the pool. This script answers the question directly: for the same
configurations and seeds, compare the final ranking at the short budget with the final
ranking at the long budget.

It expects two tagged runs of the same pool (e.g. tag "" = 40 epochs, tag "ep120" =
120 epochs). For each pair it reports:
  * Kendall tau between the two final rankings (config-mean accuracy),
  * how many top-1 winners change,
  * the per-configuration accuracy shift.

A low tau means the ground truth itself is budget-dependent, which strengthens the
identifiability argument rather than weakening it: the "final" ordering an early-selection
method is scored against is itself a function of when you stop.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import RUN_RE  # noqa: E402
from common import RESULTS_ROOT  # noqa: E402
from kendall_ref import kendall_b  # noqa: E402


def load(runs_root: Path):
    """-> {(ds, pool, tag): {idx: {seed: final_acc}}}"""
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
        tag = m.group("tag") or "short"
        out[(m["ds"], m["pool"], tag)][int(m["idx"])][int(m["seed"])] = float(
            final["final_test_acc"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS_ROOT / "runs"))
    ap.add_argument("--short-tag", default="short")
    ap.add_argument("--long-runs", default=str(RESULTS_ROOT / "budget_runs"),
                    help="separate directory holding the long-budget runs")
    ap.add_argument("--long-tag", default="ep120")
    args = ap.parse_args()

    data = load(Path(args.runs))
    long_data = load(Path(args.long_runs))
    for k, v in long_data.items():
        ds, pool, _tag = k
        data[(ds, pool, args.long_tag)].update(v)
    groups = defaultdict(dict)      # (ds,pool) -> tag -> {idx: mean acc}
    for (ds, pool, tag), per in data.items():
        groups[(ds, pool)][tag] = {i: float(np.mean(list(v.values())))
                                   for i, v in per.items() if v}

    rows, found = [], False
    for (ds, pool), by_tag in sorted(groups.items()):
        if args.short_tag not in by_tag or args.long_tag not in by_tag:
            continue
        found = True
        short, long_ = by_tag[args.short_tag], by_tag[args.long_tag]
        common = sorted(set(short) & set(long_))
        if len(common) < 3:
            print(f"{ds}/{pool}: only {len(common)} common configs, skipped")
            continue
        a = [short[i] for i in common]
        b = [long_[i] for i in common]
        tau = kendall_b(a, b)
        top_short = common[int(np.argmax(a))]
        top_long = common[int(np.argmax(b))]
        shifts = {i: round(long_[i] - short[i], 4) for i in common}
        rows.append(dict(dataset=ds, pool=pool, n_configs=len(common),
                         tau_short_vs_long=round(tau, 4),
                         winner_short=top_short, winner_long=top_long,
                         winner_changed=bool(top_short != top_long),
                         mean_shift=round(float(np.mean(list(shifts.values()))), 4),
                         shifts=shifts))
        print(f"{ds}/{pool}: tau={tau:+.3f} winner {top_short}->{top_long} "
              f"changed={top_short != top_long} mean shift {rows[-1]['mean_shift']:+.4f}")

    if not rows:
        print(f"need runs with tags '{args.short_tag}' and '{args.long_tag}'",
              file=sys.stderr)
        return 1
    # the free baseline's regret under each budget (cited in the budget subsection).
    import numpy as _np
    raw = {}
    for (ds, pool, tag), per in data.items():
        raw[(ds, pool, tag)] = per
    # data holds only final accuracies; the checkpoint-10 validation accuracy lives in the
    # metrics files, so recompute it here from the same artifacts.
    import json as _json
    def _regret(ds, pool, tag):
        from common import RESULTS_ROOT as _R
        import glob as _g, os as _os
        pat = str(_R / "runs" / f"{ds}_{pool}_*") if tag == args.short_tag else str(_R / "budget_runs" / f"{ds}_{pool}_*")
        by = {}
        for d in _g.glob(pat):
            f, fin = _os.path.join(d, "metrics.jsonl"), _os.path.join(d, "final.json")
            if not (_os.path.exists(f) and _os.path.exists(fin)):
                continue
            parts = _os.path.basename(d).split("_")
            idx = int(parts[2])
            rowsj = [_json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
            by.setdefault(idx, []).append((rowsj[9]["val_acc"] if len(rowsj) > 9 else _np.nan,
                                           _json.load(open(fin, encoding="utf-8"))["final_test_acc"]))
        if len(by) < 2:
            return None
        ids = sorted(by)
        at10 = _np.array([_np.nanmean([a for a, _ in by[i]]) for i in ids])
        fin = _np.array([_np.mean([b for _, b in by[i]]) for i in ids])
        pick = int(_np.nanargmax(at10))
        return float(fin.max() - fin[pick])
    for row in rows:
        ds, pool = row["dataset"], row["pool"]
        row["b0_top1_regret_short"] = (round(_regret(ds, pool, args.short_tag), 5)
                                       if _regret(ds, pool, args.short_tag) is not None else None)
        row["b0_top1_regret_long"] = (round(_regret(ds, pool, args.long_tag), 5)
                                      if _regret(ds, pool, args.long_tag) is not None else None)

    out = RESULTS_ROOT / "budget_stability.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nwrote {out}")
    print("reading: tau near 1 means the ranking is budget-stable and the 40-epoch "
          "ground truth is safe; a low tau means the target itself depends on the "
          "budget, which strengthens the identifiability argument.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
