"""What early selection is worth: regret against the budget it saves.

The paper's title promises "worth", and the an earlier round outsider objection is right that the
manuscript only measured the cost (regret) and never the benefit (the fraction of the
training budget that deciding early saves). This script closes that gap from existing
artifacts: for every checkpoint it reports the top-1 regret of the free validation ranking
next to the fraction of the 40-epoch budget that checkpoint saves.

The trade-off is the object a practitioner actually faces: stop at epoch k and save
(40-k)/40 of the budget, at the cost of possibly keeping the wrong candidate.

Output: results/value_curve.json
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS_ROOT  # noqa: E402

CHOSEN = [5, 10, 15, 20, 25, 30, 35, 40]


def main():
    rows = list(csv.DictReader(open(RESULTS_ROOT / "aurc.csv", encoding="utf-8")))
    by = defaultdict(dict)
    for r in rows:
        if r["ranker"] != "B0_valacc":
            continue
        try:
            t = int(r["t"])
        except ValueError:
            continue
        by[(r["dataset"], r["pool"])][t] = float(r["sr_top1"])

    out = {}
    for (ds, pool), series in sorted(by.items()):
        T = max(series)
        points = []
        for t in sorted(series):
            if t not in CHOSEN and t != T:
                continue
            points.append(dict(t=t, regret=round(series[t], 6),
                               budget_saved=round(1.0 - t / T, 3)))
        out[f"{ds}/{pool}"] = dict(epochs_total=T, points=points,
                                   max_regret=round(max(series.values()), 6))
        print(f"{ds}/{pool} (T={T}):")
        for p in points:
            print(f"   stop at {p['t']:>2} ({100*p['budget_saved']:>3.0f}% saved) "
                  f"regret {p['regret']:.6f}")

    # the headline trade-off: the latest checkpoint that still saves half the budget
    summary = {}
    for key, entry in out.items():
        half = [p for p in entry["points"] if p["budget_saved"] >= 0.49]
        best = max(half, key=lambda p: p["t"]) if half else None
        summary[key] = dict(total_epochs=entry["epochs_total"],
                            regret_at_half_budget=None if best is None else best["regret"])
    out["_summary"] = summary
    print("\nhalf-budget decision points:", json.dumps(summary, indent=1))

    (RESULTS_ROOT / "value_curve.json").write_text(json.dumps(out, indent=2),
                                                   encoding="utf-8")
    print("\nwrote results/value_curve.json")
    print("reading: regret is what deciding early costs; budget saved is what it buys. A "
          "practitioner wants the largest budget saved whose regret is below their tolerance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
