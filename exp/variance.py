"""Variance decomposition of final accuracy: how much of the spread is signal?

Identifiability is not only about the test set; it is also about seed noise. If the
between-configuration spread is comparable to the within-configuration (seed) spread,
then the ranking of configurations is not resolved even with an infinitely large test set.

Reported per pool:
  n_configs, n_seeds
  between_sd   : standard deviation of the per-configuration mean accuracies
  within_sd    : pooled standard deviation of accuracies around their configuration mean
  icc          : between variance / (between + within)  (intraclass correlation)
  noise_ratio  : within_sd / top1_gap   (>1 means the seed noise exceeds the winner gap)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import RUN_RE  # noqa: E402
from common import RESULTS_ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS_ROOT / "runs"))
    args = ap.parse_args()

    accs = {}
    root = Path(args.runs)
    for d in sorted(root.iterdir()):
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
        accs.setdefault((m["ds"], pool), {}).setdefault(int(m["idx"]), []).append(
            float(final["final_test_acc"]))

    rows = []
    for (ds, pool), per in sorted(accs.items()):
        complete = {i: v for i, v in per.items() if len(v) >= 2}
        if len(complete) < 3:
            continue
        S = min(len(v) for v in complete.values())
        allv = np.array([complete[i][:S] for i in sorted(complete)])  # [M, S]
        means = allv.mean(axis=1)
        grand = allv.mean()
        # balanced one-way random effects: between variance and within variance
        m = len(means)
        between_var = float(np.sum((means - grand) ** 2) / max(1, m - 1))   # = MSB / S
        within_var = float(np.sum((allv - means[:, None]) ** 2) / max(1, m * (S - 1)))  # MSW
        between_sd = float(np.sqrt(max(between_var, 0.0)))
        within_sd = float(np.sqrt(max(within_var, 0.0)))
        # ICC from the one-way random-effects ANOVA. an earlier round: the old expression was
        # between_var/(between_var+within_var) with between_var = MSB/S, whose expectation
        # is sigma_b^2 + sigma_w^2/S, so it overstates the ICC monotonically (it reported
        # 0.98-0.999 even where the seeds are visibly noisy). The unbiased estimator is
        # sigma_b^2 = (MSB - MSW)/S = between_var - within_var/S, truncated at zero.
        sigma2_b = max(0.0, between_var - within_var / max(1, S))
        icc = (sigma2_b / (sigma2_b + within_var)
               if (sigma2_b + within_var) > 0 else float("nan"))
        srt = np.sort(means)[::-1]
        top1_gap = float(srt[0] - srt[1]) if m > 1 else float("nan")
        rows.append(dict(dataset=ds, pool=pool, n_configs=m, n_seeds=S,
                         between_sd=round(between_sd, 5),
                         within_sd=round(within_sd, 5),
                         icc=round(icc, 4),
                         top1_gap=round(top1_gap, 5),
                         noise_ratio=round(within_sd / top1_gap, 2)
                         if top1_gap > 1e-9 else None))

    if not rows:
        print("need >=3 configs with >=2 seeds", file=sys.stderr)
        return 1
    with open(RESULTS_ROOT / "variance.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(json.dumps(rows, indent=2))
    print("\nreading: noise_ratio > 1 means the seed-level standard deviation is larger "
          "than the top-1/top-2 gap, so the winner is not resolved even with an "
          "infinite test set; low icc means most of the spread is seed noise.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
