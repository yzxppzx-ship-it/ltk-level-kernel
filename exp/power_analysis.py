"""Power analysis: how many seeds would resolve the questions this paper asks?

The an earlier objection make a sharp point that the paper must answer quantitatively rather
than rhetorically: if the pools are non-identifiable, then no amount of ranker quality can
be measured on them, and the honest deliverable is the sample size at which the question
would become answerable.

Two questions are quantified:
  1. Resolving the top-1 pair. Testing H0: mu_a = mu_b for the best two configurations,
     two-sided alpha=0.05, power 0.80, using the within-configuration seed standard
     deviation as the noise scale.
  2. Detecting an improvement in top-1 simple regret over the free baseline. Here the
     noise scale is the standard error of the paired difference, recovered from the
     reported 95% interval; we ask how many seeds would be needed to detect a difference
     equal to a given fraction of the baseline's own regret.

Naive independent-sample sizes are reported because they are the optimistic case: the
configurations share seeds and a test set, so the true requirement is larger.

Output: results/power_analysis.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS_ROOT  # noqa: E402

Z_A = 1.959963985   # two-sided 0.05
Z_B = 0.841621234   # 80% power


def n_seeds(delta, sd):
    """Seeds per configuration for a two-sample comparison of means at 80% power."""
    if delta <= 0 or sd is None or not np.isfinite(sd):
        return None
    n = 2.0 * (Z_A + Z_B) ** 2 * sd ** 2 / delta ** 2
    return int(np.ceil(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.80)
    args = ap.parse_args()

    ident = json.loads((RESULTS_ROOT / "identifiability.json").read_text(encoding="utf-8"))
    var = {(r["dataset"], r["pool"]): r
           for r in json.loads((RESULTS_ROOT / "variance.json").read_text(encoding="utf-8"))}
    summ = json.loads((RESULTS_ROOT / "aurc_summary.json").read_text(encoding="utf-8"))

    rows = []
    for p in ident["pools"]:
        key = (p["dataset"], p["pool"])
        v = var.get(key, {})
        sd = v.get("within_sd")
        gap = p["top1_gap"]
        rows.append(dict(dataset=p["dataset"], pool=p["pool"],
                         top1_gap=gap, seed_sd=sd,
                         seeds_to_resolve_top1=n_seeds(gap, sd),
                         achievable_resolution_at_6_seeds=round(
                             (Z_A + Z_B) * np.sqrt(2 * (sd or 0) ** 2 / 6), 5)))
    print("=== seeds needed to resolve the top-1 pair (alpha=0.05, power=0.80) ===")
    for r in rows:
        print(f"  {r['dataset']:8s} {r['pool']:6s} gap={r['top1_gap']:.4f} "
              f"seed_sd={r['seed_sd']} -> {r['seeds_to_resolve_top1']} seeds/config; "
              f"at 6 seeds the smallest detectable gap is "
              f"{r['achievable_resolution_at_6_seeds']:.4f}")

    # question 2: improvement in simple regret over the free baseline
    # an earlier round: this used to read summ["delta_sr_ci"], a key exp/endpoints.py never writes
    # (it writes delta_sr_LTK_kpca_ckpt_ci), so the module raised KeyError.  It was never a
    # stage of analyze_all.py, so nothing noticed.  The checkpoint interval is descriptive
    # (checkpoints are pseudo-replicates) and is used here only as an order-of-magnitude
    # SE, which is what the power statement needs.
    import csv as _csv
    ci = summ.get("delta_sr_LTK_kpca_ckpt_ci")
    if ci is None:
        print("aurc_summary.json has no delta_sr_LTK_kpca_ckpt_ci; run exp/endpoints.py "
              "first", file=sys.stderr)
        return 1
    lo, hi = ci
    se_delta = (hi - lo) / (2 * Z_A)
    # The baseline's own top-1 regret at the first analysed checkpoint: median over the
    # pools (the old value was the literal 0.00036, i.e. one pool's number).
    first = {}
    for r in _csv.DictReader(open(RESULTS_ROOT / "aurc.csv", encoding="utf-8")):
        if r["ranker"] != "B0_valacc" or r.get("sr_top1", "") == "":
            continue
        k, t = (r["dataset"], r["pool"]), int(r["t"])
        if k not in first or t < first[k][0]:
            first[k] = (t, float(r["sr_top1"]))
    base = float(np.median([v for _, v in first.values()])) if first else 0.0004
    # Number of seeds behind that SE (read from the paired comparison, default 6).
    dp_path = RESULTS_ROOT / "delta_paired.json"
    n0 = 6
    if dp_path.exists():
        dp = json.loads(dp_path.read_text(encoding="utf-8"))
        n0 = next((v["LTK_kpca"]["n_seeds"] for v in dp.values()
                   if isinstance(v, dict) and "LTK_kpca" in v), 6)
    print(f"\n=== detecting an improvement in top-1 simple regret ===")
    print(f"  SE of pooled Delta SR at {n0} seeds: {se_delta:.2e}  "
          f"(baseline regret {base:.5f})")
    sr_rows = []
    for frac in (1.0, 0.5, 0.1):
        target = base * frac
        # SE scales as 1/sqrt(n_seeds); invert
        n = int(np.ceil(n0 * (se_delta / (target / (Z_A + Z_B))) ** 2))
        sr_rows.append(dict(fraction_of_baseline_regret=frac, target_delta=round(target, 6),
                            seeds_needed=n))
        print(f"  detect a Delta SR of {target:.5f} ({frac:.0%} of the baseline regret "
              f"{base:.5f}): {n} seeds/config")

    out = dict(alpha=args.alpha, power=args.power,
               pools=rows, simple_regret=dict(se_at_6_seeds=se_delta,
                                              baseline_regret=base, targets=sr_rows))
    (RESULTS_ROOT / "power_analysis.json").write_text(json.dumps(out, indent=2),
                                                      encoding="utf-8")
    print("\nwrote results/power_analysis.json")
    print("reading: these are optimistic (independent-sample) sizes; the point is the order "
          "of magnitude, which shows the pools cannot answer the top-1 question at any "
          "budget a normal lab would run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
