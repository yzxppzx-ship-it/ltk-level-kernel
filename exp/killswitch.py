"""Kill-switch: is the current pool capable of showing a rank reversal at all?

an earlier internal review (R2-04) warned that the `cross` pool may be dead a SECOND time: the
"marathoner" configurations all use augmentation, and at 40 epochs augmentation appears
to LOWER final accuracy on this setup, so they may end worse than the sprinters instead
of better -- which leaves no crossover and no testable ranking hypothesis.

The switch triggers as soon as the first marathoner configuration has finished. It
compares each completed configuration's early (t=EARLY) validation ranking against its
final ranking and reports:

  * rho_cross  -- fraction of pairs ordered against the final ordering, at t=EARLY
  * the direction of every marathoner vs the sprinter mean
  * a verdict: ALIVE / DEAD / UNDECIDED

DEAD means: no marathoner is better at the end, OR the early ordering already agrees
with the final ordering on every pair. In that case expanding this pool cannot test the
hypothesis and the study should be rewritten as a measurement/negative result rather
than scaled up.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import RUN_RE  # noqa: E402
from common import RESULTS_ROOT  # noqa: E402
from kendall_ref import kendall_b  # noqa: E402

# configurations 0-5 are sprinters/middle, 6-11 are marathoners (see exp/pool.py)
MARATHONERS = set(range(6, 12))
SPRINTERS = set(range(0, 6))


def load(runs_root: Path, t_early=10):
    recs = {}
    for d in sorted(Path(runs_root).iterdir()):
        if not d.is_dir():
            continue
        m = RUN_RE.match(d.name)
        fin, met = d / "final.json", d / "metrics.jsonl"
        if not (m and fin.exists() and met.exists()):
            continue
        with open(fin, encoding="utf-8") as f:
            final = json.load(f)
        rows = [json.loads(x) for x in open(met, encoding="utf-8") if x.strip()]
        if len(rows) < t_early:
            continue
        tag = m.group("tag")
        pool = m["pool"] + (f"_{tag}" if tag else "")
        recs.setdefault((m["ds"], pool), {}).setdefault(int(m["idx"]), {})[int(m["seed"])] = dict(
            final=float(final["final_test_acc"]),
            early=float(rows[t_early - 1]["val_acc"]),
        )
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS_ROOT / "runs"))
    ap.add_argument("--t-early", type=int, default=10)
    args = ap.parse_args()

    recs = load(Path(args.runs), args.t_early)
    verdicts = []
    for (ds, pool), per_idx in sorted(recs.items()):
        means = {i: dict(final=np.mean([v["final"] for v in s.values()]),
                         early=np.mean([v["early"] for v in s.values()]),
                         n=len(s))
                 for i, s in per_idx.items()}
        idxs = sorted(means)
        if len(idxs) < 3:
            verdicts.append((ds, pool, "UNDECIDED", f"only {len(idxs)} configs"))
            continue

        # rho_cross at t_early
        pairs = cross = 0
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                ia, ib = idxs[a], idxs[b]
                pairs += 1
                if (means[ia]["final"] > means[ib]["final"]) != (means[ia]["early"] > means[ib]["early"]):
                    cross += 1
        rho = cross / max(1, pairs)

        spr = [means[i]["final"] for i in idxs if i in SPRINTERS]
        mar = [means[i]["final"] for i in idxs if i in MARATHONERS]
        n_mar = len(mar)
        best_mar = max(mar) if mar else float("nan")
        spr_mean = float(np.mean(spr)) if spr else float("nan")
        best_spr = max(spr) if spr else float("nan")

        if n_mar == 0:
            verdict = "UNDECIDED"
            why = "no marathoner configuration finished yet"
        elif rho == 0:
            verdict = "DEAD"
            why = (f"rho_cross=0: at t={args.t_early} the ordering already equals the final "
                   f"ordering; best marathoner {best_mar:.4f} vs best sprinter {best_spr:.4f}")
        elif best_mar <= spr_mean:
            verdict = "DEAD"
            why = (f"crossover exists ({rho:.2f}) but no marathoner ends above the sprinter "
                   f"mean ({best_mar:.4f} <= {spr_mean:.4f})")
        else:
            verdict = "ALIVE"
            why = (f"rho_cross={rho:.2f}; best marathoner {best_mar:.4f} > sprinter mean "
                   f"{spr_mean:.4f}")

        print(f"\n=== {ds}/{pool}: {verdict}")
        print(f"    {why}")
        print(f"    configs: {[(i, round(means[i]['final'], 4), round(means[i]['early'], 4), means[i]['n']) for i in idxs]}")
        print(f"    kendall(t={args.t_early} ranking, final ranking) = "
              f"{kendall_b([means[i]['early'] for i in idxs], [means[i]['final'] for i in idxs]):.3f}")
        verdicts.append((ds, pool, verdict, why))

    out = RESULTS_ROOT / "killswitch.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump([dict(dataset=d, pool=p, verdict=v, reason=r) for d, p, v, r in verdicts],
                  f, indent=2)
    print(f"\nwrote {out}")
    if any(v == "DEAD" for _, _, v, _ in verdicts):
        print("\nVERDICT: DEAD POOL -> per internal review R2-04, stop expanding this pool and "
              "rewrite the study as a measurement/negative result (see paper/claims.md).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
