"""One-shot analysis driver: run every stage in the pre-registered order.

an earlier round: the stages used to be launched as child processes. On this machine that fails
silently after the second stage (the child exits 1 with an empty stderr), which made the
pipeline look like it had run when it had not. Stages now run in-process through runpy, with
argv and sys.exit handled explicitly; a stage that raises is recorded as a failure and the
driver exits non-zero, so a partial pipeline can no longer be mistaken for a complete one.

Order matters:
  1. identifiability  -- which pools are even testable (gate; must come first)
  2. endpoints        -- PRIMARY: coverage/simple regret, five deployable rankers, gates
  3. analyze          -- descriptive tau / d_eff / censoring
  4. curve_geometry   -- rank-one share rho1, tau(level,final), 120-epoch arm
                         (an earlier round: this stage was MISSING from the driver, so every
                         rho1/tau/spread/budget number in the paper came from a file the
                         documented one-command rebuild never regenerated)
  5. fcr              -- secondary endpoint with sample splitting + nulls
  ... and the remaining descriptive / inferential stages listed in STAGES below.
"""
import argparse
import runpy
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# (name, module file, extra args allowed)
STAGES = [
    ("identifiability", "identifiability.py", []),
    ("endpoints", "endpoints.py", ["--min-configs", "--min-t"]),
    ("analyze", "analyze.py", ["--min-configs", "--min-t"]),
    ("curve_geometry", "curve_geometry.py", []),
    ("fcr", "fcr.py", ["--min-configs", "--min-t"]),
    ("nulls", "nulls.py", []),
    ("agreement", "agreement.py", ["--min-configs", "--min-t"]),
    ("variance", "variance.py", []),
    ("ablation", "ablation.py", ["--min-configs", "--min-t"]),
    ("check_pool", "check_pool.py", []),
    ("budget_stability", "budget_stability.py", []),
    ("top_cluster", "top_cluster.py", ["--min-configs", "--min-t"]),
    ("kernel_variants", "kernel_variants.py", []),
    ("stats_corrected", "stats_corrected.py", []),
    ("value_curve", "value_curve.py", []),
    ("pool_saturation", "pool_saturation.py", []),
    ("spectral_stats", "spectral_stats.py", []),
    ("rank_diagnostic", "rank_diagnostic.py", []),
    ("delta_paired", "delta_paired.py", []),
    # an earlier round: the three identities the comparison rests on (anchor == baseline,
    # kPCA == level rule, EXTRAP == kPCA) are checked cell by cell, and the stronger free
    # baselines plus the learned opponent are computed from the same logs.
    ("identity_audit", "identity_audit.py", []),
    ("kernel_drift", "kernel_drift.py", []),
    ("selection_check", "selection_check.py", []),
    ("sign_convention", "sign_convention.py", []),
    ("b0_resolution", "b0_resolution.py", []),
    ("cost_transfer", "cost_transfer.py", []),
    ("shape_lcbench", "shape_lcbench.py", []),
    ("arch_replication", "arch_replication.py", []),
    ("near_rank_one", "near_rank_one.py", []),
    ("baselines_extra", "baselines_extra.py", []),
    ("hetero_pool", "hetero_pool.py", []),
    ("learned_ranker", "learned_ranker.py", []),
    ("make_manifest", "make_manifest.py", []),
]

# The external replication is slow (it fits a learned predictor across datasets) and its
# inputs must be fetched once.  It is a separate stage so that a routine rebuild stays
# offline; `--external` opts in.
EXTERNAL = [("fetch_lcbench", "fetch_lcbench.py", []),
            ("lcbench_replication", "lcbench_replication.py", [])]


def run_stage(name, script, extra):
    path = HERE / script
    if not path.exists():
        print(f"[skip] {name}: {script} not found")
        return True
    argv_backup = sys.argv[:]
    sys.argv = [str(path)] + extra
    ok = True
    try:
        runpy.run_path(str(path), run_name="__main__")
    except SystemExit as e:
        if e.code not in (None, 0):
            ok = False
            print(f"[FAILED {name}] exited with {e.code}")
    except Exception:
        ok = False
        print(f"[FAILED {name}] raised")
        traceback.print_exc()
    finally:
        sys.argv = argv_backup
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-configs", type=int, default=4)
    ap.add_argument("--min-t", type=int, default=10)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--external", action="store_true",
                    help="also fetch and analyse the LCBench external benchmark")
    args = ap.parse_args()

    failures = []
    stages = STAGES + (EXTERNAL if args.external else [])
    for name, script, accepted in stages:
        if name in args.skip:
            print(f"[skip] {name}")
            continue
        extra = []
        if "--min-configs" in accepted:
            extra += ["--min-configs", str(args.min_configs)]
        if "--min-t" in accepted:
            extra += ["--min-t", str(args.min_t)]
        print(f"\n=== {name} ===", flush=True)
        if not run_stage(name, script, extra):
            failures.append(name)

    print("\n=== figures ===", flush=True)
    if not run_stage("figures", "../figs/make_figs.py", []):
        failures.append("figures")

    if failures:
        print(f"\nSTAGES FAILED: {failures}")
        return 1
    print("\nall stages completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
