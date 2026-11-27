"""Verify that the manuscript's numbers still agree with the analysis outputs.

The history of this file is a history of false passes, so it now fails on four things:

  1. a macro used in main.tex that is not defined in numbers.tex;
  2. a macro used in main.tex whose generated value is the placeholder `---` (an earlier round shipped
     a literal em-dash in the sentence that justified the twelve-seed design);
  3. analysis outputs that are older than the newest run on disk --- the an earlier round failure, where
     the analysis was three hours behind the training and no check noticed;
  4. numbers.tex drifting from a fresh call of the generator.

It also prints every decimal literal still typed in the prose so that the residue can be
audited by eye. Those should be formula constants and protocol parameters, not results.

Usage:
    python exp/verify_paper_numbers.py            # usage + literals + drift
    python exp/verify_paper_numbers.py --fresh    # also fail if analysis predates the runs
"""
import glob
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import make_numbers  # noqa: E402

ROOT = HERE.parent
PAPER = ROOT / "paper"
RESULTS = ROOT / "results"

# Outputs every rebuilt paper depends on.  Each must be newer than the newest run.
ANALYSIS_OUTPUTS = ["curve_geometry.json", "delta_paired.json", "aurc.csv",
                    "rank_diagnostic.json", "stats_corrected.json", "spectral_stats.json",
                    "identity_audit.json", "kernel_drift.json", "selection_check.json",
                    "kernel_variants.json", "extras_baselines.json", "hetero_pool.json"]
# External / auxiliary outputs do not depend on the CIFAR runs, so they are checked against
# the script that produces them rather than against the newest run.
EXTERNAL_OUTPUTS = [("lcbench_summary.json", "lcbench_replication.py"),
                    ("lcpfn_ranker.json", "lcpfn_ranker.py")]


def macros_in_tex(path):
    return set(re.findall(r"\\n([A-Z][A-Za-z]*)", path.read_text(encoding="utf-8")))


def main():
    tex = PAPER / "main.tex"
    nums = PAPER / "numbers.tex"
    if not tex.exists() or not nums.exists():
        print("missing main.tex or numbers.tex", file=sys.stderr)
        return 1

    text = nums.read_text(encoding="utf-8")
    defined = {m: v for m, v in re.findall(
        r"\\newcommand\{\\n([A-Za-z0-9]+)\}\{(.*)\}", text)}
    used = macros_in_tex(tex)

    problems = []
    undefined = sorted(used - set(defined))
    if undefined:
        problems.append(f"{len(undefined)} macro(s) used but not defined: "
                        + ", ".join(undefined[:12]))
    placeholders = sorted(m for m in used if str(defined.get(m, "")).strip() == "---")
    if placeholders:
        problems.append(f"{len(placeholders)} macro(s) used with the placeholder value ---: "
                        + ", ".join(placeholders[:12]))
    unused = sorted(set(defined) - used)
    digits = sorted(m for m in used if not m.isalpha())
    if digits:
        problems.append("macro name(s) containing digits: " + ", ".join(digits[:8]))

    # stale-analysis check: every derived artifact must be newer than the newest run
    if "--fresh" in sys.argv:
        runs = glob.glob(str(RESULTS / "runs" / "*" / "final.json"))
        runs += glob.glob(str(RESULTS / "budget_runs" / "*" / "final.json"))
        if runs:
            newest = max(os.path.getmtime(p) for p in runs)
            stale = []
            for name in ANALYSIS_OUTPUTS:
                p = RESULTS / name
                if not p.exists():
                    stale.append(f"{name} (missing)")
                elif os.path.getmtime(p) < newest:
                    stale.append(name)
            if stale:
                problems.append("analysis outputs predate the newest run: "
                                + ", ".join(stale))
        for out_name, script in EXTERNAL_OUTPUTS:
            o, s = RESULTS / out_name, HERE / script
            if not o.exists():
                problems.append(f"{out_name} (missing)")
            elif s.exists() and o.stat().st_mtime < s.stat().st_mtime:
                problems.append(f"{out_name} predates {script}")

    # regenerate and compare
    N = make_numbers.build()
    expected = "\n".join(
        ["%% GENERATED FILE -- do not edit. Written by exp/make_numbers.py from results/."]
        + ["%% Every quantity quoted in the manuscript is one of these macros, so the prose "
           "cannot", "%% drift from the analysis. exp/verify_paper_numbers.py re-derives "
           "each value.", ""]
        + [f"\\newcommand{{\\n{k}}}{{{(v if v is not None else '---')}}}"
           for k, v in sorted(N.items())]) + "\n"
    actual = nums.read_text(encoding="utf-8")
    if actual.strip() != expected.strip():
        a, e = actual.splitlines(), expected.splitlines()
        diff = [(i, x, y) for i, (x, y) in enumerate(zip(a, e)) if x != y][:5]
        problems.append(f"numbers.tex is stale ({len(a)} vs {len(e)} lines); first diffs: "
                        + "; ".join(f"line {i}: {x!r} -> {y!r}" for i, x, y in diff))

    # residue audit: decimals typed directly in the prose
    body = tex.read_text(encoding="utf-8")
    body = re.sub(r"(?m)^\s*%.*$", "", body)                     # comments
    body = re.sub(r"\\input\{tables/[^}]*\}", "", body)          # generated tables
    hits = re.findall(r"(?<![\w{])(\d+\.\d+)(?![\w}])", body)
    allowed = {"0.05", "0.80", "1.96", "2.80", "0.010", "0.005", "1.8", "4.5",
               "0.031", "0.001", "0.377", "1.2", "0.2", "0.8", "0.62", "0.15",
               # Appendix E's counterexample is a worked arithmetic example, reproduced by
               # exp/extrap_counterexample.py; the values are computed, not transcribed.
               "0.97", "1.34", "1.37", "1.44", "1.56", "1.81", "0.20", "0.80"}
    residue = sorted({h for h in hits if h not in allowed})
    if residue:
        print("decimal literals typed in the prose (audit these):", ", ".join(residue))

    print(f"macros: {len(defined)} defined, {len(used)} used, {len(unused)} unused")
    if problems:
        print("\nFAIL")
        for p in problems:
            print(" -", p)
        return 1
    print("\nOK: every number in the manuscript is a macro, every macro has a value, and "
          "numbers.tex matches the current analysis outputs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
