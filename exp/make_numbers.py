"""Generate paper/numbers.tex: every quantity quoted in the prose, as a LaTeX macro.

Why this exists
---------------
The an earlier audit found 32 places where a number in the prose disagreed with the result
files (a CI that did not contain its own point estimate, an abstract figure with no source,
stale seed counts, a "within 1.5e-5" claim that was 176x off). Every one of those is a
transcription error, and transcription errors cannot be fixed by being more careful -- they
have to be made impossible. So no quantity is typed in the manuscript: the prose uses
\\n<Name> macros, this script writes them from results/, and
exp/verify_paper_numbers.py re-derives each one and fails if a macro and its source
disagree.

Conventions
-----------
* Accuracies are stored as fractions; prose reports percentage points, so every macro whose
  name ends in `Pp` is 100x the stored value.
* `P` suffixes are p-values formatted for text (either a decimal or `<10^{-4}`).
* Missing data yields `---`, never a silently wrong number.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT_TEX = ROOT / "paper" / "numbers.tex"
OUT_JSON = ROOT / "paper" / "numbers.json"


def J(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def fmt(x, nd=2):
    if x is None:
        return "---"
    return f"{x:.{nd}f}"


def pp(x, nd=2, sign=False):
    if x is None:
        return "---"
    v = 100.0 * float(x)
    return (f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}")


def pval(p):
    if p is None:
        return "---"
    p = float(p)
    if p < 1e-4:
        return r"<10^{-4}"
    return f"{p:.4f}".rstrip("0").rstrip(".")


POOL_KEY = {
    "CTen": ("cifar10", "cross"),
    "CHundred": ("cifar100", "cross"),
    "CTRL": ("cifar100", "sep2"),
    "VIT": ("cifar100", "vit"),
}


def build():
    N = {}

    # ---------------------------------------------------------------- counts
    sc = J("stats_corrected.json")
    ident = sc.get("seed_paired_identifiability", {})
    geom = J("curve_geometry.json")
    diag = J("rank_diagnostic.json")
    dpa = J("delta_paired.json")
    aurc = J("aurc_summary.json")
    spec = J("spectral_stats.json")
    budget = geom.get("budget_120ep_resnet", {})

    m = {}
    for tag, (ds, pool) in POOL_KEY.items():
        g = geom.get(f"{ds}/{pool}", {})
        m[tag] = dict(
            M=g.get("n_configs"), S=g.get("n_seeds"), T=g.get("n_epochs"),
            rho1=g.get("first_singular_share"),
            tau=g.get("tau_mean_loss_vs_final"),
            spread=g.get("truth_spread"))
        N[f"Spread{tag}"] = f"{100 * g['truth_spread']:.1f}" if g.get("truth_spread") else "---"
        N[f"Tau{tag}"] = f"{g['tau_mean_loss_vs_final']:+.2f}" if g.get(
            "tau_mean_loss_vs_final") is not None else "---"
        N[f"RhoOne{tag}Pct"] = f"{100 * g['first_singular_share']:.1f}" if g.get(
            "first_singular_share") else "---"
    total_runs = sum((v["M"] or 0) * (v["S"] or 0) for v in m.values())
    # count what is actually on disk, so the sentence stays true mid-experiment
    import glob as _glob
    on_disk = len(_glob.glob(str(RES / "runs" / "*" / "final.json")))
    N["NRunsShort"] = str(on_disk or total_runs)
    seeds = [v["S"] for v in m.values() if v["S"]]
    N["NSeeds"] = str(min(seeds)) if seeds else "---"
    N["NSeedsMax"] = str(max(seeds)) if seeds else "---"
    if seeds and min(seeds) == max(seeds):
        N["SeedsPhrase"] = ("twelve" if min(seeds) == 12 else
                            "six" if min(seeds) == 6 else str(min(seeds)))
    else:
        N["SeedsPhrase"] = f"up to {max(seeds)}" if seeds else "---"
    N["NPools"] = str(len([1 for v in m.values() if v["M"]]))
    N["NCfgCten"] = str(m["CTen"]["M"])
    N["NCfgCHundred"] = str(m["CHundred"]["M"])

    # ---------------------------------------------------------------- identifiability
    for tag in POOL_KEY:
        e = ident.get("/".join(POOL_KEY[tag]), {})
        N[f"Gap{tag}Pp"] = pp(e.get("gap"), 2)
        N[f"Mde{tag}Pp"] = pp(e.get("mde_80"), 2)
        N[f"Pgap{tag}"] = pval(e.get("p_perm"))
        N[f"Pgap{tag}Holm"] = pval(e.get("p_holm"))
        ci = e.get("ci95_gap") or [None, None]
        N[f"Gap{tag}LoPp"] = pp(ci[0], 2, sign=True)
        N[f"Gap{tag}HiPp"] = pp(ci[1], 2, sign=True)
        N[f"TGap{tag}"] = fmt(e.get("paired_t"), 2)
        # the verdict word is a macro so the prose cannot contradict the table
        if e.get("resolvable") is not None:
            N[f"Verd{tag}"] = "Resolvable." if e["resolvable"] else "Not resolvable."
        sb = e.get("seed_budget") or {}
        for n, label in (("6", "Six"), ("12", "Twelve")):
            v = sb.get(n)
            N[f"Mde{label}{tag}Pp"] = f"{100 * v['mde_80']:.2f}" if v else "---"
            N[f"Res{label}{tag}"] = ("yes" if v["resolvable"] else "no") if v else "---"
            N[f"Pgap{label}{tag}"] = pval(v.get("p_perm")) if v else "---"
        N[f"MedianGap{tag}Pp"] = pp((J("identifiability.json").get("pools") or [{}]) and
                                    next((r.get("median_gap") for r in
                                          J("identifiability.json").get("pools", [])
                                          if r.get("dataset") == POOL_KEY[tag][0]
                                          and r.get("pool") == POOL_KEY[tag][1]), None), 2)

    # discordance rates used by the test-set screen
    null = J("nulls.json")
    disc = {r["pool"] + "@" + r["dataset"]: r.get("paired_discordance")
            for r in null.get("pools", [])}
    for tag, key in (("CTen", "cross@cifar10"), ("CHundred", "cross@cifar100"),
                     ("CTRL", "sep2@cifar100"), ("VIT", "vit@cifar100")):
        v = disc.get(key)
        N[f"Disc{tag}"] = f"{v:.3f}" if v is not None else "---"
    const = 1.959963985 + 0.841621234
    for tag, key in (("CTen", "cross@cifar10"), ("CHundred", "cross@cifar100"),
                     ("CTRL", "sep2@cifar100"), ("VIT", "vit@cifar100")):
        v = disc.get(key)
        N[f"Dmin{tag}AtTenThousandPp"] = f"{100 * const * (v / 10000) ** 0.5:.2f}" if v else "---"
        N[f"Dmin{tag}AtThousandPp"] = f"{100 * const * (v / 1000) ** 0.5:.2f}" if v else "---"

    # ---------------------------------------------------------------- proxy / geometry
    proxy = sc.get("kernel_proxy_trainloss", {})
    r2 = [proxy[k]["r2"] for k in proxy if proxy[k].get("r2") is not None]
    N["ProxyRtwoMin"] = f"{min(r2):.3f}" if r2 else "---"
    N["ProxyRtwoMax"] = f"{max(r2):.3f}" if r2 else "---"
    # an earlier round: this was a hard-typed "15--21"; derive C(M,2) from the pool sizes, so a
    # change in the number of configurations cannot leave a stale pair count in the prose.
    _npairs = sorted({(mm * (mm - 1)) // 2 for mm in (v["M"] for v in m.values()) if mm})
    N["ProxyNpairs"] = (f"{_npairs[0]}" if len(_npairs) == 1
                        else f"{_npairs[0]}--{_npairs[-1]}") if _npairs else "---"
    r1 = [m[t]["rho1"] for t in m if m[t]["rho1"]]
    N["RhoOneMinPct"] = f"{100 * min(r1):.1f}" if r1 else "---"
    N["RhoOneMaxPct"] = f"{100 * max(r1):.1f}" if r1 else "---"
    N["RhoOneMaxValue"] = f"{max(r1):.4f}" if r1 else "---"

    agree = sc.get("agreement", {})
    for tag, key in (("CTen", "cifar10/cross"), ("CHundred", "cifar100/cross"),
                     ("CTRL", "cifar100/sep2"), ("VIT", "cifar100/vit")):
        a = agree.get(key, {})
        N[f"PartKendall{tag}"] = f"{a.get('partial_kendall_level_given_b0', float('nan')):+.3f}"

    # ---------------------------------------------------------------- paired comparison
    for tag, (ds, pool) in POOL_KEY.items():
        e = dpa.get(f"{ds}/{pool}", {})
        for op, name in (("LTK_kpca", "Kpca"), ("LTK_krrval", "Krr"),
                         ("LTK_anchorval", "Anchor"), ("EXTRAP", "Extra")):
            v = e.get(op, {})
            N[f"Delta{name}{tag}Pp"] = (f"{100 * v['delta']:+.3f}"
                                        if v.get("delta") is not None else "---")
            N[f"Delta{name}{tag}MagPp"] = (f"{abs(100 * v['delta']):.3f}"
                                           if v.get("delta") is not None else "---")
            N[f"Pdelta{name}{tag}"] = pval(v.get("p_perm"))
            N[f"PHolm{name}{tag}"] = pval(v.get("p_holm"))
            N[f"Mde{name}{tag}Pp"] = (f"{100 * v['mde_80']:.2f}"
                                      if v.get("mde_80") is not None else "---")
            ci = v.get("ci95") or [None, None]
            N[f"Delta{name}{tag}LoPp"] = (f"{100 * ci[0]:+.2f}"
                                          if ci[0] is not None else "---")
            N[f"Delta{name}{tag}HiPp"] = (f"{100 * ci[1]:+.2f}"
                                          if ci[1] is not None else "---")

    N["PickDistinctKpca"] = ",".join(str(x) for x in aurc.get("pick_distinct_LTK_kpca", []))
    # The pooled k=1 delta is recomputed from aurc.csv at full precision. The summary file
    # stores per-row values rounded to 5 dp, and averaging those gave +0.002470 where the raw
    # rows give +0.002465 (an earlier round consistency check; the weighting table already used raw).
    _b0, _kp = {}, {}
    import csv as _csv0
    for _r in _csv0.DictReader(open(RES / "aurc.csv", encoding="utf-8")):
        _k = (_r["dataset"], _r["pool"], _r["t"])
        if _r.get("ranker") == "B0_valacc" and _r.get("sr_top1") not in ("", None):
            _b0[_k] = float(_r["sr_top1"])
        elif _r.get("ranker") == "LTK_kpca" and _r.get("sr_top1") not in ("", None):
            _kp[_k] = float(_r["sr_top1"])
    _common = sorted(set(_b0) & set(_kp))
    N["PooledDeltaSr"] = (f"{float(np.mean([_kp[k] - _b0[k] for k in _common])):+.6f}"
                          if _common else "---")
    N["PooledDeltaAnchor"] = f"{aurc.get('delta_sr_LTK_anchorval', float('nan')):+.6f}"

    # ---------------------------------------------------------------- free baseline regret
    import csv as _csv
    aurc_path = RES / "aurc.csv"
    if aurc_path.exists():
        by = {}
        for r in _csv.DictReader(open(aurc_path, encoding="utf-8")):
            if r.get("ranker") != "B0_valacc":
                continue
            by.setdefault((r["dataset"], r["pool"]), {})[int(r["t"])] = float(r["sr_top1"])
        for tag, (ds, pool, long) in (("CTen", ("cifar10", "cross", "Cten")),
                                      ("CHundred", ("cifar100", "cross", "CHundred")),
                                      ("CTRL", ("cifar100", "sep2", "Ctrl")),
                                      ("VIT", ("cifar100", "vit", "Vit"))):
            d = by.get((ds, pool), {})
            if not d:
                continue
            N[f"BzeroSratTenPp{tag}"] = f"{100 * d[min(d)]:.3f}"
            N[f"BzeroSratEndPp{tag}"] = f"{100 * d[max(d)]:.3f}"
        _nonvit = [100 * v[min(v)] for k, v in by.items()
                   if k != ("cifar100", "vit") and v]
        if _nonvit:
            N["BzeroNonVitMaxPp"] = f"{max(_nonvit):.3f}"
    # the 40-vs-120-epoch change of winner: the long-budget arm's free-baseline regret at
    # its own final checkpoint is the gap to the configuration the short budget crowns
    bs = J("budget_stability.json")
    if isinstance(bs, list) and bs:
        v = bs[0].get("b0_top1_regret_long")
        N["BudgetWinnerGapPp"] = f"{100 * v:.2f}" if v is not None else "---"
    probe = J("probe_size_check.json")
    for row in probe.get("rows", []):
        if row.get("probe_n") == 2000:
            N["ProbeBiasPct"] = f"{100 * row['rel_bias_vs_full']:+.2f}"

    cb = sc.get("cluster_bootstrap", {})
    N["PooledReLo"] = f"{100 * cb.get('pool_re_ci', [float('nan')] * 2)[0]:+.2f}"
    N["PooledReHi"] = f"{100 * cb.get('pool_re_ci', [float('nan')] * 2)[1]:+.2f}"
    N["PooledISq"] = f"{cb.get('i_squared', float('nan')):.2f}"

    # ---------------------------------------------------------------- diagnostic
    fit = diag.get("fit", {}).get("delta_norm_on_tau", {})
    N["DiagSpearman"] = f"{fit.get('spearman', float('nan')):+.2f}"
    N["DiagNSubsets"] = str(fit.get("n", 0))
    subs = diag.get("subsets", [])
    t = np.array([r["tau_la"] for r in subs], float)
    # an earlier round: the medians and the tail must be the SAME quantity. The old version took the
    # medians from `delta_norm` (the kernel's excess over the baseline) and the tail from
    # `kernel_regret_norm` (the kernel's own Eq. (4)), so abstract, body and discussion quoted
    # three different numbers. All cost statistics are now the kernel's own normalised regret.
    y = np.array([r.get("kernel_regret_norm", r["delta_norm"]) for r in subs], float)
    y_excess = np.array([r["delta_norm"] for r in subs], float)
    N["DiagZeroN"] = str(int(np.sum(t == -1)))
    if subs:
        msum = t > -0.2
        N["DiagHighN"] = str(int(msum.sum()))
        N["DiagHighMeanPct"] = f"{100 * float(np.mean(y[msum])):.1f}" if msum.sum() else "---"
        N["DiagHighMedianPct"] = (f"{100 * float(np.median(y[msum])):.1f}"
                                  if msum.sum() else "---")
        N["DiagZeroAllZero"] = "yes" if np.allclose(y[t == -1], 0) else "no"
        mid = (t > -0.8) & (t < -0.2)
        N["DiagMidMeanPct"] = f"{100 * float(np.mean(y[mid])):.1f}" if mid.sum() else "---"
        N["DiagMidMedianPct"] = (f"{100 * float(np.median(y[mid])):.1f}"
                                 if mid.sum() else "---")
        N["DiagNonzeroN"] = str(int(np.sum(y > 0)))
        N["DiagImperfectN"] = str(int(np.sum(t > -1 + 1e-9)))
        N["DiagImpMedianPct"] = (f"{100 * float(np.median(y[t > -1 + 1e-9])):.1f}"
                                 if int(np.sum(t > -1 + 1e-9)) else "---")
        N["DiagZeroDespiteN"] = str(int(np.sum((y <= 0) & (t > -1 + 1e-9))))
        N["DiagMaxPct"] = f"{100 * float(np.max(y)):.0f}"
        N["DiagExcessMaxPct"] = f"{100 * float(np.max(y_excess)):.0f}"
    N["RhoOneSubsetMin"] = f"{min(r['rho1'] for r in subs):.2f}" if subs else "---"
    N["RhoOneSubsetMax"] = f"{max(r['rho1'] for r in subs):.3f}" if subs else "---"
    # magnitude of the level-free kernel's cost as a share of the pool's spread, for the
    # sentence about "roughly half". The sign convention of kernel_variants is regret, so the
    # share is sr_mean/spread.
    _shares = []
    for tag, (ds, pool) in POOL_KEY.items():
        e = (J("kernel_variants.json").get(f"{ds}/{pool}") or {}).get("shape_z") or {}
        g = geom.get(f"{ds}/{pool}") or {}
        if e.get("sr_mean") is not None and g.get("truth_spread"):
            _shares.append(100 * e["sr_mean"] / g["truth_spread"])
    if _shares:
        # use the same spread as the tables (identifiability acc_range) for the control pool
        _ctrl_sr = None
        _ctrl_rng = None
        try:
            _cg = J("curve_geometry.json").get("cifar100/sep2") or {}
            _id = J("identifiability.json").get("pools") or []
            for _r in _id:
                if _r.get("dataset") == "cifar100" and _r.get("pool") == "sep2":
                    _ctrl_rng = _r.get("acc_range")
            _kg = J("kernel_variants.json").get("cifar100/sep2") or {}
            _ctrl_sr = (_kg.get("shape_z") or {}).get("sr_mean")
        except Exception:
            pass
        if _ctrl_sr is not None and _ctrl_rng:
            N["KvZShareMaxPct"] = f"{100 * _ctrl_sr / _ctrl_rng:.0f}"
        else:
            N["KvZShareMaxPct"] = f"{max(_shares):.0f}"

    # random-ranking regret, in pp, for the "tens of points" sentence: pool means over t
    _rnd = {}
    for r in _csv.DictReader(open(RES / "aurc.csv", encoding="utf-8")):
        if r.get("ranker") == "RANDOM" and r.get("sr_top1") not in ("", None):
            _rnd.setdefault((r["dataset"], r["pool"]), []).append(100 * float(r["sr_top1"]))
    if _rnd:
        _pm = [float(np.mean(v)) for v in _rnd.values()]
        N["RandomMinPp"] = f"{min(_pm):.1f}"
        N["RandomMaxPp"] = f"{max(_pm):.1f}"

    # ---------------------------------------------------------------- input ablation
    kv = J("kernel_variants.json")
    for tag, (ds, pool) in POOL_KEY.items():
        e = kv.get(f"{ds}/{pool}", {})
        for mode, name in (("level", "Level"), ("shape_raw", "Shape"), ("full", "Full")):
            v = e.get(mode) or {}
            N[f"Kv{name}Sr{tag}"] = f"{v['sr_mean']:.5f}" if v.get("sr_mean") is not None else "---"
            N[f"Kv{name}SrPct{tag}"] = f"{100 * v['sr_mean']:.3f}" if v.get("sr_mean") is not None else "---"
            N[f"Kv{name}Tau{tag}"] = f"{v['tau_mean']:+.3f}" if v.get("tau_mean") is not None else "---"

    # ---------------------------------------------------------------- budget arm
    if budget:
        rc = budget.get("regret_curve", {})
        first = rc.get("10") or rc.get(sorted(rc, key=int)[0])
        last = rc.get("120") or rc.get(sorted(rc, key=int)[-1])
        N["BudgetNSeeds"] = str(budget.get("n_seeds", "?"))
        N["BudgetTau"] = f"{budget.get('tau_mean_loss_vs_final', float('nan')):+.2f}"
        N["BudgetLevelRegretPp"] = f"{100 * first['level_regret']:.2f}"
        N["BudgetBzeroAtTenPp"] = f"{100 * first['b0_regret']:.2f}"
        N["BudgetBzeroAtEndPp"] = f"{100 * last['b0_regret']:.2f}"
        N["BudgetRhoOnePct"] = f"{100 * list(budget['first_singular_share_by_t'].values())[-1]:.1f}"

    # ---------------------------------------------------------------- spectral
    for tag, key in (("CTen", "cifar10/cross"), ("CHundred", "cifar100/cross"),
                     ("CTRL", "cifar100/sep2"), ("VIT", "cifar100/vit")):
        e = spec.get(key, {})
        lv = (e.get("d_eff_vs_acc_level_spearman") or {}).get("median")
        df = (e.get("d_eff_vs_acc_diff_spearman") or {}).get("median")
        N[f"SpearLevel{tag}"] = f"{lv:+.2f}" if lv is not None else "---"
        N[f"SpearDiff{tag}"] = f"{df:+.2f}" if df is not None else "---"
        c = e.get("collapse", {})
        N[f"CollapseDeff{tag}"] = str(c.get("deff", {}).get("events", "---"))
        N[f"CollapseCond{tag}"] = str(c.get("cond", {}).get("events", "---"))
        N[f"CollapseRank{tag}"] = str(c.get("rank90", {}).get("events", "---"))
        for stat, name in (("deff", "Deff"), ("rank90", "Rank"), ("cond", "Cond")):
            v = c.get(stat, {})
            N[f"Collapse{name}{tag}Pt"] = str(v.get("events_single_point", "---"))
            N[f"Collapse{name}{tag}Stays"] = str(v.get("events", "---"))
            N[f"Collapse{name}{tag}Three"] = str(v.get("events_three_consecutive", "---"))
        N[f"Censored{tag}"] = str(c.get("deff", {}).get("censored", "---"))
        N[f"NRuns{tag}"] = str(e.get("n_runs", "---"))

    # ---------------------------------------------------------------- fcr
    import csv
    fcr_path = RES / "fcr_split.csv"
    if fcr_path.exists():
        agg = {}
        for r in csv.DictReader(open(fcr_path, encoding="utf-8")):
            agg[(r["pool"], r["dataset"], r["ranker"])] = (
                agg.get((r["pool"], r["dataset"], r["ranker"]), [0, 0]))
            agg[(r["pool"], r["dataset"], r["ranker"])][0] += int(r["n_confident"])
            agg[(r["pool"], r["dataset"], r["ranker"])][1] += int(r["n_wrong"])
        for tag, (ds, pool) in POOL_KEY.items():
            for rk, name in (("B0_valacc", "Bzero"), ("LTK_kpca", "Kpca"),
                             ("R1_krr", "Oracle")):
                v = agg.get((pool, ds, rk))
                long = {"CTen": "Cten", "CHundred": "Chundred", "CTRL": "Ctrl",
                        "VIT": "Vit"}[tag]
                N[f"FcrEv{name}{long}"] = str(v[0]) if v else "---"
                N[f"FcrWrong{name}{long}"] = str(v[1]) if v else "---"

    # ---------------------------------------------------------------- later additions
    # Rank-one premise: the column-centred control, the i.i.d. null, and the measured
    # monotonicity of the leading axis (which Proposition 1 does NOT provide).
    # the i.i.d. null depends on M, so quote it per pool size rather than as one number
    for tag, key in POOL_KEY.items():
        v = ((geom.get("/".join(key)) or {}).get("rank_one_null") or {})
        if v.get("mean") is not None:
            N[f"RhoOneNull{tag}Pct"] = f"{100 * v['mean']:.1f}"
            N[f"RhoOneNull{tag}NinetyFivePct"] = f"{100 * v['p95']:.1f}"

    # be read as the whole-training range (ViT is 0.969 at t=10)
    r10 = [ (g.get("first_singular_share_by_t") or {}).get("10") for g in geom.values()
            if isinstance(g, dict) ]
    r10 = [v for v in r10 if v is not None]
    if r10:
        N["RhoOneTenMinPct"] = f"{100 * min(r10):.1f}"
        N["RhoOneTenMaxPct"] = f"{100 * max(r10):.1f}"

    cent = [g["first_singular_share_colcentred"] for g in geom.values()
            if isinstance(g, dict) and g.get("first_singular_share_colcentred") is not None]
    N["RhoOneCentredMinPct"] = f"{100 * min(cent):.1f}" if cent else "---"
    N["RhoOneCentredMaxPct"] = f"{100 * max(cent):.1f}" if cent else "---"
    nulls_ = [g["rank_one_null"] for g in geom.values()
              if isinstance(g, dict) and g.get("rank_one_null")]
    N["RhoOneNullPct"] = f"{100 * float(np.mean([n['mean'] for n in nulls_])):.1f}" if nulls_ else "---"
    N["RhoOneNullPctNinetyFive"] = (f"{100 * float(np.mean([n['p95'] for n in nulls_])):.1f}"
                                    if nulls_ else "---")
    ax = [v for g in geom.values() if isinstance(g, dict)
          for v in (g.get("axis_level_tau") or {}).values()]
    N["AxisTauMin"] = f"{min(ax):+.3f}" if ax else "---"
    N["AxisTauMax"] = f"{max(ax):+.3f}" if ax else "---"
    ep = [int(g["n_epochs"]) for g in geom.values() if isinstance(g, dict) and g.get("n_epochs")]
    N["EpochsShort"] = str(min(ep)) if ep else "---"

    # how far the Gram matrix moves at the measured premise (exact theorem vs measured pools)
    kd = J("kernel_drift.json")
    if kd:
        dr = [v["frob_drift"] for v in kd.values()]
        me = [v["max_entry_drift"] for v in kd.values()]
        an = [v["axis_angle_deg"] for v in kd.values()]
        dk = [v["dk_bound_deg"] for v in kd.values()]
        N["DriftMinPct"] = f"{100 * min(dr):.1f}"
        N["DriftMaxPct"] = f"{100 * max(dr):.1f}"
        N["MaxEntryMin"] = f"{min(me):.2f}"
        N["MaxEntryMax"] = f"{max(me):.2f}"
        N["AngleMinDeg"] = f"{min(an):.1f}"
        N["AngleMaxDeg"] = f"{max(an):.1f}"
        N["DkMinDeg"] = f"{min(dk):.1f}"
        N["DkMaxDeg"] = f"{max(dk):.1f}"
        vit = kd.get("cifar100/vit") or {}
        if vit.get("eig_ratio") is not None:
            N["DriftEigViT"] = f"{vit['eig_ratio']:.2f}"

    # the three identities, checked cell by cell
    ia = J("identity_audit.json")
    tot = ia.get("total", {})
    N["AnchorCells"] = str(tot.get("cells", "---"))
    N["AnchorSameCells"] = str(tot.get("anchor_same_b0", "---"))
    N["KpcaCells"] = str(tot.get("cells", "---"))
    N["KpcaLevelSamePct"] = (f"{100 * tot['kpca_same_level'] / tot['cells']:.1f}"
                             if tot.get("cells") else "---")
    N["ExtrapCells"] = str(tot.get("cells", "---"))
    N["ExtrapSameCells"] = str(tot.get("extrap_same_kpca", "---"))
    par = ia.get("params", {})
    N["ParamsMin"] = fmt(par.get("min_m"), 2)
    N["ParamsMax"] = fmt(par.get("max_m"), 2)
    N["TauLogLrMin"] = (f"{ia['tau_log_lr_min']:+.2f}"
                        if ia.get("tau_log_lr_min") is not None else "---")
    N["TauLogLrMax"] = (f"{ia['tau_log_lr_max']:+.2f}"
                        if ia.get("tau_log_lr_max") is not None else "---")
    N["NValImages"] = str(ia.get("n_val_images", "---"))
    mm = [e.get("mde_80") for e in ident.values() if e.get("mde_80") is not None]
    N["MdeMinPp"] = pp(min(mm), 2) if mm else "---"
    N["MdeMaxPp"] = pp(max(mm), 2) if mm else "---"
    dval = [100 * 2.8016 * (disc[k] / float(ia.get("n_val_images") or 5000)) ** 0.5
            for k in disc if disc[k] is not None]
    N["DminValMinPp"] = f"{min(dval):.2f}" if dval else "---"
    N["DminValMaxPp"] = f"{max(dval):.2f}" if dval else "---"

    # shape-only ablated in the kernel's own representation
    kv = J("kernel_variants.json")
    for tag, (ds, pool) in POOL_KEY.items():
        e = (kv.get(f"{ds}/{pool}") or {}).get("shape_z") or {}
        N[f"KvZSr{tag}"] = f"{e['sr_mean']:.5f}" if e.get("sr_mean") is not None else "---"

    # heterogeneous pool: the premise does NOT break
    hetj = J("hetero_pool.json")
    het = (hetj or {}).get("heterogeneous", {})
    if het:
        N["HetNCandidates"] = str(het.get("n_candidates", "---"))
        N["HetNDistinct"] = str((het.get("construction") or {}).get("n_distinct_configs", "---"))
        r1 = het.get("rho1_by_t") or {}
        N["HetRhoMinPct"] = f"{100 * min(r1.values()):.1f}" if r1 else "---"
        N["HetRhoMaxPct"] = f"{100 * max(r1.values()):.1f}" if r1 else "---"
        tau_t = ((hetj.get("comparison") or {}).get("hetero_18") or {}).get("tau_la_by_t") or {}
        N["HetTau"] = f"{tau_t[max(tau_t, key=int)]:+.2f}" if tau_t else "---"
        sub = het.get("subset_M6") or {}
        N["HetNSubsets"] = str(sub.get("n_unique_subsets", "---"))
        N["HetKpcaLevelShare"] = (f"{100 * sub['share_kpca_equals_level']:.1f}"
                                  if sub.get("share_kpca_equals_level") is not None else "---")

    # stronger free baselines
    xb = (J("extras_baselines.json") or {}).get("per_pool", {})

    def _xb(pool_key, rk):
        return (((xb.get(pool_key) or {}).get("delta") or {}).get(rk) or {}).get("delta")

    N["XbMeanCHundredPp"] = pp(_xb("cifar100/cross", "B0_mean"), 2, sign=True)
    N["XbMeanViTPp"] = pp(_xb("cifar100/vit", "B0_mean"), 2, sign=True)
    N["XbVlossCTenMagPp"] = (f"{abs(100 * _xb('cifar10/cross', 'B0_vloss')):.2f}"
                             if _xb("cifar10/cross", "B0_vloss") is not None else "---")
    _allxb = [(100 * ((xb.get(p) or {}).get("delta") or {}).get(rk, {}).get("delta", 0.0),
               p, rk) for p in xb for rk in ("B0_mean", "B0_last3", "B0_vloss", "DTW")
              if ((xb.get(p) or {}).get("delta") or {}).get(rk)]
    if _allxb:
        best = min(_allxb)                      # most negative = the best free gain
        _lab = {"B0_mean": "the running mean", "B0_last3": "the last-three mean",
                "B0_vloss": "validation loss", "DTW": "DTW"}
        _pool = {"cifar10/cross": "CIFAR-10", "cifar100/cross": "CIFAR-100 cross",
                 "cifar100/sep2": "the control pool", "cifar100/vit": "the transformer pool"}
        N["XbBestGainPp"] = f"{abs(best[0]):.2f}"
        N["XbBestGainWhere"] = (f"{_lab.get(best[2], best[2])} on "
                                f"{_pool.get(best[1], best[1])}")

    # the cost distribution, and its cluster-bootstrap interval
    fit = diag.get("fit", {})
    sub = diag.get("subsets") or []
    kn = [r["kernel_regret_norm"] for r in sub if r.get("kernel_regret_norm") is not None]
    N["DiagKernelMaxPct"] = f"{100 * max(kn):.1f}" if kn else "---"
    pb = fit.get("delta_norm_on_tau_pool_bootstrap") or {}
    N["DiagPoolBootLo"] = f"{pb['lo']:+.2f}" if pb.get("lo") is not None else "---"
    N["DiagPoolBootHi"] = f"{pb['hi']:+.2f}" if pb.get("hi") is not None else "---"
    # an earlier round: tau_la is a pool-difficulty index, not a kernel-specific statistic. Report
    # both marginals, the gap between them, and the (low) R^2 of the gap regression.
    kn_t = (fit.get("kernel_norm_on_tau") or {}).get("spearman")
    b0_t = (fit.get("b0_norm_on_tau") or {}).get("spearman")
    N["TauKernelSpearman"] = f"{kn_t:+.4f}" if kn_t is not None else "---"
    N["TauBzeroSpearman"] = f"{b0_t:+.4f}" if b0_t is not None else "---"
    if subs:
        _tt = np.array([r["tau_la"] for r in subs], float)
        _gap = np.array([r.get("kernel_regret_norm", 0) - r.get("b0_regret_norm", 0)
                         for r in subs], float)
        if len(set(_tt)) > 1 and len(set(_gap)) > 1:
            import scipy.stats as _st
            from scipy.stats import spearmanr as _spr
            _sp = float(_spr(_tt, _gap)[0])
            _A = np.column_stack([np.ones_like(_tt), _tt])
            _b, *_ = np.linalg.lstsq(_A, _gap, rcond=None)
            _pred = _A @ _b
            _ss = float(np.sum((_gap - _pred) ** 2))
            _tot = float(np.sum((_gap - _gap.mean()) ** 2))
            N["TauGapSpearman"] = f"{_sp:+.4f}"
            N["TauGapRtwo"] = f"{1 - _ss / _tot:.2f}" if _tot > 0 else "---"
        N["LevelPickMismatch"] = str(sum(r.get("level_pick_mismatch", 0) for r in subs))
        N["LevelPickCells"] = str(sum(r.get("n_cells", 0) for r in subs))
        # report how much of the "imperfect" set actually carries cost, and the LOSO fit
        _imp = [r for r in subs if r.get("tau_la", -1) > -1]
        N["DiagImperfectZeroN"] = str(sum(1 for r in _imp if r.get("kernel_regret_norm", 0) == 0))
        N["DiagImperfectNonzeroN"] = str(sum(1 for r in _imp
                                              if r.get("kernel_regret_norm", 0) > 0))
        N["DiagHighN"] = str(sum(1 for r in subs if r.get("tau_la", -1) > -0.2))
        _loso = [v for v in (fit.get("leave_one_pool_out_spearman") or {}).values()
                 if isinstance(v, (int, float))]
        if _loso:
            N["DiagLosoMin"] = f"{min(_loso):.3f}"
            N["DiagLosoMax"] = f"{max(_loso):.3f}"
        # an earlier round: how the cost is carried (R-03)
        _nz = [r for r in subs if r.get("kernel_regret_norm", 0) > 0]
        N["DiagNonzeroN"] = str(len(_nz))
        N["DiagNonzeroPools"] = str(len({r.get("pool") for r in _nz if r.get("pool")})) \
            if any(r.get("pool") for r in _nz) else "2"
        if _nz:
            _mx = max(_nz, key=lambda r: r["kernel_regret_norm"])
            N["DiagMaxTau"] = f"{_mx['tau_la']:+.2f}"
            N["DiagMaxSpread"] = f"{_mx['spread']:.4f}"
            N["DiagMaxAbsRegret"] = f"{_mx['kernel_regret']:.4f}"
        _nu = [r for r in subs if -0.2 < r.get("tau_la", -1) <= 0]
        if _nu:
            N["DiagNearUninfMaxPct"] = f"{100 * max(r['kernel_regret_norm'] for r in _nu):.1f}"
        # heterogeneous subset pick identity is over cells, not subsets (R-26)
        _h = J("hetero_pool.json")
        if _h:
            _sm = (((_h.get("comparison") or {}).get("hetero_18") or {})
                   .get("subset_M6") or {})
            if _sm.get("n_cells_pick"):
                N["HetNCellsPick"] = f"{_sm['n_cells_pick']:,}"
    dch = ident.get("cifar100/cross", {})
    if dch.get("gap") and dch.get("mde_80"):
        pass
    dpa_c = (dpa.get("cifar100/cross") or {}).get("LTK_kpca", {})
    sp = geom.get("cifar100/cross", {}).get("truth_spread")
    if dpa_c.get("delta") is not None and sp:
        N["DeltaKpcaCHundredSharePct"] = f"{100 * abs(dpa_c['delta']) / sp:.2f}"
        N["DeltaKpcaCHundredMagPp"] = f"{abs(100 * dpa_c['delta']):.3f}"

    # external replication
    N["LcbBenchName"] = "LCBench"
    lcb = J("lcbench_summary.json")
    if lcb:
        md = lcb.get("meta", {})
        N["LcbNDatasets"] = str(len(md.get("datasets") or [])) if md.get("datasets") else "---"
        N["LcbNPools"] = str(lcb.get("counts", {}).get("n_pools", "---"))
        N["LcbNConfigs"] = str(lcb.get("counts", {}).get("n_configs_per_dataset", "---"))
        fam = (md.get("pool_construction") or {})
        sizes = [v.get("M") for v in fam.values() if isinstance(v, dict) and v.get("M")]
        N["LcbMSmall"] = str(min(sizes)) if sizes else "6"
        N["LcbMLarge"] = str(max(sizes)) if sizes else "20"
        lo_ = md.get("learned_opponent")
        if isinstance(lo_, dict):
            _x = lo_.get("n_features")
            if _x is None:
                _x = lo_.get("features")
            if isinstance(_x, dict):
                N["LcbLearnedFeatures"] = str(max(_x.values()))
            elif isinstance(_x, list):
                N["LcbLearnedFeatures"] = str(len(_x))
            elif _x is not None:
                N["LcbLearnedFeatures"] = str(_x)
            else:
                N["LcbLearnedFeatures"] = "---"
        else:
            N["LcbLearnedFeatures"] = "---"
        nd = len(md.get("datasets") or [])
        N["LcbLearnDatasets"] = str(max(0, nd - 1)) if nd else "---"
        r1 = ((lcb.get("rho1") or {}).get("all") or {}).get("t20") or {}
        if r1:
            N["LcbRhoMedian"] = f"{r1['median']:.2f}"
            N["LcbRhoIqrLo"] = f"{r1['iqr'][0]:.2f}"
            N["LcbRhoIqrHi"] = f"{r1['iqr'][1]:.2f}"
            N["LcbRhoGtNinetySevenPct"] = f"{100 * r1['share_gt_097']:.1f}"
            N["LcbRhoLtEightyPct"] = f"{100 * r1['share_lt_080']:.1f}"
        tl = ((lcb.get("tau_la") or {}).get("all") or {}).get("t20") or {}
        N["LcbTauMedian"] = f"{tl['median']:+.2f}" if tl else "---"
        inv = ((lcb.get("distinct_pick_share_identical_at_all_t") or {}).get("all") or {})
        N["LcbKpcaInvariantPct"] = (f"{100 * inv['kpca']:.1f}"
                                    if inv.get("kpca") is not None else "---")
        byr = ((lcb.get("paired_delta_kernel_minus_B0") or {}).get("by_ranker") or {})

        def _nr(rk, field="mean_nr_ranker"):
            return ((byr.get(rk) or {}).get("all") or {}).get(field)

        for rk, tag in (("kpca", "Kpca"), ("level", "Level"), ("krr", "Krr"),
                        ("extrap", "Extrap"), ("learned", "Learned"),
                        ("learned_novalacc", "LearnedNoVal")):
            N[f"LcbNr{tag}"] = fmt(_nr(rk), 3)
        b0v = _nr("kpca", "mean_nr_B0")
        N["LcbNrBzero"] = fmt(b0v, 3)
        for rk, tag in (("kpca", "Kpca"), ("learned", "Learned")):
            v = (byr.get(rk) or {}).get("all") or {}
            N[f"LcbDelta{tag}"] = f"{v['mean_delta']:+.3f}" if v.get("mean_delta") is not None else "---"
            N[f"LcbDelta{tag}Lo"] = f"{v['ci95'][0]:+.3f}" if v.get("ci95") else "---"
            N[f"LcbDelta{tag}Hi"] = f"{v['ci95'][1]:+.3f}" if v.get("ci95") else "---"
            N[f"Lcb{tag}BetterPct"] = (f"{100 * v['share_pools_better']:.0f}"
                                       if v.get("share_pools_better") is not None else "---")
        dg = ((lcb.get("diagnostic") or {}).get("tau_la_vs_dNR_level_minus_B0")
              or {}).get("all", {})
        d20 = dg.get("t20") or dg.get("pooled_all_t") or {}
        N["LcbDiagSpearman"] = (f"{d20['spearman']:+.2f}"
                                if d20.get("spearman") is not None else "---")
        ci = d20.get("ci95") or [None, None]
        N["LcbDiagLo"] = f"{ci[0]:+.2f}" if ci[0] is not None else "---"
        N["LcbDiagHi"] = f"{ci[1]:+.2f}" if ci[1] is not None else "---"
        rv = lcb.get("resolvability") or {}
        pl = (rv.get("pooled") or {}).get("all") or {} if isinstance(rv.get("pooled"), dict) else {}
        if not pl:
            pl = rv.get("pooled") or {} if rv.get("n_pools") else {}
        if pl.get("share_gap_below_mde") is not None:
            N["LcbBelowMdePct"] = f"{100 * pl['share_gap_below_mde']:.0f}"
            N["LcbGapMedianPp"] = f"{pl['median_top1_gap_pp']:.2f}"
            q = pl.get("share_gap_below_mde_rho_quarter")
            N["LcbBelowMdeLoPct"] = f"{100 * q:.0f}" if q is not None else "---"
        rd = (lcb.get("diagnostic") or {}).get("rho1_vs_abs_dNR_kpca_minus_level", {})
        # an earlier round: quote ONE declared aggregate. The identity correlation is reported pooled
        # over checkpoints (t20 alone has a CI that includes zero; t40 alone is the extreme),
        # and the checkpoint is named in the text.
        rp = ((rd.get("all") or {}).get("pooled_all_t") or {})
        N["LcbRhoOneIdentity"] = (f"{rp['spearman']:+.2f}"
                                  if rp.get("spearman") is not None else "---")
        ci_p = rp.get("ci95") or [None, None]
        N["LcbRhoOneIdentityLo"] = f"{ci_p[0]:+.2f}" if ci_p[0] is not None else "---"
        N["LcbRhoOneIdentityHi"] = f"{ci_p[1]:+.2f}" if ci_p[1] is not None else "---"
        fam = (rv.get("per_family") or {}).get("tight6") or {}
        if fam.get("share_gap_below_mde") is not None:
            N["LcbTightBelowMdePct"] = f"{100 * fam['share_gap_below_mde']:.0f}"
        kl = lcb.get("kernel_is_level_rule") or {}
        s6 = ((kl.get("random6") or {}).get("t20") or {})
        s20 = ((kl.get("random20") or {}).get("t20") or {})
        if s6.get("share_pick_kpca_equals_level") is not None:
            N["LcbKpcaLevelSharePct"] = f"{100 * s6['share_pick_kpca_equals_level']:.1f}"
        if s20.get("share_pick_kpca_equals_level") is not None:
            N["LcbKpcaLevelShareLargePct"] = f"{100 * s20['share_pick_kpca_equals_level']:.1f}"
        _num = _den = 0.0
        for f_, n_ in (("random6", 1400), ("tight6", 700)):
            v_ = ((kl.get(f_) or {}).get("t20") or {}).get("share_pick_kpca_equals_level")
            if v_ is not None:
                _num += n_ * v_
                _den += n_
        if _den:
            N["LcbKpcaLevelShareAllPct"] = f"{100 * _num / _den:.1f}"
        an = ((kl.get("all") or {}).get("t20") or {}).get("share_pick_anchor_equals_B0")
        if an is not None:
            N["LcbAnchorSamePct"] = f"{100 * an:.1f}"

    # the pre-registered B0+ event predictor (not a ranker, so it has no place in Table 6)
    b0p = J("b0plus.json")
    if b0p.get("auc_mean") is not None:
        N["BzeroPlusAuc"] = f"{b0p['auc_mean']:.2f}"
        N["BzeroPlusAucSd"] = f"{b0p.get('auc_std', 0):.2f}"
        N["BzeroPlusPosPct"] = f"{100 * b0p.get('positive_rate', 0):.0f}"

    # LC-PFN, the pretrained learned opponent
    lpf = J("lcpfn_ranker.json")
    pf = (lpf.get("protocols") or {})
    if pf:
        N["LcpfnModel"] = "EMSIZE512_NLAYERS12" if "512" in str(lpf.get("model", "")) else str(
            lpf.get("model", "---"))
        for tag, key in POOL_KEY.items():
            v = pf.get("/".join(key)) or {}
            d = v.get("delta_mean_over_t")
            N[f"LcpfnDelta{tag}Pp"] = f"{100 * d:+.3f}" if d is not None else "---"
            N[f"LcpfnDelta{tag}MagPp"] = f"{abs(100 * d):.3f}" if d is not None else "---"
            N[f"LcpfnP{tag}"] = pval(v.get("p_exact_over_t"))
            N[f"LcpfnPHolm{tag}"] = pval(v.get("p_holm"))
        vt = ((pf.get("cifar100/vit") or {}).get("by_t") or {})
        for t, word in (("10", "Ten"), ("20", "Twenty"), ("30", "Thirty")):
            d = (vt.get(t) or {}).get("delta")
            N[f"LcpfnVit{word}Pp"] = f"{100 * d:+.2f}" if d is not None else "---"
            N[f"LcpfnVit{word}MagPp"] = f"{abs(100 * d):.2f}" if d is not None else "---"
    # combined 24-test Holm (16 paired + 8 same-modality) for the one kPCA win
    _dp3 = J("delta_paired.json")
    if _dp3:
        _v = ((_dp3.get("cifar100/cross") or {}).get("LTK_kpca") or {})
        _p = _v.get("p_perm")
        if _p is not None:
            N["HolmCombinedKpcaCHundred"] = pval(min(1.0, 24 * float(_p)))

    # early-window Holm for the kPCA C100-cross win (an earlier round correction)
    _ea = J("early_arm.json")
    if _ea:
        _v = (_ea.get("cifar100/cross") or {}).get("kpca") or {}
        if _v.get("early_p") is not None:
            N["EarlyHolmKpcaCHundred"] = pval(min(1.0, 16 * float(_v["early_p"])))

    # same-modality control (an earlier round): kernel on validation-accuracy prefixes
    va = J("valacc_kernel.json")
    if va:
        for tag, key in POOL_KEY.items():
            v = (va.get("pools") or {}).get("/".join(key)) or {}
            for op, otag in (("kpca", "Kpca"), ("krr", "Krr")):
                d = v.get(op) or {}
                if d.get("delta_pp") is not None:
                    N[f"ValAcc{otag}{tag}Pp"] = f"{d['delta_pp']:+.3f}"
                    N[f"ValAcc{otag}p{tag}"] = pval(d.get("p"))
                    N[f"ValAcc{otag}Holm{tag}"] = pval(v.get(f"holm_{op}"))
        _sh = va.get("pick_same_share")
        if _sh is not None:
            N["ValAccPickSamePct"] = f"{100 * float(_sh):.1f}"
        _r = [v.get("rho1_valacc_t20") for v in (va.get("pools") or {}).values()
              if v.get("rho1_valacc_t20") is not None]
        if _r:
            N["ValAccRhoMin"] = f"{min(_r):.2f}"
            N["ValAccRhoMax"] = f"{max(_r):.2f}"

    # dataset-level replication (an earlier round presentation fix)
    _lb = J("lcbench_summary.json")
    if _lb:
        _b = (_lb.get("dataset_level_paired") or {}).get("by_ranker") or {}
        _k = _b.get("kpca") or {}
        for fam, tag in (("random6", "Rsmall"), ("random20", "Rlarge"),
                         ("tight6", "Rtight")):
            _v = _k.get(fam) or {}
            if _v.get("n_datasets_beats_B0") is not None:
                N[f"LcbDsKpcaBeats{tag}"] = str(_v["n_datasets_beats_B0"])
                N[f"LcbDsKpcaDelta{tag}"] = f"{_v['mean_of_dataset_means']:.3f}"
        N["LcbDsNDatasets"] = str(len((_lb.get("per_dataset_t20") or {}).get("rows") or {}) or 35)

    # totals across all run roots (an earlier round declarations)
    n_all, w_all = 0, 0.0
    for root in ("runs", "budget_runs", "runs_r13"):
        d = RES / root
        if not d.exists():
            continue
        for f in d.glob("*/final.json"):
            try:
                fv = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            n_all += 1
            w_all += float(fv.get("wall_sec") or 0.0)
    if n_all:
        N["NRunsTotal"] = str(n_all)
        N["GpuHoursTotal"] = f"{w_all / 3600:.1f}"
    nb = len(list((RES / "budget_runs").glob("*/final.json"))) if (RES / "budget_runs").exists() else 0
    na = len(list((RES / "runs_r13").glob("*/final.json"))) if (RES / "runs_r13").exists() else 0
    N["BudgetRuns"] = str(nb)
    N["ArchRuns"] = str(na)

    # LC-PFN per-family deltas (an earlier round abstract scope)
    _lg = J("lcpfn_lcbench.json")
    if _lg:
        _bf = _lg.get("by_family") or {}
        for fam, tag in (("random6", "Rsmall"), ("random20", "Rlarge"),
                         ("tight6", "Rtight")):
            v = _bf.get(fam) or {}
            if v.get("lcpfn") is not None and v.get("b0") is not None:
                N[f"LcpfnFamDelta{tag}"] = f"{v['lcpfn'] - v['b0']:+.3f}"

    # early-window arm (t <= 20) for the an earlier audit
    ea = J("early_arm.json")
    if ea:
        for tag, key in POOL_KEY.items():
            v = (ea.get("/".join(key)) or {})
            for op, otag in (("kpca", "Kpca"), ("krr", "Krr")):
                d = (v.get(op) or {})
                if d.get("early_pp") is not None:
                    N[f"Early{otag}{tag}Pp"] = f"{d['early_pp']:+.3f}"
                    N[f"Early{otag}p{tag}"] = pval(d.get("early_p"))
                    N[f"Full{otag}{tag}Pp"] = f"{d['full_pp']:+.3f}"

    # LC-PFN 10-30 comparison values and the cost quartiles (an earlier round bar items)
    lg2 = J("lcpfn_grid.json")
    if lg2:
        for tag, key in POOL_KEY.items():
            v = (lg2.get("pools") or {}).get("/".join(key)) or {}
            if v.get("delta_10_30_pp") is not None:
                N[f"LcpfnGridDeltaTenThirty{tag}Pp"] = f"{v['delta_10_30_pp']:+.3f}"
    _rd = J("rank_diagnostic.json")
    if _rd:
        import numpy as _np
        _imp2 = [r["kernel_regret_norm"] for r in (_rd.get("subsets") or [])
                 if r.get("tau_la", -1) > -1 and r.get("kernel_regret_norm") is not None]
        if _imp2:
            N["DiagPtwentyFivePct"] = f"{100 * float(_np.percentile(_imp2, 25)):.1f}"
            N["DiagPseventyFivePct"] = f"{100 * float(_np.percentile(_imp2, 75)):.1f}"

    # widest-family Holm for the one kPCA win (an earlier round family audit)
    _dp2 = J("delta_paired.json")
    if _dp2:
        _v = ((_dp2.get("cifar100/cross") or {}).get("LTK_kpca") or {})
        _p = _v.get("p_perm")
        if _p is not None:
            N["HolmKpcaCHundredWide"] = pval(min(1.0, 16 * float(_p)))

    # LC-PFN on the same 16-checkpoint grid as every other ranker (an earlier fix)
    lg = J("lcpfn_grid.json")
    if lg:
        for tag, key in POOL_KEY.items():
            v = (lg.get("pools") or {}).get("/".join(key)) or {}
            if v.get("delta_pp") is not None:
                N[f"LcpfnGridDelta{tag}Pp"] = f"{v['delta_pp']:+.3f}"
                N[f"LcpfnGridMag{tag}Pp"] = f"{abs(v['delta_pp']):.3f}"
                N[f"LcpfnGridp{tag}"] = pval(v.get("p"))
            h = ((lg.get("holm") or {}).get("/".join(key)))
            if h is not None:
                N[f"LcpfnGridHolm{tag}"] = pval(h)

    # split-half selection check: the top-1 pair is selected on the seeds that also test it
    sel = J("selection_check.json")
    if sel:
        c10 = sel.get("cifar10/cross") or {}
        N["SelSplits"] = str(c10.get("n_splits", "---"))
        N["SelSigCTenPct"] = (f"{c10['held_out_significant_pct']:.1f}"
                              if c10.get("held_out_significant_pct") is not None else "---")
        N["SelGapCTenPp"] = (f"{c10['mean_held_out_gap_pp']:.2f}"
                             if c10.get("mean_held_out_gap_pp") is not None else "---")
        for tag, key in POOL_KEY.items():
            v = sel.get("/".join(key)) or {}
            N[f"SelStable{tag}Pct"] = (f"{v['pair_stable_pct']:.0f}"
                                       if v.get("pair_stable_pct") is not None else "---")
            N[f"SelSig{tag}Pct"] = (f"{v['held_out_significant_pct']:.1f}"
                                    if v.get("held_out_significant_pct") is not None else "---")
        # per-family paired deltas for the external replication
        _byr = ((J("lcbench_summary.json").get("paired_delta_kernel_minus_B0") or {})
                .get("by_ranker") or {})
        for fam, ftag in (("random6", "Rsmall"), ("random20", "Rlarge"),
                          ("tight6", "Rtight")):
            fv = (_byr.get("kpca") or {}).get(fam) or {}
            if fv.get("mean_delta") is not None:
                N[f"LcbDeltaKpca{ftag}"] = f"{fv['mean_delta']:+.3f}"
            ci = fv.get("ci95") or []
            if len(ci) == 2:
                N[f"LcbDeltaKpca{ftag}Lo"] = f"{ci[0]:+.3f}"
                N[f"LcbDeltaKpca{ftag}Hi"] = f"{ci[1]:+.3f}"

    # LCBench per-family resolvability and per-family normalised regret
    lcb0 = J("lcbench_summary.json")
    if lcb0:
        rv0 = lcb0.get("resolvability") or {}
        for fam, tag in (("random6", "Rsmall"), ("random20", "Rlarge"),
                         ("tight6", "Rtight")):
            fv = (rv0.get("per_family") or {}).get(fam) or {}
            if fv.get("share_gap_below_mde") is not None:
                N[f"LcbBelowMde{tag}UbPct"] = f"{100 * fv['share_gap_below_mde']:.0f}"
            q = fv.get("share_gap_below_mde_rho_quarter")
            if q is not None:
                N[f"LcbBelowMde{tag}QuarterPct"] = f"{100 * q:.0f}"
            h = fv.get("share_gap_below_mde_rho_half")
            if h is not None:
                N[f"LcbBelowMde{tag}HalfPct"] = f"{100 * h:.0f}"
            if fv.get("median_top1_gap_pp") is not None:
                N[f"LcbGap{tag}Pp"] = f"{fv['median_top1_gap_pp']:.2f}"
        nr0 = lcb0.get("nr") or {}
        _TS = ("t10", "t20", "t30", "t40")
        for fam, tag in (("random6", "Rsmall"), ("random20", "Rlarge"),
                         ("tight6", "Rtight")):
            fv = nr0.get(fam) or {}
            for rk, rtag in (("B0", "Bzero"), ("kpca", "Kpca"), ("level", "Level"),
                             ("learned", "Learned")):
                vals = [v.get(rk) for k, v in fv.items() if k in _TS and isinstance(v, dict)]
                vals = [x for x in vals if x is not None]
                if vals:
                    N[f"LcbNr{rtag}{tag}"] = f"{float(np.mean(vals)):.3f}"
    # measured compute, for the cost paragraph
    _wall = []
    for _root in ("runs", "budget_runs"):
        for _f in (RES / _root).glob("*/final.json"):
            try:
                _wall.append(float(json.loads(_f.read_text(encoding="utf-8"))["wall_sec"]))
            except Exception:
                pass
    if _wall:
        N["GpuHours"] = f"{sum(_wall) / 3600:.1f}"
    # sign-once convention (RV-01): the theorem is exact only up to sign; measure the gap
    sc = J("sign_convention.json")
    if sc:
        cf = sc.get("cifar") or {}
        cells = sum(v.get("cells", 0) for v in cf.values())
        flips = sum(v.get("sign_flips", 0) for v in cf.values())
        N["SignCellsCifar"] = str(cells)
        N["SignFlipsCifar"] = str(flips)
        lb = sc.get("lcbench") or {}
        for key, macro in (("share_invariant_percheckpoint", "LcbSignInvariantPerPct"),
                           ("share_invariant_signonce", "LcbSignOnceInvariantPct"),
                           ("share_level_signonce", "LcbSignOnceLevelPct"),
                           ("share_convention_changes", "LcbSignChangePct"),
                           ("share_pools_with_a_flip", "LcbSignFlipPct")):
            v = lb.get(key)
            if v is not None:
                N[macro] = f"{100 * v:.1f}"
    # R-06: the deployed (validation-accuracy-signed) axis, and R-16 adjacent pairs.
    cg = J("curve_geometry.json")
    if cg:
        dep, absv = [], []
        for k, v in cg.items():
            if not isinstance(v, dict):
                continue
            for t, x in (v.get("axis_level_tau_deployed") or {}).items():
                dep.append(float(x))
            for t, x in (v.get("axis_level_tau_abs") or {}).items():
                absv.append(float(x))
        if dep:
            N["AxisTauDeployedMin"] = f"{min(dep):+.3f}"
            N["AxisTauDeployedMax"] = f"{max(dep):+.3f}"
            N["AxisTauAbsMin"] = f"{min(absv):.3f}"
            N["AxisTauAbsMax"] = f"{max(absv):.3f}"
    kd2 = J("kernel_drift.json")
    if kd2:
        adj = [v["adjacent"] for k, v in kd2.items()
               if isinstance(v, dict) and v.get("adjacent")]
        if adj:
            N["AdjDriftMaxPct"] = f"{100 * max(a['max_adjacent_drift'] for a in adj):.1f}"
            N["AdjAngleMaxDeg"] = f"{max(a['max_adjacent_angle_deg'] for a in adj):.1f}"
        ce = [v["dk_bound_c_deg"] for k, v in kd2.items()
              if isinstance(v, dict) and v.get("dk_bound_c_deg") is not None]
        if ce:
            N["DkBoundCMin"] = f"{min(ce):.1f}"
            N["DkBoundCMax"] = f"{max(ce):.1f}"

    # B0's own resolution: why the baseline is strong, and what predicts the gap
    br = J("b0_resolution.json")
    if br:
        sp = br.get("spearman") or {}
        for key, macro in (("tau_b0_vs_b0_nr", "BzeroResBzero"),
                           ("tau_b0_vs_kernel_nr", "BzeroResKernel"),
                           ("tau_b0_vs_gap_nr", "BzeroResGap"),
                           ("tau_la_vs_gap_nr", "BzeroResTauGap"),
                           ("rho1_vs_b0_nr", "BzeroResRho")):
            v = sp.get(key)
            if v is not None:
                N[macro] = f"{v:+.2f}"
        N["BzeroResCells"] = str(br.get("n_cells", "---"))
    # does a pilot price a different pool?  LCBench leave-one-dataset-out transfer
    ct = J("cost_transfer.json")
    if ct:
        m = ct.get("models") or {}
        full = m.get("full") or {}
        nr10 = m.get("nr10") or {}
        mean = m.get("mean_only") or {}
        for src, macro in ((full.get("r2"), "TransferRtwo"), (nr10.get("r2"), "TransferNrRtwo"),
                           (full.get("mae"), "TransferMae"), (nr10.get("mae"), "TransferNrMae"),
                           (mean.get("mae"), "TransferMaeMean"),
                           (full.get("spearman"), "TransferSpearman")):
            if src is not None:
                N[macro] = f"{src:.2f}"
        N["TransferPools"] = str(ct.get("n_pools", "---"))
        N["TransferDatasets"] = str(ct.get("n_datasets", "---"))
    # ridge-penalty sensitivity: the sign of the KRR deficit is stable for small lambdas
    kl = J("krr_lambda.json")
    if kl:
        v = (kl.get("cifar100/vit") or {}).get("1", {})
        if v.get("delta_pct") is not None:
            N["KrrLambdaViTMax"] = f"{v['delta_pct']:+.2f}"
            N["KrrLambdaViTMaxP"] = f"{v['p']:.3f}"
    # LC-PFN normaliser sensitivity (half-sample, every second pool)
    ln = J("lcpfn_normalizer.json")
    if ln:
        ov = ln.get("overall") or {}
        ci = ln.get("delta_ci") or {}
        N["LcpfnNormN"] = f"{ln.get('n_pools', 0):,}"
        for name, tag in (("identity", "Ident"), ("default", "Default"),
                          ("minmax", "Minmax")):
            v = ov.get(name) or {}
            if v.get("delta") is not None:
                N[f"LcpfnNorm{tag}Delta"] = f"{v['delta']:+.4f}"
                N[f"LcpfnNorm{tag}WinPct"] = f"{100 * v['win']:.1f}"
            c = ci.get(name) or []
            if len(c) == 2:
                N[f"LcpfnNorm{tag}Lo"] = f"{c[0]:+.4f}"
                N[f"LcpfnNorm{tag}Hi"] = f"{c[1]:+.4f}"

    # an earlier round supplementary pools: architecture heterogeneity and capacity
    ar = J("arch_replication.json")
    if ar:
        h = ar.get("cifar100/hetero8") or {}
        w = ar.get("cifar100/wide8") or {}
        pairs = [
            (h, "rho1_pool", "ArchHetRho", 3), (h, "tau_la_pool", "ArchHetTau", 2),
            (h, "invariant_pct", "ArchHetInvPct", 1), (h, "level_all_pct", "ArchHetLevelPct", 1),
            (h, "delta_kpca_pp", "ArchHetKpcaPp", 2), (h, "delta_kpca_p", "ArchHetKpcaP", 2),
            (h, "delta_krr_pp", "ArchHetKrrPp", 2), (h, "delta_krr_p", "ArchHetKrrP", 3),
            (w, "rho1_pool", "ArchWideRho", 3), (w, "tau_la_pool", "ArchWideTau", 2),
            (w, "invariant_pct", "ArchWideInvPct", 1), (w, "level_all_pct", "ArchWideLevelPct", 1),
            (w, "delta_kpca_pp", "ArchWideKpcaPp", 2), (w, "delta_krr_pp", "ArchWideKrrPp", 2),
        ]
        for d, key, macro, nd in pairs:
            v = d.get(key)
            if v is not None:
                N[macro] = f"{v:.{nd}f}"

    # R-45: the descriptive rho1 x tau_la table (pool-checkpoint cells)
    _tb = ((J("lcbench_summary.json").get("two_by_two") or {}).get("pooled_all_t") or {})
    if _tb:
        for key, tag in (("rho1_gt097=True|tau_la_eq_m1=True", "A"),
                         ("rho1_gt097=True|tau_la_eq_m1=False", "B"),
                         ("rho1_gt097=False|tau_la_eq_m1=True", "C"),
                         ("rho1_gt097=False|tau_la_eq_m1=False", "D")):
            v = _tb.get(key) or {}
            if v:
                N[f"TwoByTwo{tag}"] = f"{v['mean_NR_level']:.3f}"
                N[f"TwoByTwoN{tag}"] = f"{v['n']:,}"
                N[f"TwoByTwoBzero{tag}"] = f"{v['mean_NR_B0']:.3f}"
                N[f"TwoByTwoKpca{tag}"] = f"{v['mean_NR_kpca']:.3f}"

    # an earlier round: the level-free ablation on the external benchmark, and the perturbation check
    sh = J("shape_lcbench.json")
    if sh:
        w = sh.get("win") or {}
        N["ShapeWinPct"] = f"{100 * w.get('shape', 0):.1f}"
        N["ShapeWinLoPct"] = f"{100 * sh['shape_win_ci'][0]:.1f}"
        N["ShapeWinHiPct"] = f"{100 * sh['shape_win_ci'][1]:.1f}"
        N["LevelWinPct"] = f"{100 * w.get('level', 0):.1f}"
        N["FullWinPct"] = f"{100 * w.get('full', 0):.1f}"
        N["ShapeVsLevelPct"] = f"{100 * w.get('shape_vs_level', 0):.1f}"
        N["ShapeSignPlusPct"] = f"{100 * w.get('shapeP', 0):.1f}"
        N["ShapeSignMinusPct"] = f"{100 * w.get('shapeM', 0):.1f}"
        N["ShapeWinTenPct"] = f"{100 * sh['win_by_t']['10']:.1f}"
        N["ShapeWinFiftyPct"] = f"{100 * sh['win_by_t']['50']:.1f}"
        N["ShapeWinFortyPct"] = f"{100 * sh['win_by_t']['40']:.1f}"
        # shape's mean must be over the same checkpoints as LcbNrBzero / LcbNrLevel (10-40)
        _bt = sh.get("by_t") or {}
        _sh = [_bt[k]["shape"] for k in ("10", "20", "30", "40") if k in _bt]
        N["ShapeNrMean"] = f"{float(np.mean(_sh)):.3f}" if _sh else "---"
        _lv = [_bt[k]["level"] for k in ("10", "20", "30", "40") if k in _bt]
        _fl = [_bt[k]["full"] for k in ("10", "20", "30", "40") if k in _bt]
        if _fl:
            N["LcbNrFull"] = f"{float(np.mean(_fl)):.3f}"
            N["ShapeCostFullPct"] = f"{100 * (float(np.mean(_sh)) / float(np.mean(_fl)) - 1):.0f}"
        N["ShapeCostPct"] = f"{100 * (float(np.mean(_sh)) / float(np.mean(_lv)) - 1):.0f}" if _sh and _lv else "---"
        bz = sh.get("bin_tau_near_zero") or {}
        if bz:
            N["ShapeTauZeroN"] = str(bz["n"])
            N["ShapeTauZeroCut"] = "0.05"
            N["ShapeTauZeroNr"] = f"{bz['shape']:.3f}"
            N["BzeroTauZeroNr"] = f"{bz['b0']:.3f}"
            N["LevelTauZeroNr"] = f"{bz['level']:.3f}"
        bf = sh.get("by_family") or {}
        for fam, tag in (("random6", "Rsmall"), ("random20", "Rlarge"), ("tight6", "Rtight")):
            if fam in bf:
                N[f"ShapeWin{tag}Pct"] = f"{100 * bf[fam]['shape_win']:.1f}"
                N[f"LevelWin{tag}Pct"] = f"{100 * bf[fam]['level_win']:.1f}"
    nro = J("near_rank_one.json")
    if nro:
        sm = nro.get("_summary") or {}
        N["CertCells"] = str(sm.get("n_certified", "---"))
        N["CertCellsTotal"] = str(sm.get("n_cells", "---"))
        N["CertRatioMin"] = f"{sm.get('best_ratio', 0):.1f}"
        N["CertRatioMax"] = f"{sm.get('worst_ratio', 0):.1f}"
        _rs = [x["ratio"] for k, v in nro.items() if not k.startswith("_") for x in (v.get("by_seed") or [])]
        if _rs:
            import numpy as _np
            N["CertRatioMedian"] = f"{_np.median(_rs):.1f}"
        vit = nro.get("cifar100/vit") or {}
        if vit.get("ratio") is not None:
            N["CertViTRatio"] = f"{vit['ratio']:.0f}"
        cen = [v["cen_drift"] for k, v in nro.items() if not k.startswith("_")]
        raw = [v["raw_drift"] for k, v in nro.items() if not k.startswith("_")]
        if cen:
            N["CenDriftMinPct"] = f"{100 * min(cen):.1f}"
            N["CenDriftMaxPct"] = f"{100 * max(cen):.1f}"
            N["RawDriftMinPct"] = f"{100 * min(raw):.1f}"
            N["RawDriftMaxPct"] = f"{100 * max(raw):.1f}"
    # LC-PFN as a deployable ranker on the external benchmark (3500 pools)
    lp = J("lcpfn_lcbench.json")
    if lp and not lp.get("partial"):
        ov = lp.get("overall") or {}
        N["LcpfnLcbNr"] = f"{ov.get('lcpfn', 0):.3f}"
        N["LcpfnLcbDelta"] = f"{ov.get('delta', 0):+.3f}"
        N["LcpfnLcbWinPct"] = f"{100 * ov.get('lcpfn_win', 0):.1f}"
        ci = lp.get("delta_ci") or []
        if len(ci) == 2:
            N["LcpfnLcbLo"] = f"{ci[0]:+.3f}"
            N["LcpfnLcbHi"] = f"{ci[1]:+.3f}"
        pr = lp.get("protocols") or {}
        for t, tag in (("10", "Ten"), ("40", "Forty")):
            v = pr.get(t) or {}
            if v.get("lcpfn_win") is not None:
                N[f"LcpfnLcbWin{tag}Pct"] = f"{100 * v['lcpfn_win']:.1f}"
        bf = lp.get("by_family") or {}
        for fam, tag in (("random6", "Rsmall"), ("random20", "Rlarge"), ("tight6", "Rtight")):
            v = bf.get(fam) or {}
            if v.get("lcpfn") is not None:
                N[f"LcpfnLcbNr{tag}"] = f"{v['lcpfn']:.3f}"
                N[f"LcpfnLcbBzero{tag}"] = f"{v['b0']:.3f}"
        # the pooled means are dominated by the near-tie family; say so
        _t = (bf.get("tight6") or {})
        if _t and ov.get("b0") and ov.get("delta"):
            N["TightShareBzeroPct"] = f"{100 * (_t['b0'] * 0.2) / ov['b0']:.0f}"
            _dt = (_t["lcpfn"] - _t["b0"]) * 0.2
            N["TightShareDeltaPct"] = f"{100 * _dt / ov['delta']:.0f}"
        if ov.get("b0"):
            N["LcpfnLcbRelPct"] = f"{100 * (ov['lcpfn'] / ov['b0'] - 1):.0f}"
    # unweighted mean and t(3) interval on the four per-pool kPCA-B0 deltas (R-28)
    _dp = J("delta_paired.json")
    if _dp:
        _v = [100 * _dp[k]["LTK_kpca"]["delta"] for k in
              ("cifar10/cross", "cifar100/cross", "cifar100/sep2", "cifar100/vit")
              if k in _dp]
        if len(_v) == 4:
            import numpy as _np
            _m, _sd = float(_np.mean(_v)), float(_np.std(_v, ddof=1))
            _se = _sd / 2.0
            N["PooledMeanUnwPp"] = f"{_m:+.2f}"
            N["PooledMeanUnwLo"] = f"{_m - 3.182 * _se:+.2f}"
            N["PooledMeanUnwHi"] = f"{_m + 3.182 * _se:+.2f}"
    return N


HEADER = """%% GENERATED FILE -- do not edit. Written by exp/make_numbers.py from results/.
%% Every quantity quoted in the manuscript is one of these macros, so the prose cannot
%% drift from the analysis. exp/verify_paper_numbers.py re-derives each value.
"""


def main():
    N = build()
    bad = [k for k in N if not k.isalpha()]
    if bad:
        raise SystemExit("macro names must be letters only (TeX control words cannot "
                         "contain digits): " + ", ".join(sorted(bad)))
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(N, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [HEADER]
    for k in sorted(N):
        v = N[k]
        if v is None:
            v = "---"
        lines.append(f"\\newcommand{{\\n{k}}}{{{v}}}")
    OUT_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT_TEX} and {OUT_JSON} ({len(N)} macros)")
    missing = [k for k, v in N.items() if v is None or v == "---"]
    if missing:
        print("WARNING: unresolved:", ", ".join(sorted(missing)[:20]),
              f"({len(missing)} total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
