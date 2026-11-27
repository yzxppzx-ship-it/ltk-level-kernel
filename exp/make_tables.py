"""Generate every result table in the paper from the analysis artifacts.

Written after an earlier round of the red team, which found that hand-transcribed tables had drifted
from the data. Tables are therefore generated, never typed: each table is written to
paper/tables/tab_*.tex and included by main.tex via \\input. The script never edits
main.tex.

an earlier round: several cells were literals rather than lookups (`tab:delta` printed a CI of
[-0.00013, +0.00016] next to a point estimate of +0.002640, which the CI does not contain),
and the comparison tables only carried the weakest kernel operationalisation. Every cell is
now derived from a results file, and the comparison covers all four operationalisations.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "tables"

POOL_LABEL = {
    ("cifar10", "cross"): "C10 cross",
    ("cifar100", "cross"): "C100 cross",
    ("cifar100", "sep2"): "CIFAR-100 control",
    ("cifar100", "vit"): "C100 transformer",
}
OP_LABEL = {
    "LTK_kpca": "LTK--kPCA",
    "LTK_krrval": "LTK--KRR",
    "LTK_anchorval": "LTK--anchor",
    "EXTRAP": "power law",
    "B0_valacc": "B0 (val acc)",
    "R1_krr": "oracle KRR",
    "RANDOM": "random",
}
POOL_ORDER = [("cifar10", "cross"), ("cifar100", "cross"), ("cifar100", "sep2"),
              ("cifar100", "vit")]
XB_LABEL = {
    "B0_mean": "$\\overline{\\text{val acc}}$ over prefix",
    "B0_last3": "val acc, last 3",
    "B0_vloss": "val loss",
    "DTW": "DTW to leader",
}
LCB_LABEL = {
    "level": "level rule",
    "kpca": "LTK--kPCA",
    "krr": "LTK--KRR",
    "extrap": "power law",
    "anchor": "LTK--anchor",
    "learned": "learned (cross-dataset)",
    "learned_novalacc": "learned, no val-acc",
}


def load_json(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_csv(name):
    p = RES / name
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pstr(p):
    if p is None or p == "":
        return "---"
    p = float(p)
    if p < 1e-4:
        return "$<10^{-4}$"
    return "{:.4f}".format(p)


def esc_text(s):
    """Escape underscores that are OUTSIDE math mode (captions mix file names and maths)."""
    out, in_math = [], False
    for ch in s:
        if ch == "$":
            in_math = not in_math
            out.append(ch)
        elif ch == "_" and not in_math:
            out.append(ch if out and out[-1] == "\\" else "\\_")
        else:
            out.append(ch)
    return "".join(out)


def wrap(label, caption, colspec, header, rows, size="\\footnotesize", colsep="3pt",
         star=False):
    # Production layout (elsarticle 3p, two-column): the wide comparison tables do not fit a
    # 222pt column, so they float across both columns as table*. The narrow tables stay in a
    # single column. This is a float-width choice only; no cell or caption text is changed.
    env = "table*" if star else "table"
    lines = []
    for r in rows:
        if r.strip() in ("\\midrule", "\\bottomrule", "\\addlinespace"):
            lines.append(r.strip())
        else:
            lines.append(r + " \\\\")
    body = "\n".join(lines)
    head = ("\\begin{" + env + "}[t]\n\\centering\n" + size +
            "\n\\setlength{\\tabcolsep}{" + colsep + "}\n")
    caption = esc_text(caption)
    # R-56: the "Generated from results/..." clause repeated the same provenance in eleven
    # captions; the data-availability paragraph states it once.
    import re as _re
    caption = _re.sub(r"\s*Generated from.*$", "", caption)
    return (head + "\\caption{" + caption + "}\n\\label{" + label + "}\n"
            + "\\begin{tabular}{" + colspec + "}\n\\toprule\n"
            + header + " \\\\\n\\midrule\n" + body + "\n\\bottomrule\n"
            + "\\end{tabular}\n\\end{" + env + "}\n")


def tab_identifiability():
    ident = load_json("identifiability.json") or {}
    sc = (load_json("stats_corrected.json") or {}).get("seed_paired_identifiability", {})
    sel = load_json("selection_check.json") or {}
    short = {("cifar10", "cross"): "C10 cross", ("cifar100", "cross"): "C100 cross",
             ("cifar100", "sep2"): "C100 control", ("cifar100", "vit"): "C100 ViT"}
    rows = []
    for r in ident.get("pools", []):
        key = r["dataset"] + "/" + r["pool"]
        q = sc.get(key, {})
        if not q:
            continue
        h = sel.get(key, {})
        ci = q.get("ci95_gap", ["---", "---"])
        rows.append("{} & {:.4f} & [{:+.4f}, {:+.4f}] & {:.4f} & {} & {:.1f}\\% & {:+.2f}".format(
            short.get((r["dataset"], r["pool"]), key), r["top1_gap"],
            ci[0], ci[1], q.get("mde_80", float("nan")),
            "yes" if q.get("resolvable") else "no",
            h.get("held_out_significant_pct", float("nan")),
            h.get("mean_held_out_gap_pp", float("nan"))))
    cap = ("Pool identifiability at the level of the protocol target. The top-1 pair is "
           "tested with a paired test over the seeds the two configurations share: the gap, "
           "its 95\\% paired interval, the paired minimum detectable difference at 80\\% "
           "power, and whether the gap exceeds the detectable difference (column `res.'). "
           "The last two columns select the top two on one half of the seeds and test them on "
           "the other (924 splits): the frequency with which that held-out order is "
           "significant and the mean held-out gap in points. That frequency is descriptive, "
           "because the splits overlap and the pair is selected on the same seeds; inference "
           "is in Table~\\ref{tab:paired}. Accuracies are fractions of the test set.")
    return wrap("tab:identifiability", cap, "lcccccc",
                "pool & top-1 & 95\\% CI & MDE & res. & held-out sig. & held-out gap",
                rows, size="\\footnotesize", star=True)


def tab_dmin():
    d = load_json("nulls.json") or {}
    rows_d = d.get("pools", [])
    ns = [1000, 5000, 10000, 50000]
    const = 1.959963985 + 0.841621234
    rows = []
    for r in rows_d:
        rho = r.get("paired_discordance")
        if rho is None:
            continue
        key = (r["dataset"], r["pool"])
        vals = " & ".join("{:.2f}".format(100 * const * (rho / n) ** 0.5) for n in ns)
        rows.append("{} & {:.3f} & {}".format(POOL_LABEL.get(key, r["pool"]), rho, vals))
    header = ("pool & $\\rho_d$ & $n=10^{3}$ & $5\\times10^{3}$ & $10^{4}$ & "
              "$5\\times10^{4}$")
    cap = ("Paired minimum detectable difference for one finite test set, from "
           "the paired formula of the main text (Eq.~5), at $\\alpha=0.05$ and 80\\% power, "
           "in percentage "
           "points, computed from the discordance rate $\\rho_d$ measured on each pool. This "
           "sizes a test set; it is not the resolution of the seed-level experiment, which is "
           "Table~3 of the main text. Generated from results/nulls.json.")
    return wrap("tab:dmin", cap, "lccccc", header, rows, size="\\footnotesize")


def tab_ops():
    """Deployable operationalisations of the same kernel, plus the free baseline."""
    by = defaultdict(dict)
    for r in load_csv("aurc.csv"):
        try:
            t = int(r["t"])
        except ValueError:
            continue
        by[(r["dataset"], r["pool"], r["ranker"])][t] = r
    n_distinct = {(r["dataset"], r["pool"], r["ranker"]): r["n_distinct"]
                  for r in load_csv("pick_counts.csv")}
    rows = []
    for ds, pool in POOL_ORDER:
        for ranker in ("B0_valacc", "LTK_kpca", "LTK_krrval", "LTK_anchorval", "EXTRAP",
                       "RANDOM"):
            dd = by.get((ds, pool, ranker))
            if not dd or 10 not in dd:
                continue
            d10 = dd[10]
            tmax = max(dd)
            dt = dd[tmax]
            rows.append("{} & {} & {:.5f} & {:.5f} & {:.4f} & {}".format(
                POOL_LABEL[(ds, pool)], OP_LABEL[ranker],
                float(d10["sr_top1"]), float(dt["sr_top1"]),
                float(d10["sr_norm"]) if d10.get("sr_norm") not in ("", None) else float("nan"),
                n_distinct.get((ds, pool, ranker), "---")))
        rows.append("\\midrule")
    if rows and rows[-1] == "\\midrule":
        rows.pop()
    cap = ("Top-1 simple regret of every deployable operationalisation of the same "
           "loss-trajectory kernel (and of the free baseline), in accuracy fractions, at "
           "checkpoint 10 and at the last checkpoint. The fifth column is on checkpoint 10: "
           "regret as a fraction of the pool's accuracy spread. The last column counts the "
           "distinct configurations the ranker chooses over \\emph{every} seed and "
           "checkpoint of the run, so 1 means its preference is fixed. Generated from "
           "results/aurc.csv and results/pick\\_counts.csv.")
    return wrap("tab:ops", cap, "llcccc",
                "pool & ranker & SR@10 & SR@last & SR@10/spread & \\#picks", rows,
                star=True)


def tab_paired():
    d = load_json("delta_paired.json") or {}
    rows = []
    for ds, pool in POOL_ORDER:
        e = d.get(f"{ds}/{pool}")
        if not e:
            continue
        for op in ("LTK_kpca", "LTK_krrval"):
            v = e.get(op)
            if not v:
                continue
            if v.get("paired_t") is None:
                rows.append("{} & {} & {:+.4f} & --- & --- & --- & --- & identical".format(
                    POOL_LABEL[(ds, pool)], OP_LABEL[op], 100 * v["delta"]))
                continue
            ci = v.get("ci95", [float("nan")] * 2)
            rows.append("{} & {} & {:+.4f} & [{:+.4f}, {:+.4f}] & {} & {} & {:.3f} & {}".format(
                POOL_LABEL[(ds, pool)], OP_LABEL[op], 100 * v["delta"],
                100 * ci[0], 100 * ci[1], pstr(v.get("p_perm")), pstr(v.get("p_holm")),
                100 * v["mde_80"],
                "yes" if v.get("separable") else "no"))
        # the anchor and power-law rows are identical by construction; fold them into one line
        zeros = [e.get(op, {}).get("delta", None) for op in ("LTK_anchorval", "EXTRAP")]
        kp_zero = abs((e.get("LTK_kpca") or {}).get("delta", 1.0)) < 1e-12
        if all(z is not None and abs(z) < 1e-12 for z in zeros) and not kp_zero:
            rows.append("{} & anchor, power law & 0.0000 & --- & --- & --- & --- & identical"
                        .format(POOL_LABEL[(ds, pool)]))
        rows.append("\\midrule")
    if rows and rows[-1] == "\\midrule":
        rows.pop()
    cap = ("Kernel minus free baseline, at the seed level: each seed is one replicate, the "
           "per-seed statistic is the mean over checkpoints of the top-1 regret difference, "
           "and the test is paired over seeds. Positive means the kernel is worse. "
           "$p_{\\mathrm{ex}}$ is the exact paired sign-flip test, whose floor with $S$ "
           "seeds is $2/2^{S}$; $p_{\\mathrm{Holm}}$ corrects it over the sixteen "
           "(pool, operationalisation) tests (four pools by four operationalisations); the "
           "four anchor rows are identical to the baseline row ($\\Delta=0$, $p=1$) and the four "
           "power-law rows duplicate the kPCA row by construction; the anchor rows enter the "
           "family at $p=1$ and the power-law rows at the kPCA row's $p$, rather than being "
           "dropped. Coincident rows are displayed once: the anchor "
           "rows coincide with the baseline row and the power-law rows with the kPCA row. In "
           "the delta column, 'identical' means the two rankers made the same "
           "pick at every checkpoint and seed. Averages are over the sixteen checkpoints "
           "$t=10,\\ldots,40$; the early-window ($t\\le20$) variant is reported in the text. "
           "The six tests at the exact-test floor are identical by construction, so their "
           "adjusted $p$ is the family size (sixteen) times the floor; Table~5 "
           "applies the same rule within its own family, where the multiplier varies by rank. "
           "MDE is the 80\\% minimum detectable difference of the same design, and 'sep.' "
           "says whether the observed difference exceeds it. Generated from "
           "results/delta\\_paired.json.")
    return wrap("tab:paired", cap, "llcccccc",
                "pool & ranker & $\\Delta$ (pp) & 95\\% CI & $p_{\\mathrm{ex}}$ "
                "& $p_{\\mathrm{Holm}}$ & MDE & sep.", rows,
                size="\\footnotesize", colsep="2pt", star=True)


def tab_pooled():
    sc = (load_json("stats_corrected.json") or {}).get("cluster_bootstrap", {})
    if not sc:
        return ""
    rows = [
        "pooled over pools & {:+.6f} & [{:+.6f}, {:+.6f}] & $I^2={:.2f}$, {} pools".format(
            sc["pooled_delta"], sc["pool_re_ci"][0], sc["pool_re_ci"][1],
            sc.get("i_squared", float("nan")), sc.get("n_pools", "?")),
        "checkpoint level & {:+.6f} & [{:+.6f}, {:+.6f}] & descriptive only ({})".format(
            sc["pooled_delta"], sc["ckpt_percentile_ci"][0], sc["ckpt_percentile_ci"][1],
            sc.get("ckpt_n", "?")),
    ]
    cap = ("The pooled number, for reference only. The interval is a random-effects "
           "interval over pools (t with three degrees of freedom), because four clusters "
           "cannot support a percentile bootstrap; $I^2$ says how much of the variation is "
           "between pools. A pooled number is not a summary when the per-pool signs differ, "
           "which is why Table~\\ref{tab:paired} is the comparison the paper uses.")
    return wrap("tab:pooled", cap, "lccc",
                "$\\Delta$ simple regret & value & 95\\% CI & note", rows)


def tab_diag():
    d = load_json("rank_diagnostic.json") or {}
    full = d.get("full_pools", {})
    rows = []
    for ds, pool in POOL_ORDER:
        v = full.get(f"{ds}/{pool}")
        if not v:
            continue
        rows.append("{} & {:.4f} & {:+.3f} & {:.4f} & {:+.5f} & {:+.4f}".format(
            POOL_LABEL[(ds, pool)], v["rho1"], v["tau_la"], v["spread"],
            v.get("kernel_regret", float("nan")),
            v.get("kernel_regret_norm", v["delta_norm"])))
    fit = d.get("fit", {})
    cap = ("The cost formula on the four pools. $\\rho_1$ is the share of variance carried by "
           "the first singular value of the pool-standardised loss matrix, "
           "$\\tau_{\\ell a}$ the Kendall rank correlation between the mean training-loss "
           "level and the final accuracy, spread the accuracy range across configurations. "
           "The fifth column is the kernel's top-1 regret in accuracy fractions, which is "
           "checkpoint-invariant here and therefore a single number; the last is the kernel's "
           "regret "
           "normalised by the spread, i.e.\\ Equation~\\eqref{eq:levelcost} evaluated on the "
           "full pool. Generated from results/rank\\_diagnostic.json.")
    return wrap("tab:diag", cap, "lccccc",
                "pool & $\\rho_1$ & $\\tau_{\\ell a}$ & spread & kernel regret & "
                "kernel/spread", rows, star=True)


def tab_budget():
    d = load_json("curve_geometry.json") or {}
    e = d.get("budget_120ep_resnet")
    if not e:
        return ""
    rows = []
    for t, v in sorted(e["regret_curve"].items(), key=lambda kv: int(kv[0])):
        rows.append("{} & {:.4f} & {:.4f} & {} & {}".format(
            t, v["level_regret"] * 100, v["b0_regret"] * 100,
            v["level_pick"], v["b0_pick"]))
    cap = ("The same six CIFAR-100 configurations at a threefold budget. Level is the ranker "
           "that always prefers the lowest mean training loss (the limit every whole-curve "
           "comparator approaches on a rank-one pool); B0 is the free validation ranking. "
           "Regret in percentage points. The level ranker's pick is fixed at the first "
           "checkpoint and its regret never moves; the free baseline's regret falls to zero "
           "as training resolves the ordering. {} seeds per configuration, $\\tau$ between "
           "mean loss and final accuracy ${:+.2f}$.".format(
               e.get("n_seeds", "?"), e.get("tau_mean_loss_vs_final", float("nan"))))
    return wrap("tab:budget", cap, "ccccc",
                "checkpoint & level regret & B0 regret & level pick & B0 pick", rows)


def tab_value():
    d = load_json("value_curve.json") or {}
    rows = []
    for key, entry in d.items():
        if key.startswith("_"):
            continue
        ds, pl = key.split("/")
        for pt in entry.get("points", []):
            rows.append("{} & {} & {:.0f}\\% & {:.6f}".format(
                POOL_LABEL.get((ds, pl), pl), pt["t"],
                100 * pt["budget_saved"], pt["regret"]))
        rows.append("\\midrule")
    if rows and rows[-1] == "\\midrule":
        rows.pop()
    cap = ("What deciding early buys and costs. For the free validation ranking at each "
           "checkpoint: the fraction of the 40-epoch budget saved if every run is stopped "
           "there, and the resulting top-1 simple regret (fraction of test accuracy). The "
           "saving is per run; if the selected run must then be trained to the full budget "
           "the pool-level saving is $(M-1)(T-t)/(MT)$, which is 62.5\\% rather than 75\\% at "
           "$t=10$ with $M=6$. Generated from results/value\\_curve.json.")
    return wrap("tab:value", cap, "lccc",
                "pool & stop at epoch & budget saved & top-1 regret", rows)


def tab_kernel_variants():
    d = load_json("kernel_variants.json") or {}
    rows = []
    labels = (("level", "level only"), ("shape_raw", "shape only, raw mean removed"),
              ("shape_z", "shape only, level removed in $z$"), ("full", "full kernel"))
    for ds, pl in POOL_ORDER:
        entry = d.get(f"{ds}/{pl}")
        if not entry:
            continue
        for mode, name in labels:
            e = entry.get(mode)
            if not e:
                continue
            rows.append("{} & {} & {:.5f} & {:+.3f}".format(
                POOL_LABEL[(ds, pl)], name, e["sr_mean"], e["tau_mean"]))
        rows.append("\\midrule")
    if rows and rows[-1] == "\\midrule":
        rows.pop()
    cap = ("The paper's ranker, unchanged, applied to four input representations: only the "
           "mean loss level; only the trajectory shape with each run's mean removed from the "
           "\\emph{raw} curve (which does not remove the level---see the text); only the "
           "trajectory shape with each run's mean removed from the standardised "
           "representation $z$; and the full pool-standardised curve. Every row is evaluated "
           "with the pipeline's own protocol---one pick per \\emph{seed}, regret averaged over "
           "seeds and over checkpoints 10, 20 and 40---and Kendall $\\tau$ is against the "
           "final ranking, again per seed. Generated from results/kernel\\_variants.json.")
    return wrap("tab:kernel_variants", cap, "llcc",
                "pool & representation & top-1 regret & Kendall $\\tau$", rows, star=True)


def tab_drift():
    """How much the Gram matrix moves between checkpoints 10 and 40 (Prop. 1 is exact only at rank one)."""
    d = load_json("kernel_drift.json") or {}
    nro = load_json("near_rank_one.json") or {}
    rows = []
    for ds, pl in POOL_ORDER:
        v = d.get(f"{ds}/{pl}")
        if not v:
            continue
        c = (nro.get(f"{ds}/{pl}") or {}).get("cen_drift")
        rows.append("{} & {:.4f} & {:.4f} & {:.4f} & {} & {:.1f}$^\\circ$ & {:.3f} & {:.1f}$^\\circ$ & {:.1f}$^\\circ$".format(
            POOL_LABEL[(ds, pl)], v["rho1_t10"], v["rho1_t40"], v["frob_drift"],
            f"{c:.4f}" if c is not None else "---",
            v["axis_angle_deg"], v["eig_ratio"], v["dk_bound_deg"],
            v.get("dk_bound_c_deg", float("nan"))))
    cap = ("How far the Gram matrix actually moves between checkpoints 10 and 40, per seed and "
           "averaged (results/kernel\\_drift.json, results/near\\_rank\\_one.json). "
           "$\\rho_1(t)$ is the first singular share at checkpoint $t$; raw drift is "
           "$\\|K_{10}-K_{40}\\|_F/\\|K_{40}\\|_F$; $JKJ$ drift is the same ratio for the "
           "centred matrix the ranker actually consumes; rotation is the angle between the "
           "leading centered-Gram eigenvectors; $\\lambda_2/\\lambda_1$ is the eigen-gap at "
           "$t=40$; and the last two columns are the Davis--Kahan bounds "
           "$\\arcsin(\\|\\Delta K\\|_2/\\delta)$, for the raw kernel and for $JKJ$. No cell is "
           "certified by the bound (Section~\\ref{sec:what}); the pick is stable, the "
           "certificate is not.")
    return wrap("tab:drift", cap, "lcccccccc",
                "pool & $\\rho_1(10)$ & $\\rho_1(40)$ & raw drift & $JKJ$ drift & "
                "rotation & $\\lambda_2/\\lambda_1$ & DK (raw $K$) & DK ($JKJ$)", rows,
                size="\\footnotesize", colsep="2pt", star=True)


def tab_extra_baselines():
    """The stronger free baselines and DTW, paired against B0 at the seed level."""
    d = load_json("extras_baselines.json") or {}
    per = d.get("per_pool", {})
    rows, fam = [], []
    for ds, pl in POOL_ORDER:
        e = per.get(f"{ds}/{pl}")
        if not e:
            continue
        for rk in ("B0_mean", "B0_last3", "B0_vloss", "DTW"):
            v = (e.get("delta") or {}).get(rk)
            if not v:
                continue
            fam.append((ds, pl, rk, v))
    # Holm over the family of 4 pools x 4 baselines, identical rows at p=1
    def _holm(ps):
        m = len(ps)
        order = sorted(range(m), key=lambda i: ps[i])
        adj = [0.0] * m
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (m - rank) * ps[i]))
            adj[i] = running
        return adj
    ps = [1.0 if v.get("identical") else float(v.get("p_perm") or 1.0) for _, _, _, v in fam]
    adj = _holm(ps) if ps else []
    last = None
    for (ds, pl, rk, v), pa in zip(fam, adj):
        if last is not None and last != (ds, pl):
            rows.append("\\midrule")
        last = (ds, pl)
        rows.append("{} & {} & {:+.4f} & {} & {}".format(
            POOL_LABEL[(ds, pl)], XB_LABEL[rk], 100 * v["delta"],
            pstr(v.get("p_perm")), pstr(pa)))
    cap = ("Baselines that are cheaper than, or as cheap as, the kernel, paired against the "
           "free validation ranking at the seed level. $\\Delta$ is the mean over checkpoints "
           "of $\\mathrm{SR}_{\\text{ranker}}-\\mathrm{SR}_{B0}$ in percentage points "
           "(negative = the alternative is better than B0); $p_{\\mathrm{ex}}$ is the exact "
           "paired sign-flip test and $p_{\\mathrm{Holm}}$ corrects it over the sixteen tests "
           "of this table (four pools by four baselines). The running mean and the "
           "last-three mean smooth the "
           "observable stream; validation loss uses the kernel's own modality; DTW orders "
           "runs by the distance of their prefix to the current leader's prefix and returns "
           "the leader by construction. Generated from results/extras\\_baselines.json.")
    return wrap("tab:extra_baselines", cap, "llccc",
                "pool & baseline & $\\Delta$ (pp) & $p_{\\mathrm{ex}}$ & "
                "$p_{\\mathrm{Holm}}$", rows, size="\\footnotesize", colsep="2pt")


def tab_lcbench():
    """External replication: normalised regret per ranker, split by pool family, and the delta vs B0."""
    d = load_json("lcbench_summary.json") or {}
    by = ((d.get("paired_delta_kernel_minus_B0") or {}).get("by_ranker") or {})
    nr = d.get("nr") or {}
    if not by:
        return ""
    fam_mean = {}
    TS = ("t10", "t20", "t30", "t40")     # must match the pooled delta's checkpoint grid
    for fam in ("random6", "random20", "tight6"):
        fv = nr.get(fam) or {}
        for rk in ("B0", "level", "kpca", "krr", "extrap", "learned", "learned_novalacc"):
            vals = [v.get(rk) for k, v in fv.items() if k in TS and isinstance(v, dict)]
            vals = [x for x in vals if x is not None]
            fam_mean[(fam, rk)] = float(sum(vals) / len(vals)) if vals else float("nan")
    rows = []
    for rk in ("level", "kpca", "krr", "extrap", "learned", "learned_novalacc"):
        v = (by.get(rk) or {}).get("all")
        if not v:
            continue
        rows.append("{} & {:.3f} & {:.3f} & {:.3f} & {:+.4f} & [{:+.4f}, {:+.4f}] & {:.0f}\\%".format(
            LCB_LABEL[rk], fam_mean[("random6", rk)], fam_mean[("random20", rk)],
            fam_mean[("tight6", rk)], v["mean_delta"], v["ci95"][0], v["ci95"][1],
            100 * v["share_pools_better"]))
    b0 = (by.get("kpca") or {}).get("all", {}).get("mean_nr_B0")
    if b0 is not None:
        rows.insert(0, "B0 (free baseline) & {:.3f} & {:.3f} & {:.3f} & --- & --- & ---".format(
            fam_mean[("random6", "B0")], fam_mean[("random20", "B0")],
            fam_mean[("tight6", "B0")]))
    cap = ("External replication on \\nLcbNDatasets{} LCBench datasets (\\nLcbNPools{} pools; "
           "median top-1 gap \\nLcbGapMedianPp{} points, so most pools cannot resolve their "
           "own top two). "
           "Normalised regret \\eqref{eq:normregret}, averaged over checkpoints 10, 20, 30 and "
           "40, separately for the random six-configuration, random twenty-configuration and "
           "near-tie families; the last three columns are the paired difference from the free "
           "baseline over all pools (positive = worse), its 95\\% interval from a bootstrap "
           "that resamples datasets, and the share of pools on which the ranker beats the free "
           "baseline. Generated from results/lcbench\\_summary.json.")
    return wrap("tab:lcbench", cap, "lcccccc",
                "ranker & NR r6 & NR r20 & NR tight & $\\Delta$ & 95\\% CI & beats B0",
                rows, size="\\footnotesize", colsep="2pt", star=True)


def tab_weighting():
    by = defaultdict(dict)
    for r in load_csv("aurc.csv"):
        by[(r["dataset"], r["pool"], r["t"])][r["ranker"]] = r
    rows = []
    for metric, label in [("sr_top1", "$k=1$ (simple regret)"),
                          ("aurc_mean", "uniform (main text)"),
                          ("caurc_invk", "inverse-$k$")]:
        per = defaultdict(list)
        for (ds, pool, _t), v in by.items():
            if "LTK_kpca" in v and "B0_valacc" in v:
                per[(ds, pool)].append(float(v["LTK_kpca"][metric])
                                       - float(v["B0_valacc"][metric]))
        allv = [x for v in per.values() for x in v]
        pooled = sum(allv) / len(allv)
        c10 = per.get(("cifar10", "cross"), [0.0])
        c100 = per.get(("cifar100", "cross"), [0.0])
        rows.append("{} & {:+.6f} & {:+.6f} & {:+.6f}".format(
            label, pooled, sum(c10) / len(c10), sum(c100) / len(c100)))
    cap = ("$\\Delta$ between LTK--kPCA and the free baseline (negative favours the kernel) "
           "under three weightings over the top-$k$ axis, pooled over pools and checkpoints. "
           "The pooled $k=1$ entry is the number the manuscript quotes as its primary "
           "endpoint. Generated from results/aurc.csv.")
    return wrap("tab:weighting", cap, "lccc",
                "weighting & pooled $\\Delta$ & CIFAR-10 & CIFAR-100 cross", rows)


def tab_fcr():
    agg = {}
    for r in load_csv("fcr_split.csv"):
        k = (r["dataset"], r["pool"], r["ranker"])
        agg.setdefault(k, [0, 0])
        agg[k][0] += int(r["n_confident"])
        agg[k][1] += int(r["n_wrong"])
    rows = []
    for pool in [("cifar10", "cross"), ("cifar100", "cross"), ("cifar100", "sep2"),
                 ("cifar100", "vit")]:
        for ranker in ("B0_valacc", "LTK_kpca", "R1_krr", "RANDOM"):
            v = agg.get(pool + (ranker,))
            if not v or v[0] == 0:
                continue
            rows.append("{} & {} & {} & {} & {:.3f}".format(
                POOL_LABEL.get(pool, pool[1]), OP_LABEL.get(ranker, ranker),
                v[0], v[1], v[1] / v[0]))
        rows.append("\\midrule")
    if rows and rows[-1] == "\\midrule":
        rows.pop()
    cap = ("Confident events and wrong-winner events per ranker under the sample-split "
           "McNemar test, summed over seeds and checkpoints. The rate is descriptive: the "
           "events are not independent (they are seeds crossed with the analysed "
           "checkpoints), so the effective sample size is the seed count, not the event "
           "count. Generated from results/fcr\\_split.csv.")
    return wrap("tab:fcr", cap, "llccc",
                "pool & ranker & confident events & wrong winner & rate", rows)


def tab_screen():
    """Descriptive rho1 x tau_la table over LCBench pool-checkpoint cells (R-45)."""
    d = (load_json("lcbench_summary.json") or {}).get("two_by_two", {}).get("pooled_all_t")
    if not d:
        return ""
    rows = []
    cells = [
        ("high $\\rho_1$ (${>}0.97$), $\\tau_{\\ell a}=-1$", "rho1_gt097=True|tau_la_eq_m1=True"),
        ("high $\\rho_1$, $\\tau_{\\ell a}\\neq-1$", "rho1_gt097=True|tau_la_eq_m1=False"),
        ("low $\\rho_1$, $\\tau_{\\ell a}=-1$", "rho1_gt097=False|tau_la_eq_m1=True"),
        ("low $\\rho_1$, $\\tau_{\\ell a}\\neq-1$", "rho1_gt097=False|tau_la_eq_m1=False"),
    ]
    for label, key in cells:
        v = d.get(key)
        if not v:
            continue
        rows.append("{} & {} & {:.3f} & {:.3f} & {:.3f}".format(
            label, f"{v['n']:,}", v["mean_NR_level"], v["mean_NR_kpca"], v["mean_NR_B0"]))
    cap = ("The two measurements the decision rests on, crossed, over the "
           "\\nLcbNPools{} external pools at five checkpoints (pool-checkpoint cells); the "
           "cells are descriptive, not a calibrated rule. Where $\\tau_{\\ell a}=-1$ the level "
           "rule is exact and no curve-based ranker can beat it, whatever $\\rho_1$ is; where "
           "$\\tau_{\\ell a}\\neq-1$ the level rule costs about a seventh of the spread even at "
           "high $\\rho_1$. Entries are mean normalised regret.")
    return wrap("tab:screen", cap, "lcccc",
                "cell & $n$ & level & kPCA & B0", rows, size="\\footnotesize")


def tab_spectral():
    d = load_json("spectral_stats.json") or {}
    rows = []
    for ds, pl in POOL_ORDER:
        e = d.get(f"{ds}/{pl}")
        if not e:
            continue
        c = e["collapse"]
        one = "/".join(str(c[s]["events_single_point"]) for s in ("deff", "rank90", "cond"))
        stays = "/".join(str(c[s]["events"]) for s in ("deff", "rank90", "cond"))
        three = str(c["deff"]["events_three_consecutive"])
        rows.append("{} & {} & {} & {} & {} & {}".format(
            POOL_LABEL[(ds, pl)], one, stays, three,
            c["deff"]["censored"], e["n_runs"]))
    cap = ("Spectral collapse per run, under both definitions of the event. The columns give, "
           "in the order $d_{\\mathrm{eff}}$/rank90/condition number, the number of runs in "
           "which the statistic falls below half its peak (or, for the condition number, "
           "rises above twice its minimum) \\emph{at least once} after the extremum, and the "
           "number in which it \\emph{stays} there to the end of training---the definition the "
           "protocol registered. The third column redoes the participation-ratio event with "
           "the three-consecutive-checkpoint rule. Censored counts runs whose extremum falls "
           "in the last two checkpoints, so no post-extremum fall can be observed at all. The "
           "count depends on the statistic and on the definition, which is the paper's point. "
           "Generated from results/spectral\\_stats.json.")
    return wrap("tab:spectral", cap, "lccccc",
                "pool & 1-pt (deff/r90/cond) & stays & 3-pt (deff) & cens. & runs", rows,
                size="\\footnotesize", star=True)


def tab_probe():
    d = load_json("probe_size_check.json") or {}
    sizes = [250, 500, 1000, 2000, 5000, 10000]
    by = {r["probe_n"]: r for r in d.get("rows", [])}
    acc = " & ".join("{:.2f}".format(by[n]["deff_mean"]) if n in by else "---" for n in sizes)
    bias = " & ".join(("{:+.2f}\\%".format(100 * by[n]["rel_bias_vs_full"]) if n in by
                       else "---") for n in sizes)
    rows = ["$\\hat d_{\\mathrm{eff}}$ & " + acc, "bias (\\%) & " + bias]
    header = "$n_p$ & " + " & ".join(str(n) for n in sizes)
    cap = ("Probe-size dependence of the participation-ratio estimate on one trained model. "
           "Relative bias is measured against the full 10000-image test set; the 2000-image "
           "probe used throughout the paper is biased by under one percent.")
    return wrap("tab:probe", cap, "lcccccc", header, rows)


def tab_valacc():
    """Same kernel, same rankers, only the input switched to the validation-accuracy prefix."""
    d = load_json("valacc_kernel.json") or {}
    pools = d.get("pools") or {}
    rows = []
    for ds, pool in POOL_ORDER:
        v = pools.get(f"{ds}/{pool}")
        if not v:
            continue
        k = v.get("kpca") or {}
        r = v.get("krr") or {}
        rows.append("{} & kPCA & {:+0.3f} & {} & {} & KRR & {:+0.3f} & {} & {}".format(
            POOL_LABEL[(ds, pool)],
            float(k.get("delta_pp") or 0.0), pstr(k.get("p")), pstr(v.get("holm_kpca") or 1.0),
            float(r.get("delta_pp") or 0.0), pstr(r.get("p")), pstr(v.get("holm_krr") or 1.0)))
    if not rows:
        return ""
    sh = d.get("pick_same_share")
    rhos = [v.get("rho1_valacc_t20") for v in pools.values() if v.get("rho1_valacc_t20")]
    rng = "{:.2f}".format(min(rhos)) + "--" + "{:.2f}".format(max(rhos)) if rhos else "n/a"
    cap = ("Same kernel, same rankers, only the input switched: each pool-standardised curve "
           "is the validation-accuracy prefix instead of the training-loss prefix. "
           "$\\Delta$ is the paired seed-level mean difference from the free baseline in "
           "percentage points (positive = kernel worse). $p_{\\mathrm{ex}}$ is the exact "
           "paired sign-flip test and $p_{\\mathrm{Holm}}$ corrects it over the four pools "
           "for each ranker. The two kernels make the same top pick in "
           + ("{:.1f}".format(100 * float(sh)) if sh is not None else "n/a") +
           "\\% of (pool, seed, checkpoint) cells, because the validation-accuracy matrix "
           "is itself close to rank one ($\\rho_1=" + rng + "$ at $t=20$). Generated from "
           "results/valacc\\_kernel.json.")
    return wrap("tab:valacc", cap, "llccccccc",
                "pool & ranker & $\\Delta$ (pp) & $p_{\\mathrm{ex}}$ & "
                "$p_{\\mathrm{Holm}}$ & ranker & $\\Delta$ (pp) & $p_{\\mathrm{ex}}$ & "
                "$p_{\\mathrm{Holm}}$", rows, size="\\footnotesize", colsep="2pt", star=True)


GENERATORS = [
    ("tab_identifiability", tab_identifiability),
    ("tab_dmin", tab_dmin),
    ("tab_ops", tab_ops),
    ("tab_paired", tab_paired),
    ("tab_pooled", tab_pooled),
    ("tab_diag", tab_diag),
    ("tab_budget", tab_budget),
    ("tab_value", tab_value),
    ("tab_kernel_variants", tab_kernel_variants),
    ("tab_drift", tab_drift),
    ("tab_screen", tab_screen),
    ("tab_extra_baselines", tab_extra_baselines),
    ("tab_lcbench", tab_lcbench),
    ("tab_valacc", tab_valacc),
    ("tab_weighting", tab_weighting),
    ("tab_fcr", tab_fcr),
    ("tab_spectral", tab_spectral),
    ("tab_probe", tab_probe),
]



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    # move the an earlier round tables that no longer have a generator out of the way, so a stale
    # file cannot be \input by accident (deletion is not available in this sandbox)
    superseded = out / "_superseded"
    for stale in ("tab_tra.tex", "tab_delta.tex", "tab_delta_paired.tex"):
        p = out / stale
        if p.exists():
            superseded.mkdir(exist_ok=True)
            p.replace(superseded / stale)
            print("superseded", p)
    for name, fn in GENERATORS:
        tex = fn()
        if not tex:
            print("skip (no data)", name)
            continue
        (out / (name + ".tex")).write_text(tex, encoding="utf-8")
        print("wrote", out / (name + ".tex"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
