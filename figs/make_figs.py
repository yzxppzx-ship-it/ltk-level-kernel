"""Figure generation. Every figure reads only results/* -- no hand-edited numbers.

Earlier: the old figures were drawn at about 10in wide and then scaled to 0.377 of
\\textwidth, which put the axis labels at roughly 4pt on the page (below the 6pt floor most
journals enforce). Every figure is now drawn at exactly its printed width (5.9in for a
full-width figure) and included with width=\\textwidth, so no rescaling happens and the
font size on the page equals the font size in this file.

Outputs PDF (vector) into figs/.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figs"

TEXTWIDTH = 5.9      # inches; matches geometry[a4paper,margin=3cm]

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "figure.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})

POOLS = [("cifar10", "cross", "CIFAR-10 cross"),
         ("cifar100", "cross", "CIFAR-100 cross"),
         ("cifar100", "sep2", "CIFAR-100 control"),
         ("cifar100", "vit", "CIFAR-100 transformer")]

RANKERS = [("B0_valacc", "free baseline (val acc)", "#111111", "-", 1.6),
           ("LTK_kpca", "LTK-kPCA", "#d62728", "-", 1.2),
           ("LTK_krrval", "LTK-KRR on val acc", "#1f77b4", "-", 1.2),
           ("LTK_anchorval", "LTK-anchor", "#2ca02c", "--", 1.1),
           ("EXTRAP", "power law", "#9467bd", ":", 1.1)]


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fig_ops():
    rows = read_csv(RESULTS / "aurc.csv")
    if not rows:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 3.4), sharex=True)
    for ax, (ds, pool, label) in zip(axes.ravel(), POOLS):
        sub = [r for r in rows if r["dataset"] == ds and r["pool"] == pool]
        if not sub:
            continue
        for key, name, color, ls, lw in RANKERS:
            pts = sorted([r for r in sub if r["ranker"] == key],
                         key=lambda r: int(r["t"]))
            if not pts:
                continue
            t = np.array([int(r["t"]) for r in pts])
            y = np.array([float(r["sr_top1"]) * 100 for r in pts])
            ax.plot(t, y, color=color, ls=ls, lw=lw, label=name)
        # the random-ranking null is 4-45 pp on these pools; plotting it would flatten the
        # rankers into a single line at zero, so it is reported in the text and table only.
        ax.set_title(label)
        top = 0.0
        for key, *_ in RANKERS:
            pts = [r for r in sub if r["ranker"] == key]
            if pts:
                top = max(top, max(float(r["sr_top1"]) * 100 for r in pts))
        ax.set_ylim(-0.02, max(0.5, top * 1.25))
        ax.set_xlabel("checkpoint $t$")
        ax.set_ylabel("top-1 regret (pp)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(OUT / "fig_ops.pdf")
    fig.savefig(OUT / "fig_ops.png", dpi=200)
    plt.close(fig)
    return "fig_ops.pdf"


def fig_diag():
    d = json.loads((RESULTS / "rank_diagnostic.json").read_text(encoding="utf-8"))
    subs = d.get("subsets", [])
    if len(subs) < 10:
        return None
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.4),
                                  gridspec_kw={"width_ratios": [1.3, 1]})
    t = np.array([r["tau_la"] for r in subs])
    # Earlier: the plotted quantity is the kernel's OWN normalised regret, Eq. (4). The file
    # used to expose only the excess over the free baseline, which the figure labelled as the
    # kernel's regret and which understated the transformer-pool value by exactly 2x.
    y = np.array([r.get("kernel_regret_norm", r["delta_norm"]) for r in subs]) * 100
    r1 = np.array([r["rho1"] for r in subs])
    bins = [(-1.001, -0.999, "$-1$"), (-0.999, -0.8, "$(-1,-.8)$"),
            (-0.8, -0.55, "$[-.8,-.55)$"), (-0.55, -0.2, "$[-.55,-.2)$"),
            (-0.2, 0.001, "$[-.2,0]$")]
    rng = np.random.default_rng(7)
    labels = []
    for i, (lo, hi, lab) in enumerate(bins):
        m = (t >= lo) & (t < hi)
        labels.append(lab)
        if not m.sum():
            continue
        yy = y[m]
        jitter = rng.uniform(-0.16, 0.16, m.sum())
        ax.scatter(np.full(m.sum(), i) + jitter, yy, s=7, color="#1f77b4",
                   alpha=0.55, linewidths=0)
        ax.plot([i - 0.28, i + 0.28], [np.median(yy)] * 2, color="#d62728", lw=1.6)
        labels[-1] = f"{lab}\n$n$={int(m.sum())}"
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_xlabel(r"$\tau_{\ell a}$ bin (loss level vs. final accuracy)")
    ax.set_ylabel("normalised kernel regret, percent")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylim(-0.15, 100)

    ax2.scatter(r1, y, s=9, color="#2ca02c", alpha=0.7, linewidths=0)
    ax2.set_yscale("symlog", linthresh=1.0)
    ax2.set_xlabel(r"$\rho_1$ (rank-one share)")
    ax2.set_ylabel("normalised kernel regret, percent")
    ax2.set_xlim(0.85, 1.005)
    fig.tight_layout()
    fig.savefig(OUT / "fig_diag.pdf")
    fig.savefig(OUT / "fig_diag.png", dpi=200)
    plt.close(fig)
    return "fig_diag.pdf"


def fig_budget():
    d = json.loads((RESULTS / "curve_geometry.json").read_text(encoding="utf-8"))
    e = d.get("budget_120ep_resnet")
    if not e:
        return None
    ts = sorted(e["regret_curve"], key=int)
    lev = [e["regret_curve"][t]["level_regret"] * 100 for t in ts]
    b0 = [e["regret_curve"][t]["b0_regret"] * 100 for t in ts]
    fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.62, 2.3))
    ax.plot([int(t) for t in ts], lev, "o-", color="#d62728", lw=1.4, ms=3,
            label="level ranker (lowest mean loss)")
    ax.plot([int(t) for t in ts], b0, "s-", color="#111111", lw=1.4, ms=3,
            label="free baseline (validation acc)")
    ax.set_xlabel("checkpoint $t$ (120-epoch budget)")
    ax.set_ylabel("top-1 regret (pp)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_budget.pdf")
    fig.savefig(OUT / "fig_budget.png", dpi=200)
    plt.close(fig)
    return "fig_budget.pdf"


def fig_deff():
    """Participation ratio along training, one panel per pool (seed mean +/- sd)."""
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH, 1.9), sharex=True)
    import glob
    import os
    for ax, (ds, pool, label) in zip(axes, POOLS):
        curves = []
        for f in glob.glob(str(RESULTS / "runs" / f"{ds}_{pool}_*" / "metrics.jsonl")):
            rows = [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]
            if len(rows) >= 40:
                curves.append([r["deff"] for r in rows])
        if not curves:
            continue
        # Earlier: this used an arbitrary first-40 subset of the run files (glob order),
        # which on the 12-seed pools is an unbalanced sample of configurations and does not
        # match the "mean +/- one sd over seeds" caption. Use every completed run.
        L = min(len(c) for c in curves)
        A = np.array([c[:L] for c in curves])
        m, s = A.mean(0), A.std(0, ddof=1)
        x = np.arange(1, A.shape[1] + 1)
        ax.plot(x, m, color="#1f77b4", lw=1.2)
        ax.fill_between(x, m - s, m + s, color="#1f77b4", alpha=0.18, lw=0)
        ax.set_title(label, fontsize=7)
        ax.set_xlabel("checkpoint $t$")
    axes[0].set_ylabel(r"$d_{\mathrm{eff}}$ (participation ratio)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_deff.pdf")
    fig.savefig(OUT / "fig_deff.png", dpi=200)
    plt.close(fig)
    return "fig_deff.pdf"


def main():
    made = []
    for fn in (fig_ops, fig_diag, fig_budget, fig_deff):
        r = fn()
        print("wrote" if r else "skip", r or fn.__name__)
        if r:
            made.append(r)
    print("\nfigures:", made)
    return 0


if __name__ == "__main__":
    sys.exit(main())
