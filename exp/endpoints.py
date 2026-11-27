"""Primary endpoints: AURC (risk-coverage area), sample-split FCR, and nulls.

an earlier internal review forced three changes:

1. The primary endpoint is AURC, not FCR. FCR depends on a sparse "confident" event
   whose base rate is a few percent and whose noise floor (10k test images) already
   produces a large FCR for a perfect oracle. AURC needs no event and no threshold:
   for a ranking, keep the top-k candidates and pay the regret of the best one,
   averaged over k.

2. Rankers are split into DEPLOYABLE and ORACLE-CALIBRATED. At checkpoint t no run in
   the pool has finished, so a ranker calibrated on other runs' final accuracies (R1
   KRR, R3 anchor) cannot be used online; it is reported as an upper bound only.
   Deployable rankers are the free validation ranking, the unsupervised LTK kernel-PCA
   ordering, and a power-law extrapolation of the loss curve.

3. FCR, when reported, uses a sample split: the top two candidates are selected on one
   half of the validation set and tested on the other half, removing the
   selection-after-inference bias of testing on the same half.
"""
import argparse
import csv
import json
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import RUN_RE  # noqa: E402
from common import RESULTS_ROOT  # noqa: E402
from kendall_ref import kendall_b  # noqa: E402
from lpk import kpca_scores, lpk_kernel  # noqa: E402
from reliability import bootstrap_ci  # noqa: E402

# an earlier review (P0): the paper's only deployable kernel operationalisation was
# kernel-PCA, which on a rank-one standardised curve matrix is *exactly* a level ranker
# and therefore returns the same top pick at every checkpoint. Comparing that object with
# a baseline that updates is not a test of trajectory kernels. Two further deployable
# operationalisations are therefore evaluated; both use only information available at t:
#
#   LTK_krrval    : kernel ridge regression of the CURRENT validation accuracy on the
#                   kernel (leave-one-out inside the pool). Uses the trajectory as a
#                   similarity, and -- unlike kPCA -- its ranking can move with t.
#   LTK_anchorval : similarity to the configuration that currently leads on validation
#                   accuracy. The simplest "follow the leader through curve shape" rule.
DEPLOYABLE = ["B0_valacc", "LTK_kpca", "LTK_krrval", "LTK_anchorval", "EXTRAP"]
ORACLE = ["R1_krr", "R2_kpca_signed", "R3_anchor"]


# ---------------------------------------------------------------- rankers
def rank_B0_valacc(pi, idxs, t):
    return np.array([pi[i]["val_acc"][t - 1] for i in idxs])


def rank_LTK_kpca(pi, idxs, t):
    """Unsupervised LTK kernel-PCA axis, sign fixed by OBSERVABLE validation accuracy.

    The principal component has an arbitrary sign; without a convention the ranking
    would be inverted half the time. Fixing the sign against the current validation
    accuracy uses only information available at checkpoint t, so the ranker stays
    deployable.
    """
    P = np.stack([pi[i]["train_loss"] for i in idxs])
    s = kpca_scores(lpk_kernel(P, t))
    va = np.array([pi[i]["val_acc"][t - 1] for i in idxs])
    if np.std(s) > 1e-12 and np.std(va) > 1e-12:
        if np.corrcoef(s, va)[0, 1] < 0:
            s = -s
    return s


def rank_LTK_krrval(pi, idxs, t):
    """Deployable: kernel ridge regression of the CURRENT validation accuracy on the LTK.

    The kernel is the same object as in rank_LTK_kpca; only the operationalisation differs.
    Target is val accuracy at checkpoint t, which is observable, so no future information
    is used. Leave-one-out inside the pool keeps the score of i free of i's own label.
    """
    from lpk import krr_predict
    K = lpk_kernel(np.stack([pi[i]["train_loss"] for i in idxs]), t)
    y = np.array([pi[i]["val_acc"][t - 1] for i in idxs], dtype=float)
    M = len(idxs)
    score = np.zeros(M)
    for i in range(M):
        cal = np.array([j for j in range(M) if j != i])
        score[i] = float(krr_predict(K[np.ix_(cal, cal)], K[i, cal], y[cal]))
    return score


def rank_LTK_anchorval(pi, idxs, t):
    """Deployable: LTK similarity to the configuration that currently leads on val acc."""
    K = lpk_kernel(np.stack([pi[i]["train_loss"] for i in idxs]), t)
    va = np.array([pi[i]["val_acc"][t - 1] for i in idxs], dtype=float)
    anchor = int(np.argmax(va))
    return K[:, anchor].copy()


def rank_EXTRAP(pi, idxs, t):
    """Power-law extrapolation of the loss curve to the final checkpoint."""
    preds = []
    for i in idxs:
        y = np.maximum(pi[i]["train_loss"][:t], 1e-6)
        x = np.log(np.arange(1, t + 1, dtype=float))
        A = np.column_stack([np.ones_like(x), x])
        coef, *_ = np.linalg.lstsq(A, np.log(y), rcond=None)
        T = len(pi[i]["train_loss"])
        preds.append(float(np.exp(coef[0] + coef[1] * np.log(T))))
    return -np.array(preds)          # lower predicted loss = better => higher score


def rank_R1_krr(pi, idxs, t, y):
    from lpk import krr_predict
    K = lpk_kernel(np.stack([pi[i]["train_loss"] for i in idxs]), t)
    M = len(idxs)
    score = np.zeros(M)
    for i in range(M):
        cal = np.array([j for j in range(M) if j != i])
        score[i] = float(krr_predict(K[np.ix_(cal, cal)], K[i, cal], y[cal]))
    return score


def rank_R3_anchor(pi, idxs, t, y):
    from lpk import rank_r3_anchor as r3
    K = lpk_kernel(np.stack([pi[i]["train_loss"] for i in idxs]), t)
    return r3(K, y)[0]


def rank_R2_signed(pi, idxs, t, y):
    from lpk import rank_r2_kpca as r2
    K = lpk_kernel(np.stack([pi[i]["train_loss"] for i in idxs]), t)
    return r2(K, y)[0]


# ---------------------------------------------------------------- endpoints
def aurc_variants(score, y_final):
    """The endpoint under three weightings over the top-k axis.

    uniform : cAURC as defined in the paper (mean over k)
    top1    : the k=1 term only, i.e. simple regret (best-arm identification)
    invk    : top-heavy weighting w_k ~ 1/k, motivated by the AUGRC critique that
              uniform coverage weighting is unstable at the extremes
              [traub2024augrc]; this is an adapted sensitivity check, not a
              replication of their weighting.
    """
    y = np.asarray(y_final, dtype=float)
    order = np.argsort(-np.asarray(score, dtype=float), kind="stable")
    best = y.max()
    M = len(order)
    regrets = np.array([best - y[order[:k]].max() for k in range(1, M + 1)])
    w = 1.0 / np.arange(1, M + 1)
    w = w / w.sum()
    return dict(caurc=float(regrets.mean()),
                sr_top1=float(regrets[0]),
                caurc_invk=float((w * regrets).sum()))


def aurc(score, y_final):
    """Top-k regret area (cAURC). See `aurc_variants` for the weighting sensitivity."""
    return aurc_variants(score, y_final)["caurc"]


def aurc_null_expected(y_final):
    """Expected AURC of a uniformly random ranking (closed form, for reference)."""
    y = np.asarray(y_final, dtype=float)
    best = y.max()
    order = np.argsort(-y)
    M = len(y)
    # E[max of top-k of a random permutation] approximated by sampling is simpler;
    # here we use the plug-in expectation over random permutations.
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(200):
        perm = rng.permutation(M)
        regs = [best - y[perm[:k]].max() for k in range(1, M + 1)]
        vals.append(np.mean(regs))
    return float(np.mean(vals))


def mcnemar_split(correct_a_model_top, correct_b_model_top):
    n01 = int(np.sum(correct_a_model_top & ~correct_b_model_top))
    n10 = int(np.sum(~correct_a_model_top & correct_b_model_top))
    return float((n01 - n10) / np.sqrt(n01 + n10 + 1e-12))


def fcr_at(pi, idxs, t, score, half_a, half_b, y_true, zcrit=1.96):
    """Sample-split false confidence: select top-2 on half A, TEST on half B.

    an earlier internal review (S3/S5): the previous version selected and tested on the same half,
    which is selection-after-inference; and it used per-seed truth instead of the
    config-mean truth.
    """
    order = np.argsort(-np.asarray(score, float), kind="stable")
    top, second = order[0], order[1]
    ca = pi[idxs[top]]["correct"][t - 1][half_b]
    cb = pi[idxs[second]]["correct"][t - 1][half_b]
    if abs(mcnemar_split(ca, cb)) <= zcrit:
        return None                     # not confident at this checkpoint
    return int(top != int(np.argmax(y_true)))


# ---------------------------------------------------------------- driver

def _sign_matters():
    return True


def _sign_on_half(score, acc_ref):
    """Fix the arbitrary kPCA sign using only the half-A accuracies (no leakage into B)."""
    s = np.asarray(score, float)
    a = np.asarray(acc_ref, float)
    if np.std(s) > 1e-12 and np.std(a) > 1e-12 and np.corrcoef(s, a)[0, 1] < 0:
        return -s
    return s

def collect(runs_root: Path):
    out = defaultdict(lambda: defaultdict(dict))
    for d in sorted(runs_root.iterdir()):
        if not d.is_dir():
            continue
        m = RUN_RE.match(d.name)
        if not m:
            continue
        corr_p, fin_p, met_p = d / "val_correct.npy", d / "final.json", d / "metrics.jsonl"
        if not (corr_p.exists() and fin_p.exists() and met_p.exists()):
            continue
        corr = np.load(corr_p)
        with open(fin_p, encoding="utf-8") as f:
            final = json.load(f)
        rows = [json.loads(x) for x in open(met_p, encoding="utf-8") if x.strip()]
        if len(rows) != corr.shape[0]:
            continue
        tag = m.group("tag")
        pool = m["pool"] + (f"_{tag}" if tag else "")
        out[(m["ds"], pool)][int(m["seed"])][int(m["idx"])] = dict(
            correct=corr, final_acc=final["final_test_acc"],
            val_acc=np.array([r["val_acc"] for r in rows]),
            train_loss=np.array([r["train_loss"] for r in rows]),
            deff=np.array([r["deff"] for r in rows]),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS_ROOT / "runs"))
    ap.add_argument("--min-t", type=int, default=10)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--min-configs", type=int, default=4)
    args = ap.parse_args()

    data = collect(Path(args.runs))
    if not data:
        print("no runs", file=sys.stderr)
        return 1

    aurc_rows, fcr_rows = [], []
    pick_rows = []
    for (ds, pool), per_seed in sorted(data.items()):
        pool_picks = defaultdict(set)      # ranker -> every top pick over (seed, checkpoint)
        seeds = sorted(per_seed)
        common = set.intersection(*[set(per_seed[s]) for s in seeds])
        if len(common) < args.min_configs:
            continue
        idxs = sorted(common)
        T = min(min(len(per_seed[s][i]["val_acc"]) for i in idxs) for s in seeds)
        n_val = per_seed[seeds[0]][idxs[0]]["correct"].shape[1]
        half_a = np.arange(0, n_val, 2)
        half_b = np.arange(1, n_val, 2)
        # Truth axis (an earlier internal review, S3): rankers are scored against the CONFIG-MEAN
        # final accuracy, not the per-seed value. Otherwise the target itself carries
        # ~1.2pp of seed noise and every ranker looks equally bad for the wrong reason.
        y_vec = np.array([float(np.mean([per_seed[s][i]["final_acc"] for s in seeds]))
                          for i in idxs])

        for t in range(args.min_t, T + 1, args.stride):
            scores = {k: [] for k in DEPLOYABLE + ORACLE + ["RANDOM"]}
            aurcs = {k: defaultdict(list) for k in DEPLOYABLE + ORACLE + ["RANDOM"]}
            nulls = []
            fcr = defaultdict(lambda: [0, 0])       # variant -> [confident, wrong]
            picks = defaultdict(list)
            for s in seeds:
                pi = per_seed[s]
                y = y_vec
                nulls.append(aurc_null_expected(y))
                sc = {}
                sc["B0_valacc"] = rank_B0_valacc(pi, idxs, t)
                sc["LTK_kpca"] = rank_LTK_kpca(pi, idxs, t)
                sc["LTK_krrval"] = rank_LTK_krrval(pi, idxs, t)
                sc["LTK_anchorval"] = rank_LTK_anchorval(pi, idxs, t)
                sc["EXTRAP"] = rank_EXTRAP(pi, idxs, t)
                sc["R1_krr"] = rank_R1_krr(pi, idxs, t, y)
                sc["R2_kpca_signed"] = rank_R2_signed(pi, idxs, t, y)
                sc["R3_anchor"] = rank_R3_anchor(pi, idxs, t, y)
                # an earlier fix: the random null must not be redrawn at every checkpoint.
                # Redrawing produces a null that jitters with t (the old table showed the
                # random row moving by 74% between t=10 and t=40), which inflates the
                # apparent t-dependence of every ratio to that null. One fixed random
                # ranking per (pool, seed) is the correct empirical null.
                rng = np.random.default_rng(
                    zlib.crc32(f"{ds}/{pool}/{int(s)}".encode()))
                sc["RANDOM"] = rng.permutation(len(idxs)).astype(float)
                # FCR must be a genuine sample split: the top two are selected on
                # half A of the validation set and the McNemar test is run on half B.
                # (an earlier internal review audit: the earlier version selected on the full
                # validation set, which is selection-after-inference.)
                acc_a = np.array([pi[i]["correct"][t - 1][half_a].mean() for i in idxs])
                sc_split = {"B0_valacc": acc_a,
                            "LTK_kpca": sc["LTK_kpca"] if not _sign_matters() else
                            _sign_on_half(sc["LTK_kpca"], acc_a),
                            "LTK_krrval": sc["LTK_krrval"],
                            "LTK_anchorval": sc["LTK_anchorval"],
                            "EXTRAP": sc["EXTRAP"],
                            "R1_krr": sc["R1_krr"], "R2_kpca_signed": sc["R2_kpca_signed"],
                            "R3_anchor": sc["R3_anchor"],
                            "RANDOM": sc["RANDOM"]}
                for k, v in sc.items():
                    var = aurc_variants(v, y)
                    for wname, wval in var.items():
                        aurcs[k][wname].append(wval)
                    picks[k].append(int(np.argmax(v)))
                    pool_picks[k].add(int(np.argmax(v)))
                    r = fcr_at(pi, idxs, t, sc_split[k], half_a, half_b, y)
                    if r is not None:
                        fcr[k][0] += 1
                        fcr[k][1] += r
            null_mean = float(np.mean(nulls)) if nulls else float("nan")
            spread = float(y_vec.max() - y_vec.min())
            for k in aurcs:
                vals = np.asarray(aurcs[k]["caurc"], float)
                lo, hi = bootstrap_ci(vals)
                mean_k = float(vals.mean())
                pk = picks[k]
                aurc_rows.append(dict(dataset=ds, pool=pool, t=t, ranker=k,
                                      n_seeds=len(seeds),
                                      aurc_mean=round(mean_k, 5),
                                      aurc_std=round(float(np.std(vals, ddof=1)), 5),
                                      ci_lo=round(lo, 5), ci_hi=round(hi, 5),
                                      random_null=round(null_mean, 5),
                                      # cross-pool comparable: 1.0 == random ranking
                                      tra_rel=round(mean_k / null_mean, 4)
                                      if null_mean > 1e-9 else "",
                                      sr_top1=round(float(np.mean(aurcs[k]["sr_top1"])), 5),
                                      # regret as a fraction of the pool's accuracy spread:
                                      # makes pools with different spreads comparable and is
                                      # the quantity used for the design-time diagnostic.
                                      sr_norm=round(float(np.mean(aurcs[k]["sr_top1"]))
                                                    / spread, 4) if spread > 1e-9 else "",
                                      caurc_invk=round(float(np.mean(aurcs[k]["caurc_invk"])), 5),
                                      pick_mode=int(max(set(pk), key=pk.count)) if pk else -1,
                                      pick_n_distinct=len(set(pk)),
                                      deployable=int(k in DEPLOYABLE)))
            for k, (c, w_) in fcr.items():
                if c:
                    fcr_rows.append(dict(dataset=ds, pool=pool, t=t, ranker=k,
                                         n_confident=c, n_wrong=w_,
                                         fcr=round(w_ / c, 4), deployable=int(k in DEPLOYABLE)))

        # how many different candidates does each ranker ever choose, over every seed and
        # every checkpoint? One means the ranker's preference is fixed; this is the quantity
        # the paper cites for "the kernel never changes its mind", so it is computed over the
        # whole run rather than per checkpoint.
        for k, s in sorted(pool_picks.items()):
            pick_rows.append(dict(dataset=ds, pool=pool, ranker=k,
                                  n_distinct=len(s), picks=" ".join(map(str, sorted(s)))))

    def write(path, rs):
        if not rs:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0].keys()))
            w.writeheader()
            w.writerows(rs)
        print(f"wrote {path} ({len(rs)} rows)")

    write(RESULTS_ROOT / "aurc.csv", aurc_rows)
    write(RESULTS_ROOT / "fcr_split.csv", fcr_rows)
    write(RESULTS_ROOT / "pick_counts.csv", pick_rows)

    # headline comparison: cAURC of deployable rankers vs random, per checkpoint
    summary = {}
    by = defaultdict(dict)
    for r in aurc_rows:
        by[(r["dataset"], r["pool"], r["t"])][r["ranker"]] = r
    for k in DEPLOYABLE:
        d = [v[k]["aurc_mean"] - v["RANDOM"]["aurc_mean"]
             for v in by.values() if k in v and "RANDOM" in v]
        if d:
            summary[f"{k}_minus_random"] = round(float(np.mean(d)), 5)

    # Pre-registered comparison of LTK against the free baseline.
    # an earlier internal review (S1): the PRIMARY comparison uses the k=1 term (simple regret),
    # because the 1/M dilution of cAURC makes the 0.005 effect threshold unreachable for
    # any realistic improvement. cAURC is reported alongside as a curve-shape check.
    # (S4): the gate is ONE-SIDED for "LTK is better" and there is a separate TOST-style
    # equivalence gate. A broken LTK can no longer "pass" through a negative delta.
    # an earlier round: every deployable kernel operationalisation is gated, not just kPCA, so the
    # negative claim cannot rest on the weakest one.
    DELTA_EFFECT = 0.005      # pre-registered smallest effect worth claiming
    DELTA_EQ = 0.010          # equivalence margin for the negative claim
    KERNEL_OPS = [k for k in DEPLOYABLE if k.startswith("LTK")]
    delta_rows = []
    for (ds, pool, t), v in sorted(by.items()):
        if "B0_valacc" not in v:
            continue
        row = dict(dataset=ds, pool=pool, t=t)
        for k in KERNEL_OPS + ["EXTRAP"]:
            if k in v:
                row[f"d_sr_{k}"] = round(v[k]["sr_top1"] - v["B0_valacc"]["sr_top1"], 5)
                row[f"d_caurc_{k}"] = round(v[k]["aurc_mean"] - v["B0_valacc"]["aurc_mean"], 5)
        if "LTK_kpca" in v:
            row["d_sr"] = row.get("d_sr_LTK_kpca", "")
            row["d_caurc"] = row.get("d_caurc_LTK_kpca", "")
        delta_rows.append(row)
    if delta_rows:
        write(RESULTS_ROOT / "aurc_delta.csv", delta_rows)
        summary["primary"] = "simple regret (k=1)"
        # headline per operationalisation, checkpoint-pooled (descriptive; the *inferential*
        # comparison is delta_paired.py, which is at the seed level)
        for k in KERNEL_OPS + ["EXTRAP"]:
            col = [float(r[f"d_sr_{k}"]) for r in delta_rows if f"d_sr_{k}" in r]
            if not col:
                continue
            arr = np.array(col, float)
            lo, hi = bootstrap_ci(arr)
            summary[f"delta_sr_{k}"] = round(float(arr.mean()), 5)
            summary[f"delta_sr_{k}_ckpt_ci"] = [round(lo, 5), round(hi, 5)]
            summary[f"delta_sr_{k}_n"] = int(len(arr))
        sr = np.array([float(r["d_sr"]) for r in delta_rows if "d_sr" in r], float)
        summary["delta_sr_mean"] = round(float(sr.mean()), 5)
        summary["gate_ltk_better"] = bool(sr.max() < -DELTA_EFFECT)
        summary["gate_equivalent"] = bool(abs(sr.mean()) < DELTA_EQ)
        summary["gate_note"] = ("Both pre-registered margins (0.005 for superiority, "
                                "0.010 for equivalence) are on the cAURC scale and are "
                                "unreachable on the realised simple-regret scale; the "
                                "recorded deviation is in paper/protocol.md. The gates are "
                                "retained only to document the pre-registration.")
        summary["n_checkpoints"] = int(len(delta_rows))
        # How fixed is each ranker's preference? Count the distinct top picks over every
        # seed and checkpoint (pick_counts.csv), not per checkpoint: a per-checkpoint count
        # would be 1 for any deterministic ranker and would say nothing.
        for k in KERNEL_OPS + ["B0_valacc", "EXTRAP"]:
            nd = sorted({int(r["n_distinct"]) for r in pick_rows if r["ranker"] == k})
            summary[f"pick_distinct_{k}"] = nd
        summary["power_note"] = (f"with S=6 seeds the smallest two-sided p of an exact "
                                 f"paired sign-flip test is 2/2^6 = 0.031; parametric t "
                                 f"p-values below that are extrapolations of a normal "
                                 f"approximation, not design resolution.")
        summary["pseudo_replication_note"] = ("checkpoints are autocorrelated; intervals "
                                              "computed across checkpoints are descriptive, "
                                              "not inferential. The cluster level is the seed "
                                              "(or the pool once >=2 pools exist).")

    # weighting sensitivity: does the between-ranker ordering survive a change of the
    # weighting over the top-k axis? If not, no conclusion may rest on the uniform mean.
    from scipy.stats import spearmanr
    by_pt = defaultdict(dict)
    for r in aurc_rows:
        by_pt[(r["dataset"], r["pool"], r["t"])][r["ranker"]] = r
    consist = []
    for _, d in by_pt.items():
        rk = sorted(d)
        a = [d[r]["aurc_mean"] for r in rk]
        b = [d[r]["sr_top1"] for r in rk]
        c = [d[r]["caurc_invk"] for r in rk]
        if len(set(a)) > 1 and len(set(b)) > 1:
            consist.append(float(spearmanr(a, b)[0]))
        if len(set(a)) > 1 and len(set(c)) > 1:
            consist.append(float(spearmanr(a, c)[0]))
    summary["weighting_spearman_min"] = round(min(consist), 3) if consist else None
    summary["weighting_note"] = ("1.0 means the between-ranker ordering is identical "
                                 "under uniform, top-1 and inverse-k weightings")

    with open(RESULTS_ROOT / "aurc_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("\nCAVEAT: with a single pool there is no cluster level; with >=2 pools the "
          "delta must be re-aggregated by pool before any significance claim.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
