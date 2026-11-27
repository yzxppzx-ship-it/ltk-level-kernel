"""Correct the an earlier round statistical errors in the analysis layer.

an earlier round of the red team found five errors, all of the same kind: a paired quantity was
analysed as if it were independent samples. This script produces the corrected versions of
every affected number in one place, so the fixes are auditable and the paper can cite a
single file.

  A. IDENTIFIABILITY AT THE SEED-AVERAGED LEVEL.  The protocol's truth is the mean final
     accuracy over seeds, so its uncertainty is the seed-level standard error, not the
     binomial noise of one test set. We test the top-2 gap with a paired t-test over the
     seeds that both configurations share.
  B. CLUSTER BOOTSTRAP FOR THE MAIN COMPARISON.  The 48 (pool, checkpoint) units are not
     independent: checkpoints are nested in pools and autocorrelated. We resample pools and
     report a pool-cluster interval alongside the naive checkpoint-level one.
  C. TRUE RANK PARTIAL CORRELATION.  The earlier "partial" was a linear partial on raw
     scores. We compute Kendall partial correlations directly.
  D. SPECTRAL STATISTIC DIRECTIONS.  For the condition number, lower is better, so a
     *decline* is not collapse; the direction was inverted.
  E. KERNEL PROXY ON THE RANKER'S OWN INPUT.  The kernel is built on *training* losses, so
     the proxy R^2 must be computed on train_loss, not val_loss.

Output: results/stats_corrected.json
"""
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS_ROOT  # noqa: E402
from reliability import collapse_flags, exact_signflip, holm  # noqa: E402



def discover_pools(min_configs=6):
    """Every (dataset, pool) with at least `min_configs` configurations and >=2 seeds."""
    found = {}
    for d in glob.glob(str(RESULTS_ROOT / "runs" / "*")):
        if not os.path.isdir(d):
            continue
        m = os.path.basename(d).split("_")
        if len(m) < 4:
            continue
        ds, pool = m[0], m[1]
        try:
            idx, seed = int(m[2]), int(m[3][1:])
        except (ValueError, IndexError):
            continue
        found.setdefault((ds, pool), {}).setdefault(idx, set()).add(seed)
    return sorted(k for k, v in found.items() if len(v) >= min_configs)

def load_pool(ds, pool):
    runs = {}
    for d in glob.glob(str(RESULTS_ROOT / "runs" / f"{ds}_{pool}_*")):
        f = os.path.join(d, "metrics.jsonl")
        fin = os.path.join(d, "final.json")
        if not (os.path.exists(f) and os.path.exists(fin)):
            continue
        rows = [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()]
        if len(rows) < 40:
            continue
        parts = os.path.basename(d).split("_")
        idx, seed = int(parts[2]), int(parts[3][1:])
        runs.setdefault(idx, {})[seed] = dict(
            rows=rows, final=json.load(open(fin, encoding="utf-8"))["final_test_acc"])
    return runs


# ---------------------------------------------------------------- A
# an earlier round: the exact sign-flip test and Holm had a copy in delta_paired.py; both now
# delegate to reliability.py so the two cannot disagree.
_exact_signflip = exact_signflip
_holm = holm


def seed_paired_identifiability():
    out = {}
    for ds, pool in discover_pools():
        runs = load_pool(ds, pool)
        idxs = sorted(runs)
        mean = {i: float(np.mean([runs[i][s]["final"] for s in runs[i]])) for i in idxs}
        order = sorted(idxs, key=lambda i: -mean[i])
        a, b = order[0], order[1]
        seeds = sorted(set(runs[a]) & set(runs[b]))
        da = np.array([runs[a][s]["final"] for s in seeds])
        db = np.array([runs[b][s]["final"] for s in seeds])
        diff = da - db
        t, p = stats.ttest_rel(da, db)
        p_perm = _exact_signflip(diff)
        p_w = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else float("nan")
        # an earlier round (statistics review): the interval and the MDE used normal quantiles on a
        # variance estimated from S points, which is 20-25% too narrow at S=6.  Use the t
        # quantile for both, and the t-based power term for the MDE.
        df = max(1, len(seeds) - 1)
        tcrit = float(stats.t.ppf(0.975, df))
        tpow = float(stats.t.ppf(0.80, df))
        mde = (tcrit + tpow) * diff.std(ddof=1) / np.sqrt(len(seeds))
        gap = float(mean[a] - mean[b])
        se = diff.std(ddof=1) / np.sqrt(len(seeds))
        ci = [round(gap - tcrit * se, 5), round(gap + tcrit * se, 5)]
        out[f"{ds}/{pool}"] = dict(
            top1=a, top2=b, gap=round(gap, 5), n_seeds=len(seeds),
            paired_t=round(float(t), 3), p_value=round(float(p), 5),
            p_perm=round(float(p_perm), 5), p_wilcoxon=round(float(p_w), 4),
            ci95_gap=ci,
            mde_80=round(float(mde), 5), resolvable=bool(gap > mde),
            # Is the verdict a property of the pool, or of the seed budget? The same gap
            # tested on the first six seeds and on all seeds answers that directly, and it
            # is the quantity a designer needs: how many seeds must I buy to resolve this?
            seed_budget={
                str(n): dict(
                    mde_80=round(float((float(stats.t.ppf(0.975, max(1, n - 1)))
                                        + float(stats.t.ppf(0.80, max(1, n - 1))))
                                       * diff[:n].std(ddof=1) / np.sqrt(n)), 5),
                    p_perm=round(float(_exact_signflip(diff[:n])), 4),
                    resolvable=bool(gap > (float(stats.t.ppf(0.975, max(1, n - 1)))
                                           + float(stats.t.ppf(0.80, max(1, n - 1))))
                                    * diff[:n].std(ddof=1) / np.sqrt(n)))
                for n in sorted({6, len(seeds)}) if n <= len(seeds)})
        print(f"[A] {ds}/{pool}: gap={gap:.5f} CI={ci} MDE={mde:.5f} t={t:+.2f} "
              f"p={p:.4f} p_perm={p_perm:.4f} resolvable={gap > mde}")
    keys = list(out)
    if keys:
        adj = _holm(np.array([out[k]["p_perm"] for k in keys], float))
        for k, a_ in zip(keys, adj):
            out[k]["p_holm"] = round(float(a_), 4)
        print(f"[A] Holm over {len(keys)} pools: "
              + ", ".join(f"{k}={out[k]['p_holm']}" for k in keys))
    return out


# ---------------------------------------------------------------- B
def cluster_bootstrap_delta():
    """Interval for the pooled checkpoint-level delta.

    an earlier review found two physical errors here and one conceptual one:

      * `reported_ci=[-0.00013, 0.00016]` was a hard-coded literal that did not contain
        the point estimate it was attached to (+0.002640), and it was 9.8x narrower than
        the data support;
      * the "block bootstrap" used np.roll, which preserves the mean exactly, so every
        replicate equalled the observed value and the interval was zero-width;
      * with four pools, a percentile bootstrap over four clusters is not a 95% interval
        at all: it can only take 4^4/2 distinct shapes. It is reported as a
        *heterogeneity-aware* random-effects interval instead (t with 3 df, plus I^2),
        and that limitation is stated rather than hidden.
    """
    import csv
    rows = list(csv.DictReader(open(RESULTS_ROOT / "aurc_delta.csv", encoding="utf-8")))
    units = defaultdict(list)
    for r in rows:
        if r.get("d_sr", "") in ("", None):
            continue
        units[(r["dataset"], r["pool"])].append(float(r["d_sr"]))
    keys = sorted(units)
    allv = [x for k in keys for x in units[k]]
    obs = float(np.mean(allv))
    means = np.array([np.mean(units[k]) for k in keys], float)
    k = len(means)
    # random-effects (DerSimonian-Laird) interval over pools.
    # an earlier round (statistics review): the previous version divided the between-pool sum of
    # squares by the *mean* within-pool variance, which is not Cochran's Q; the resulting
    # I^2 was 0.91 where the standard estimator gives 0.48.  It also formed the interval
    # from the unweighted spread of the four pool means instead of the random-effects
    # standard error.  Both are replaced by the textbook estimator, with t on k-1 df.
    if k >= 2:
        var_i = np.maximum(np.array([np.var(units[kk], ddof=1) / len(units[kk])
                                     for kk in keys], float), 1e-18)
        w = 1.0 / var_i
        mean_w = float(np.sum(w * means) / np.sum(w))
        q = float(np.sum(w * (means - mean_w) ** 2))
        i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
        denom = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
        tau2 = max(0.0, (q - (k - 1)) / denom) if denom > 0 else 0.0
        wr = 1.0 / (var_i + tau2)
        se_pool = float(np.sqrt(1.0 / np.sum(wr)))
        tcrit = float(stats.t.ppf(0.975, k - 1))
        re_lo, re_hi = mean_w - tcrit * se_pool, mean_w + tcrit * se_pool
        obs_re = mean_w
    else:
        re_lo = re_hi = obs
        obs_re = obs
        se_pool = float("nan")
        i2 = float("nan")
    rng = np.random.default_rng(0)
    B = 8000
    pooled = []
    for _ in range(B):
        ks = rng.integers(0, k, k)
        pooled.append(np.mean([x for kk in ks for x in units[keys[kk]]]))
    lo, hi = np.percentile(pooled, [2.5, 97.5])
    # Checkpoint-level interval.  an earlier round: the 2.5/97.5 percentiles of the per-checkpoint
    # deltas are a *prediction interval for one checkpoint*, not a confidence interval for
    # the pooled mean, yet Table tab:pooled printed them as the interval of the pooled mean
    # (the point estimate sat far inside, so the cell looked wrong for the right reason).
    # A mean interval under the same -- explicitly wrong -- independence assumption is
    # mean +/- t_{.975,n-1} * sd/sqrt(n).  It is still descriptive: checkpoints are
    # autocorrelated pseudo-replicates.
    n_ck = len(allv)
    if n_ck > 1:
        se_ck = float(np.std(allv, ddof=1) / np.sqrt(n_ck))
        t_ck = float(stats.t.ppf(0.975, n_ck - 1))
        ck_lo, ck_hi = obs - t_ck * se_ck, obs + t_ck * se_ck
    else:
        ck_lo, ck_hi = obs, obs
    print(f"[B] pooled delta={obs:+.6f} pool-RE95=[{re_lo:+.6f},{re_hi:+.6f}] "
          f"4-cluster-percentile=[{lo:+.6f},{hi:+.6f}] ckpt-mean95="
          f"[{ck_lo:+.6f},{ck_hi:+.6f}] I2={i2:.2f}")
    return dict(pooled_delta=round(obs_re, 6), checkpoint_mean_delta=round(obs, 6),
                pool_re_ci=[round(re_lo, 6), round(re_hi, 6)],
                n_pools=int(k),
                i_squared=round(float(i2), 3),
                pool_percentile_ci_4clusters=[round(lo, 6), round(hi, 6)],
                ckpt_percentile_ci=[round(ck_lo, 6), round(ck_hi, 6)],
                ckpt_n=int(len(allv)),
                note=("four clusters cannot support a percentile 95% interval; the "
                      "random-effects t interval on 3 df is reported instead, with I^2 "
                      "for heterogeneity. The checkpoint-level interval is a mean "
                      "interval under an independence assumption that is false "
                      "(checkpoints are pseudo-replicates), so it is descriptive only."))


# ---------------------------------------------------------------- C + D + E
def partial_kendall(x, y, z):
    rxy = stats.kendalltau(x, y)[0]
    rxz = stats.kendalltau(x, z)[0]
    ryz = stats.kendalltau(y, z)[0]
    den = np.sqrt(max(1e-12, (1 - rxz ** 2) * (1 - ryz ** 2)))
    return float((rxy - rxz * ryz) / den)


def agreement_and_spectral():
    agree, spec, proxy = {}, {}, {}
    for ds, pool in discover_pools():
        runs = load_pool(ds, pool)
        idxs = sorted(runs)
        T = min(min(len(v["rows"]) for v in runs[i].values()) for i in idxs)
        # rank statistics that use the kernel's own input: negative mean TRAIN loss level
        level = {i: -float(np.mean([np.mean([r["train_loss"] for r in runs[i][s]["rows"][:T]])
                                    for s in runs[i]])) for i in idxs}
        fin = {i: float(np.mean([runs[i][s]["final"] for s in runs[i]])) for i in idxs}
        b0 = {i: float(np.mean([runs[i][s]["rows"][9]["val_acc"] for s in runs[i]]))
              for i in idxs}
        x = [level[i] for i in idxs]; y = [fin[i] for i in idxs]; z = [b0[i] for i in idxs]
        agree[f"{ds}/{pool}"] = dict(
            tau_level_final=round(float(stats.kendalltau(x, y)[0]), 3),
            tau_b0_final=round(float(stats.kendalltau(z, y)[0]), 3),
            partial_kendall_level_given_b0=round(partial_kendall(x, y, z), 3))
        # spectral directions.
        # an earlier review: the paper's Section 3.6 defines collapse as "falls below half the
        # peak AND STAYS THERE", while Section 7.1 says "sustained for three checkpoints"
        # and the code tested a single post-peak point. Three definitions, one number.
        # All three are now computed and reported separately, so the text can cite the one
        # it means. A "censoring" count is reported too, because a collapse that cannot be
        # observed before the budget ends is not evidence of absence.
        for stat in ("deff", "rank90", "cond", "log_lmin"):
            variants = {"single_point": 0, "stays": 0, "three_ckpts": 0, "censored": 0}
            censored = 0
            accs = []
            n_units = 0
            for i in idxs:
                for s in runs[i]:
                    v = np.array([r[stat] for r in runs[i][s]["rows"][:T]], dtype=float)
                    # an earlier round: one shared implementation of the event, so this block and
                    # results/spectral_stats.json cannot report different censoring counts
                    # (they did: len(post)<=1 here vs <=2 there).
                    fl = collapse_flags(v, stat)
                    if fl is None:
                        continue
                    n_units += 1
                    variants["single_point"] += int(fl["single_point"])
                    variants["stays"] += int(fl["stays"])
                    variants["three_ckpts"] += int(fl["three_consecutive"])
                    variants["censored"] += int(fl["censored"])
                    if fl["stays"]:
                        accs.append(runs[i][s]["rows"][-1]["val_acc"])
            censored = variants["censored"]
            spec.setdefault(f"{ds}/{pool}", {})[stat] = dict(
                events=variants["stays"],
                events_single_point=variants["single_point"],
                events_three_consecutive=variants["three_ckpts"],
                censored=censored,
                n=n_units,
                mean_final_acc_when_collapsed=round(float(np.mean(accs)), 4) if accs else None)
        # proxy R^2 on train_loss.
        # The curve must be the T-dimensional per-epoch curve (seed-averaged), not one
        # number per seed: the an earlier audit caught that a per-seed scalar matrix makes the
        # distance an exact function of the level by construction (R^2 = 1 trivially).
        curves = np.array([[np.mean([[r["train_loss"] for r in runs[i][s]["rows"][:T]]
                                     for s in runs[i]], axis=0) for i in idxs]][0])
        level_best = np.array([level[i] for i in idxs])      # level = -mean loss, higher better
        zsc = (curves - curves.mean(0)) / (curves.std(0) + 1e-12)
        D = np.linalg.norm(zsc[:, None, :] - zsc[None, :, :], axis=2)
        Dl = np.abs(level_best[:, None] - level_best[None, :])
        iu = np.triu_indices(len(idxs), k=1)
        r = float(stats.pearsonr(D[iu], Dl[iu])[0])
        truth = np.array([y[i] for i in idxs])
        pick = int(np.argmax(level_best))                   # lowest mean loss
        # correlation of mean training loss with log learning rate (cited in the text)
        lrs = np.array([runs[i][sorted(runs[i])[0]]["rows"][0]["lr"] for i in idxs])
        mean_loss = np.array([-level_best[i] for i in idxs])
        r_lr = float(stats.pearsonr(np.log10(lrs), mean_loss)[0])
        proxy[f"{ds}/{pool}"] = dict(r=round(r, 4), r2=round(r ** 2, 4),
                                     r_loglr_vs_trainloss=round(r_lr, 4),
                                     level_only_top1=pick,
                                     level_only_regret=round(float(truth.max() - truth[pick]), 6),
                                     truth_top1=int(np.argmax(truth)))
        print(f"[C/D/E] {ds}/{pool}: tau_level_final={agree[f'{ds}/{pool}']['tau_level_final']:+.3f} "
              f"partial={agree[f'{ds}/{pool}']['partial_kendall_level_given_b0']:+.3f} "
              f"proxy_r2(train)={r**2:.3f} cond_collapse={spec[f'{ds}/{pool}']['cond']['events']}")
    return agree, spec, proxy


def main():
    res = dict(
        seed_paired_identifiability=seed_paired_identifiability(),
        cluster_bootstrap=cluster_bootstrap_delta(),
    )
    agree, spec, proxy = agreement_and_spectral()
    res["agreement"] = agree
    res["spectral"] = spec
    res["kernel_proxy_trainloss"] = proxy
    (RESULTS_ROOT / "stats_corrected.json").write_text(json.dumps(res, indent=2),
                                                       encoding="utf-8")
    print("\nwrote results/stats_corrected.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
