"""Deliverable 3 (an earlier round): the strongest learned curve predictor the logs can support.

The paper has been criticised for citing LCPFN without ever running a learned curve predictor.
This script runs the strongest version that 0-GPU logs allow: ridge regression on online
features of the loss prefix plus the run configuration, with the deployment protocol the
objection is about (fit on some pools, deploy on another).

Features per run at checkpoint t (all computable online, nothing after t is used)
------------------------------------------------------------------------------
  * train-loss prefix resampled to 10 log-spaced epochs in [1, t] (np.interp on the log
    grid -- linear in epoch, which is what "resampled" means here);
  * mean train loss over 1..t;
  * OLS slope of log(loss) vs log(epoch);
  * quadratic curvature: the x^2 coefficient of log(loss) ~ 1 + x + x^2, x=log(epoch);
  * residual sd of the log-log fit (2 dof);
  * validation accuracy at t;
  * validation-accuracy slope over the last three checkpoints max(1,t-2)..t;
  * configuration: log10 lr, log10(wd + 1e-8) (wd=0 is a real value in these pools, so a
    small offset is added before the log), aug (0/1), warmup_epochs, width, and the model
    family as one-hot (resnet, vit).
"learned_novalacc" is the same model with the two validation-accuracy features dropped, so
the paper can separate what the learner adds beyond the free baseline's own signal.

Target: the run's own final test accuracy, standardised WITHIN the training pool
(z-score against the training rows only), which removes dataset/pool difficulty. Ranking
inside a pool is invariant to that affine transform.

Protocols
---------
  P1 leave-one-configuration-out WITHIN each pool: for held-out configuration c the model
     is fitted on every run of the pool's other configurations and scores c's run for
     each seed; the pool is then ranked by those out-of-config predictions. No run ever
     contributes to its own score.
  P2 leave-one-POOL-out: the model is fitted on the runs of the other three pools (with an
     inner leave-one-config-out alpha search) and deployed on the held-out pool. This is
     the LCPFN analogue.

Alpha: ridge penalty chosen by an inner leave-one-configuration-out search over
{1e-4, 1e-3, 1e-2, 1e-1, 1, 10} minimising standardised MSE.

Reported per pool and t: SR of learned, learned_novalacc and B0; the seed-level paired
difference (mean over checkpoints of SR_learner - SR_B0, negative = learner better) with
the exact paired sign-flip p (floor 2/2^S) and Holm across the four pools.

Output: results/learned_ranker.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from baselines_extra import POOLS, TS, collect_runs, pool_view  # noqa: E402
from endpoints import rank_B0_valacc  # noqa: E402
from reliability import exact_signflip, holm  # noqa: E402

RESULTS_ROOT = HERE.parent / "results"
ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
FAMILIES = ("resnet", "vit")
Z80 = 1.959963985 + 0.841621234

FEATURE_NAMES = ([f"resampled_loss_logepoch_{k}" for k in range(10)]
                 + ["mean_loss", "loglog_slope", "loglog_curvature", "loglog_resid_sd",
                    "val_acc_t", "val_acc_slope_last3"]
                 + ["log10_lr", "log10_wd", "aug", "warmup_epochs", "width"]
                 + [f"family_{f}" for f in FAMILIES])
N_FEATURES = len(FEATURE_NAMES)
VALACC_IDX = (FEATURE_NAMES.index("val_acc_t"), FEATURE_NAMES.index("val_acc_slope_last3"))


# ------------------------------------------------------------------ features
def feature_row(run, t):
    loss = np.maximum(np.asarray(run["train_loss"][:t], dtype=float), 1e-6)
    eps = np.arange(1, t + 1, dtype=float)
    x = np.log(eps)
    yl = np.log(loss)
    A1 = np.column_stack([np.ones_like(x), x])
    c1, *_ = np.linalg.lstsq(A1, yl, rcond=None)
    resid = yl - A1 @ c1
    A2 = np.column_stack([A1, x * x])
    c2, *_ = np.linalg.lstsq(A2, yl, rcond=None)
    grid = np.geomspace(1.0, float(t), 10)
    res = np.interp(grid, eps, loss)
    va = np.asarray(run["val_acc"], dtype=float)
    k = min(3, t)
    if k >= 2:
        slope_va = float(np.polyfit(np.arange(t - k + 1, t + 1, dtype=float),
                                    va[t - k:t], 1)[0])
    else:
        slope_va = 0.0
    cfg = run["cfg"]
    fam = str(cfg.get("model", ""))
    conf = [np.log10(max(float(cfg.get("lr", 1e-3)), 1e-12)),
            np.log10(max(float(cfg.get("wd", 0.0)), 0.0) + 1e-8),
            float(bool(cfg.get("aug", False))),
            float(cfg.get("warmup_epochs", 0)),
            float(cfg.get("width", 1.0))] + [float(fam == f) for f in FAMILIES]
    return np.concatenate([res, [float(loss.mean()), float(c1[1]), float(c2[2]),
                                 float(resid.std(ddof=2)), float(va[t - 1]), slope_va],
                           conf])


def pool_rows(view, t, keep):
    """Rows ordered config-major then seed-minor, so a config's rows are contiguous."""
    X, y, gid, seeds_of = [], [], [], []
    for ci, i in enumerate(view["idxs"]):
        for s in view["seeds"]:
            X.append(feature_row(view["per"][s][i], t)[keep])
            y.append(float(view["per"][s][i]["final_acc"]))
            gid.append(ci)
            seeds_of.append(s)
    return (np.stack(X), np.array(y), np.array(gid), seeds_of)


# ------------------------------------------------------------------ ridge
def _std(Xtr, Xte):
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (Xtr - mu) / sd, (Xte - mu) / sd


def ridge_pred(Xtr, ytr, Xte, alpha):
    a, b = _std(Xtr, Xte)
    w = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ ytr)
    return b @ w


def select_alpha(X, y, gid, alphas=ALPHAS):
    """Inner leave-one-configuration-out ridge-penalty search."""
    best_alpha, best_mse = float(alphas[0]), np.inf
    for alpha in alphas:
        errs = []
        for g in np.unique(gid):
            te = gid == g
            if te.sum() == 0 or (~te).sum() <= X.shape[1]:
                continue
            pred = ridge_pred(X[~te], y[~te], X[te], float(alpha))
            errs.append(float(np.mean((pred - y[te]) ** 2)))
        if not errs:
            continue
        mse = float(np.mean(errs))
        if mse < best_mse:
            best_alpha, best_mse = float(alpha), mse
    return best_alpha, best_mse


# ------------------------------------------------------------------ protocols
def protocol_P1(per, ts, keep):
    """Leave-one-configuration-out inside each pool. per = {(ds,pool): view}."""
    out = {}
    for ds, pool in POOLS:
        v = per[(ds, pool)]
        seeds, M, y = v["seeds"], len(v["idxs"]), v["y"]
        sr = np.zeros((len(ts), len(seeds)))
        pick_mat = np.zeros((len(ts), len(seeds)), dtype=int)
        alphas_used = []
        for ti, t in enumerate(ts):
            X, yrow, gid, seeds_of = pool_rows(v, t, keep)
            scores = np.zeros((len(seeds), M))
            for ci in range(M):
                tr = gid != ci
                ytr = yrow[tr]
                mu, sd = float(ytr.mean()), float(ytr.std()) + 1e-12
                alpha, _ = select_alpha(X[tr], (ytr - mu) / sd, gid[tr])
                alphas_used.append(alpha)
                scores[:, ci] = ridge_pred(X[tr], (ytr - mu) / sd, X[~tr], alpha)
            for si in range(len(seeds)):
                pick = int(np.argmax(scores[si]))
                pick_mat[ti, si] = pick
                sr[ti, si] = y.max() - y[pick]
            print(f"    P1 {ds}/{pool} t={t} done", flush=True)
        union = sorted({int(x) for x in pick_mat.ravel()})
        out[f"{ds}/{pool}"] = dict(
            n_configs=M, n_seeds=len(seeds), y=[round(float(x), 5) for x in y],
            alpha_mode=Counter(alphas_used).most_common(1)[0][0],
            pick_distinct_over_seeds_and_t=len(union),
            pick_per_t_mode=[int(max(set(pick_mat[ti].tolist()), key=pick_mat[ti].tolist().count))
                             for ti in range(len(ts))],
            per_t={str(t): dict(
                sr_learned=round(float(sr[ti].mean()), 6),
                sr_learned_sd=round(float(sr[ti].std(ddof=1)), 6) if len(seeds) > 1 else 0.0,
                sr_B0=round(float(np.mean([y.max() - y[int(np.argmax(rank_B0_valacc(
                    v["per"][s], v["idxs"], t)))] for s in seeds])), 6))
                for ti, t in enumerate(ts)},
            _sr=sr)
    return out


def protocol_P2(per, ts, keep):
    """Leave-one-POOL-out: fit on the other three pools, rank the held-out pool."""
    out = {}
    for ds, pool in POOLS:
        v = per[(ds, pool)]
        seeds, M, y = v["seeds"], len(v["idxs"]), v["y"]
        sr = np.zeros((len(ts), len(seeds)))
        pick_mat = np.zeros((len(ts), len(seeds)), dtype=int)
        alphas_used = []
        for ti, t in enumerate(ts):
            Xtr, ytr, gid = [], [], []
            gid_offset = 0
            for ods, opool in POOLS:
                if (ods, opool) == (ds, pool):
                    continue
                ov = per[(ods, opool)]
                Xo, yo, go, _ = pool_rows(ov, t, keep)
                Xtr.append(Xo)
                ytr.append(yo)
                gid.append(go + gid_offset)
                gid_offset += len(ov["idxs"])
            Xtr = np.vstack(Xtr)
            ytr = np.concatenate(ytr)
            gid = np.concatenate(gid)
            mu, sd = float(ytr.mean()), float(ytr.std()) + 1e-12
            alpha, _ = select_alpha(Xtr, (ytr - mu) / sd, gid)
            alphas_used.append(alpha)
            Xte, _, _, _ = pool_rows(v, t, keep)
            pred = ridge_pred(Xtr, (ytr - mu) / sd, Xte, alpha)
            scores = pred.reshape(M, len(seeds))
            for si in range(len(seeds)):
                pick = int(np.argmax(scores[:, si]))
                pick_mat[ti, si] = pick
                sr[ti, si] = y.max() - y[pick]
            print(f"    P2 {ds}/{pool} t={t} done", flush=True)
        union = sorted({int(x) for x in pick_mat.ravel()})
        out[f"{ds}/{pool}"] = dict(
            n_configs=M, n_seeds=len(seeds), y=[round(float(x), 5) for x in y],
            alpha_mode=Counter(alphas_used).most_common(1)[0][0],
            pick_distinct_over_seeds_and_t=len(union),
            pick_per_t_mode=[int(max(set(pick_mat[ti].tolist()), key=pick_mat[ti].tolist().count))
                             for ti in range(len(ts))],
            per_t={str(t): dict(
                sr_learned=round(float(sr[ti].mean()), 6),
                sr_learned_sd=round(float(sr[ti].std(ddof=1)), 6) if len(seeds) > 1 else 0.0,
                sr_B0=round(float(np.mean([y.max() - y[int(np.argmax(rank_B0_valacc(
                    v["per"][s], v["idxs"], t)))] for s in seeds])), 6))
                for ti, t in enumerate(ts)},
            _sr=sr)
    return out


# ------------------------------------------------------------------ statistics
def paired_stats(d):
    from scipy import stats
    d = np.asarray(d, dtype=float)
    n = len(d)
    out = dict(n_seeds=int(n), delta=round(float(d.mean()), 6),
               per_seed=[round(float(x), 6) for x in d],
               p_floor=round(2.0 / 2 ** n, 6))
    if np.allclose(d, 0):
        out.update(p_perm=1.0, ci95=[0.0, 0.0], mde_80=0.0, identical=True)
        return out
    se = float(d.std(ddof=1) / np.sqrt(n))
    tq = float(stats.t.ppf(0.975, n - 1))
    m = float(d.mean())
    out.update(p_perm=round(float(exact_signflip(d)), 6),
               ci95=[round(m - tq * se, 6), round(m + tq * se, 6)],
               mde_80=round(float(Z80 * se), 6),
               identical=False)
    return out


def main():
    data = collect_runs()
    per = {}
    ts_by_pool = {}
    for ds, pool in POOLS:
        v = pool_view(data, ds, pool)
        ts = [t for t in TS if t <= v["T"]]
        per[(ds, pool)] = v
        ts_by_pool[(ds, pool)] = ts
    # all four pools share the same checkpoint grid (40-epoch runs, 7 checkpoints)
    ts_common = [t for t in TS if all(t in ts_by_pool[k] for k in ts_by_pool)]
    print(f"pools: {[f'{a}/{b}' for a, b in POOLS]}, checkpoints {ts_common}", flush=True)

    keep_all = list(range(N_FEATURES))
    keep_noval = [j for j in range(N_FEATURES) if j not in VALACC_IDX]

    protocols = {}
    for name, fn in (("P1_leave_one_config_out", protocol_P1),
                     ("P2_leave_one_pool_out", protocol_P2)):
        print(f"\n== {name}: learned", flush=True)
        learned = fn(per, ts_common, keep_all)
        print(f"== {name}: learned_novalacc", flush=True)
        noval = fn(per, ts_common, keep_noval)

        # per-seed B0 matrices, shared by both variants
        b0_sr = {}
        for ds, pool in POOLS:
            v = per[(ds, pool)]
            ts = ts_common
            mat = np.zeros((len(ts), len(v["seeds"])))
            for ti, t in enumerate(ts):
                for si, s in enumerate(v["seeds"]):
                    p = int(np.argmax(rank_B0_valacc(v["per"][s], v["idxs"], t)))
                    mat[ti, si] = v["y"].max() - v["y"][p]
            b0_sr[f"{ds}/{pool}"] = mat

        variant_out = {}
        for vname, res in (("learned", learned), ("learned_novalacc", noval)):
            per_pool = {}
            ps = {}
            for key, entry in res.items():
                sr = entry.pop("_sr")
                d = np.array([np.mean(sr[:, si] - b0_sr[key][:, si])
                              for si in range(sr.shape[1])])
                st = paired_stats(d)
                entry["delta_vs_B0"] = st
                entry["mean_sr_pooled"] = round(
                    float(np.mean([entry["per_t"][t]["sr_learned"] for t in entry["per_t"]])), 6)
                entry["mean_sr_B0_pooled"] = round(
                    float(np.mean([entry["per_t"][t]["sr_B0"] for t in entry["per_t"]])), 6)
                entry["beats_B0"] = bool(st["delta"] < 0)
                per_pool[key] = entry
                ps[key] = st["p_perm"]
            keys = sorted(ps)
            adj = holm(np.array([ps[k] for k in keys], dtype=float))
            for k, a in zip(keys, adj):
                per_pool[k]["delta_vs_B0"]["p_holm"] = round(float(a), 6)
                per_pool[k]["delta_vs_B0"]["beats_B0_holm05"] = bool(
                    per_pool[k]["delta_vs_B0"]["delta"] < 0 and float(a) < 0.05)
            variant_out[vname] = dict(per_pool=per_pool,
                                      holm_across_pools={k: round(float(a), 6)
                                                         for k, a in zip(keys, adj)})
        # what the two validation-accuracy features add, per pool (descriptive)
        variant_out["learned_vs_novalacc"] = dict(
            mean_sr_difference_by_pool={
                k: round(variant_out["learned"]["per_pool"][k]["mean_sr_pooled"]
                         - variant_out["learned_novalacc"]["per_pool"][k]["mean_sr_pooled"], 6)
                for k in variant_out["learned"]["per_pool"]},
            note=("positive = the model WITH validation-accuracy features has higher "
                  "simple regret, i.e. the two features hurt"))
        variant_out["learned_vs_novalacc"]["mean_over_pools"] = round(float(np.mean(
            list(variant_out["learned_vs_novalacc"]["mean_sr_difference_by_pool"].values()))), 6)
        protocols[name] = variant_out

    # ---- verdict
    comp = []
    for pname, vv in protocols.items():
        for vname, v in vv.items():
            if "per_pool" not in v:
                continue
            for key, e in v["per_pool"].items():
                comp.append(dict(protocol=pname, variant=vname, pool=key,
                                 delta=e["delta_vs_B0"]["delta"],
                                 p_perm=e["delta_vs_B0"]["p_perm"],
                                 p_holm=e["delta_vs_B0"]["p_holm"],
                                 beats=e["delta_vs_B0"]["delta"] < 0,
                                 beats_holm05=e["delta_vs_B0"]["beats_B0_holm05"]))
    n_total = len(comp)
    n_better = sum(1 for c in comp if c["beats"])
    n_sig = sum(1 for c in comp if c["beats_holm05"])
    gains = [c for c in comp if c["beats"]]
    losses = [c for c in comp if not c["beats"]]
    verdict = dict(
        n_comparisons=n_total,
        n_where_learned_beats_B0=n_better,
        n_where_learned_beats_B0_holm05=n_sig,
        n_where_learned_loses=n_total - n_better,
        best_gain=(min(gains, key=lambda c: c["delta"]) if gains else None),
        worst_loss=(max(losses, key=lambda c: c["delta"]) if losses else None),
        read=("delta = mean over checkpoints of (SR_learner - SR_B0); negative means the "
              "learned predictor is better. p_perm is exact, p_holm is Holm across the "
              "four pools inside each (protocol, variant)."),
    )
    if n_better == 0:
        verdict["statement"] = (
            "The learned predictor never beats B0 in any pool under either protocol; "
            "the smallest loss is %.4f pp and the largest %.4f pp."
            % (min(c["delta"] for c in comp) * 100, max(c["delta"] for c in comp) * 100))
    else:
        verdict["statement"] = (
            "The learned predictor beats B0 in %d of %d (protocol, variant, pool) "
            "comparisons, significantly (Holm<.05) in %d; its best gain is %.4f pp "
            "(%s/%s/%s) and its worst loss is %.4f pp."
            % (n_better, n_total, n_sig,
               (gains and min(c["delta"] for c in gains) or 0.0) * 100,
               (gains and min(gains, key=lambda c: c["delta"])["protocol"] or "-"),
               (gains and min(gains, key=lambda c: c["delta"])["variant"] or "-"),
               (gains and min(gains, key=lambda c: c["delta"])["pool"] or "-"),
               (max(c["delta"] for c in comp) if comp else 0.0) * 100))

    out = dict(
        features=FEATURE_NAMES, n_features=N_FEATURES,
        valacc_feature_indices=list(VALACC_IDX),
        alphas=list(ALPHAS),
        ridge="no intercept (features z-scored on the training rows, target z-scored)",
        protocols=protocols,
        comparisons=comp,
        verdict=verdict,
    )
    (RESULTS_ROOT / "learned_ranker.json").write_text(json.dumps(out, indent=2),
                                                      encoding="utf-8")
    print("\nwrote results/learned_ranker.json")
    print(json.dumps(verdict, indent=2)[:2500])
    print("\nper-pool SR (learned / B0) by t:")
    for pname, vv in protocols.items():
        for vname, v in vv.items():
            if "per_pool" not in v:
                continue
            for key, e in v["per_pool"].items():
                print(f"  {pname} {vname:17s} {key:15s} "
                      + " ".join(f"{e['per_t'][t]['sr_learned']:.4f}/{e['per_t'][t]['sr_B0']:.4f}"
                                 for t in e["per_t"]))
        print(f"  [val-acc features add] {pname}: "
              f"{json.dumps(vv['learned_vs_novalacc'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
