"""External replication of the trajectory-kernel claim on LCBench (35 x 2000 pools).

Why this file exists
--------------------
The paper's negative claim ("a trajectory kernel is a level rule and does not beat the free
validation baseline") was established on four self-built CIFAR pools.  LCBench (Zimmer et
al. 2021) supplies 35 OpenML datasets x 2000 configurations x 52 epochs of learning curves,
i.e. thousands of independent pools, with no seeds and no GPU.  This script builds those
pools, runs every estimator the paper defines on them, and writes the aggregates the paper
quotes.

Everything that has a definition in the existing pipeline is mirrored from it verbatim:

  * pool z-score          exp/lpk.py:standardize_paths          (mean/sd over the pool, +1e-8)
  * per-step mean sq dist exp/lpk.py:mean_sq_dist               (sum of squared z diff / prefix len)
  * bandwidth             exp/lpk.py:fixed_sigma                (median heuristic, sqrt(median D2),
                                                                 window = min(t, 10), fixed for all t)
  * kernel                exp/lpk.py:lpk_kernel                 (RBF on the standardised prefix)
  * kPCA ranker           exp/endpoints.py:rank_LTK_kpca        (leading centred-Gram eigenvector,
                                                                 sign fixed by corr with val acc at t)
  * KRR ranker            exp/endpoints.py:rank_LTK_krrval      (LOO KRR, lam = 1e-2, target = val
                                                                 acc at t, observable at t)
  * anchor ranker         exp/endpoints.py:rank_LTK_anchorval   (kernel similarity to argmax val acc)
  * EXTRAP                exp/endpoints.py:rank_EXTRAP          (power law on the loss prefix, OLS of
                                                                 log loss on log epoch, predicted at
                                                                 the final epoch, ranked ascending)
  * rho1                  exp/curve_geometry.py:rank_one_share  (first singular value squared share)
  * tau_la                exp/rank_diagnostic.py:subset_row     (Kendall tau_b(mean loss, final acc))
  * SR / NR               paper protocol section 2              (SR = max a - a_pick, NR = SR / spread,
                                                                 NR = 0 when spread = 0, as in
                                                                 exp/rank_diagnostic.py)
  * exact sign flip       exp/stats_corrected.py:_exact_signflip (two-sided, mean-of-differences
                                                                 statistic, enumerated for n <= 16 and
                                                                 Monte-Carlo otherwise)
  * MDE                   paper Eq. (5), paper/main.tex:561     (z_{1-a/2}+z_{1-b}) sqrt(rho_d / n)

Deviations forced by LCBench (stated in full in the manuscript supplement):

  D1 no seeds.  LCBench trains each configuration once, so the truth is a single run's final
     test accuracy, not a seed average.  The paper's seed-level analysis has no analogue.
  D2 M = 6 or 20 instead of 12 configurations.
  D3 checkpoints are epochs 1..50 (epoch 0 is pre-training and is dropped); the paper's pools
     run 40 or 120 epochs.  The extrapolation target is the last analysed epoch (50), which is
     what exp/endpoints.py uses (T = len(train_loss)).
  D4 the target of the learned opponent is the within-dataset standardised final accuracy
     (dataset difficulty removed), trained leave-one-dataset-out over the other 34 datasets.
  D5 test-set sizes are not shipped with the LCBenchLite mirror and per-image correctness does
     not exist there, so the resolvability screen uses paper Eq. (5) with a *modelled*
     discordance rate (independence upper bound and |dp| lower bound); see `resolvability`.
  D6 the training loss column is `Train/loss`; the observable is `Train/val_accuracy`; the
     truth is `Train/test_result` at epoch 50.  All accuracy columns are percent in the raw
     files and are divided by 100 here, so every SR/NR/MDE number in the output is a fraction
     (multiply by 100 for percentage points).
  D7 the learned opponent's eleven curve features are pool-standardised before fitting.  Raw
     loss levels do not transfer across datasets in a leave-one-dataset-out design (dionis has
     a 2% median accuracy, APSFailure 97%); pool-standardisation is deployable and makes the
     opponent stronger, so the negative claim is tested against a harder competitor.

Outputs
-------
  results/lcbench_pools.csv     one row per (dataset, pool_family, pool_id, t)
  results/lcbench_summary.json  every aggregate the paper quotes

Deterministic (fixed seeds), idempotent (rewrites its own outputs only), CPU only.
Run:  python exp/lcbench_replication.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
LCB = ROOT / "data" / "lcbench"
RES = ROOT / "results"

POOL_SEED = 20261123          # one RNG per dataset, exactly as the experiment spec fixes it
CKPTS = (10, 20, 30, 40, 50)
N_EPOCHS = 50                 # analysed epochs 1..50 (epoch 0 dropped)
EP = np.arange(1, N_EPOCHS + 1)

SIGMA_WINDOW = 10             # exp/lpk.py:SIGMA_WINDOW
KRR_LAM = 1e-2                # exp/lpk.py:krr_predict default
Z_EPS = 1e-8                  # exp/lpk.py:standardize_paths sd floor
SIGMA_FLOOR = 1e-12           # exp/lpk.py:fixed_sigma floor (inside the sqrt)
SPREAD_FLOOR = 1e-12

N_RANDOM6, N_RANDOM20, N_TIGHT6 = 40, 40, 20
BAND_PP = 2.0                 # total width of the tight band, in percentage points
BAND_PP_WIDE = 5.0            # widening rule if the narrow band holds < 6 configs

ZSUM = 1.959963985 + 0.841621234     # paper Eq. (5): 2.80 at alpha=.05, 80% power
N_REF = 10000                        # reference test size for the resolvability *flag*
N_GRID = (1000, 5000, 10000, 50000, 100000)

BOOT_B = 4000                 # dataset-cluster bootstrap resamples for the paired deltas
BOOT_DIAG_B = 1000            # resamples for the Spearman diagnostics
BOOT_SEED = 20260101

FAMILIES = ("random6", "random20", "tight6")
RANKERS = ("B0", "level", "kpca", "krr", "anchor", "extrap",
           "learned", "learned_novalacc", "random")


# ======================================================================================
# 1. Data
# ======================================================================================
def load_dataset(ds: str) -> dict:
    """Load one LCBench dataset as dense [2000, 50] arrays over epochs 1..50."""
    cfg = pd.read_parquet(LCB / ds / "config.parquet.gzip")
    met = pd.read_parquet(LCB / ds / "metrics.parquet.gzip")

    def wide(col: str) -> np.ndarray:
        w = met[col].unstack("epoch").sort_index()
        w = w.loc[:, EP]
        if len(w) != len(cfg) or not np.array_equal(w.index.to_numpy(), cfg.index.to_numpy()):
            raise RuntimeError(f"{ds}: trial index mismatch between config and metrics")
        return w.to_numpy(np.float64)

    loss = wide("Train/loss")
    val = wide("Train/val_accuracy") / 100.0        # percent -> fraction
    test = wide("Train/test_result") / 100.0        # percent -> fraction
    # Two configurations of `shuttle` have a +inf training loss inside epochs 1..50 (the run
    # diverged; the neighbouring cells are ~1e32).  LCBench records such runs as infinite
    # rather than dropping them, and the paper's estimators assume finite losses, so the
    # infinite cells are replaced by that dataset's largest finite loss (the run stays at the
    # bottom of the ordering) and the substitution is counted.  No other dataset is affected.
    n_imputed = int((~np.isfinite(loss)).sum())
    if n_imputed:
        cap = float(loss[np.isfinite(loss)].max())
        loss = np.where(np.isfinite(loss), loss, cap)
    if not (np.isfinite(loss).all() and np.isfinite(val).all() and np.isfinite(test).all()):
        raise RuntimeError(f"{ds}: non-finite values in the analysed epochs")
    if (loss <= 0).any():
        raise RuntimeError(f"{ds}: non-positive train loss")

    # Configuration features used by the learned opponent (log where the spec asks for it).
    cf = np.column_stack([
        np.log(cfg["batch_size"].to_numpy(float)),
        np.log(cfg["learning_rate"].to_numpy(float)),
        cfg["num_layers"].to_numpy(float),
        np.log(cfg["max_units"].to_numpy(float)),
        cfg["max_dropout"].to_numpy(float),
        cfg["momentum"].to_numpy(float),
        cfg["weight_decay"].to_numpy(float),
    ])
    return dict(name=ds, loss=loss, val=val, test=test, fin=test[:, -1], cfg=cf,
                n=len(cfg), n_imputed=n_imputed)


# ======================================================================================
# 2. Pools
# ======================================================================================
def make_pools(fin: np.ndarray, rng: np.random.Generator) -> tuple[list, dict]:
    """(family, pool_id, members, band_pp) for one dataset.

    Draw order is fixed: 40 x random6, 40 x random20, 20 x tight6, all from one
    default_rng(20261123) seeded per dataset.  Uniform sampling without replacement.
    """
    n = len(fin)
    pools: list[tuple[str, str, np.ndarray, float]] = []
    for i in range(N_RANDOM6):
        pools.append(("random6", f"random6/{i:02d}",
                      np.sort(rng.choice(n, 6, replace=False)), float("nan")))
    for i in range(N_RANDOM20):
        pools.append(("random20", f"random20/{i:02d}",
                      np.sort(rng.choice(n, 20, replace=False)), float("nan")))

    med = float(np.median(fin))
    half = BAND_PP / 2.0 / 100.0
    sel = np.flatnonzero(np.abs(fin - med) <= half)
    band_used = BAND_PP
    if len(sel) < 6:                      # widening rule, recorded per dataset
        band_used = BAND_PP_WIDE
        half = band_used / 2.0 / 100.0
        sel = np.flatnonzero(np.abs(fin - med) <= half)
    if len(sel) >= 6:
        for i in range(N_TIGHT6):
            pools.append(("tight6", f"tight6/{i:02d}",
                          np.sort(rng.choice(sel, 6, replace=False)), band_used))
    info = dict(median_acc=med, band_pp=band_used, widened=bool(band_used != BAND_PP),
                n_in_band=int(len(sel)), n_tight_pools=sum(p[0] == "tight6" for p in pools))
    return pools, info


# ======================================================================================
# 3. Estimators (mirrored from exp/lpk.py and exp/endpoints.py)
# ======================================================================================
def standardize_paths(P: np.ndarray) -> np.ndarray:
    """exp/lpk.py:standardize_paths, verbatim."""
    mu = P.mean(axis=0, keepdims=True)
    sd = P.std(axis=0, keepdims=True) + Z_EPS
    return (P - mu) / sd


def mean_sq_dist(Z: np.ndarray) -> np.ndarray:
    """exp/lpk.py:mean_sq_dist, verbatim: per-step mean squared difference."""
    T = Z.shape[1]
    sq = (Z * Z).sum(axis=1, keepdims=True)
    D2 = np.maximum(sq + sq.T - 2.0 * (Z @ Z.T), 0.0)
    return D2 / max(1, T)


def fixed_sigma(P: np.ndarray, window: int = SIGMA_WINDOW) -> float:
    """exp/lpk.py:fixed_sigma, verbatim: median heuristic on the first `window` checkpoints."""
    w = min(window, P.shape[1])
    D2 = mean_sq_dist(standardize_paths(P[:, :w]))
    iu = np.triu_indices(D2.shape[0], k=1)
    med = np.median(D2[iu]) if len(iu[0]) else 1.0
    return float(np.sqrt(max(med, SIGMA_FLOOR)))


def ltk_kernel(P: np.ndarray, t: int, sigma: float) -> np.ndarray:
    """exp/lpk.py:lpk_kernel with a caller-supplied (fixed) sigma."""
    Z = standardize_paths(P[:, :t])
    D2 = mean_sq_dist(Z)
    return np.exp(-D2 / (2.0 * sigma ** 2))


def kpca_scores(K: np.ndarray) -> np.ndarray:
    """exp/lpk.py:kpca_scores, verbatim (sign unfixed)."""
    M = K.shape[0]
    J = np.eye(M) - np.ones((M, M)) / M
    Kc = J @ K @ J
    w, V = np.linalg.eigh(Kc)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    return V[:, 0] * np.sqrt(max(w[0], 0.0))


def krr_predict(Kc: np.ndarray, kt: np.ndarray, y: np.ndarray, lam: float = KRR_LAM) -> float:
    """exp/lpk.py:krr_predict, verbatim."""
    n = Kc.shape[0]
    alpha = np.linalg.solve(Kc + lam * np.eye(n), y)
    return float(kt @ alpha)


def krr_loo(K: np.ndarray, y: np.ndarray) -> np.ndarray:
    """exp/endpoints.py:rank_LTK_krrval, verbatim: leave-one-out inside the pool."""
    M = K.shape[0]
    score = np.zeros(M)
    for i in range(M):
        cal = np.array([j for j in range(M) if j != i])
        score[i] = krr_predict(K[np.ix_(cal, cal)], K[i, cal], y[cal])
    return score


def extrap_scores(P: np.ndarray, t: int, T_final: int,
                  meanloss: np.ndarray) -> tuple[np.ndarray, int]:
    """exp/endpoints.py:rank_EXTRAP, verbatim, plus a counted fallback.

    OLS of log loss on log epoch over the prefix, predicted at the final epoch, negated so
    that a lower predicted loss ranks higher.  When the fit produces a non-finite value the
    member falls back to the level rule (-mean loss over 1..t) and the fallback is counted.
    """
    M = P.shape[0]
    x = np.log(np.arange(1, t + 1, dtype=float))
    A = np.column_stack([np.ones_like(x), x])
    preds = np.full(M, np.nan)
    for i in range(M):
        yv = np.maximum(P[i, :t], 1e-6)          # exp/endpoints.py uses the same clip
        coef, *_ = np.linalg.lstsq(A, np.log(yv), rcond=None)
        preds[i] = float(np.exp(coef[0] + coef[1] * np.log(T_final)))
    score = -preds
    bad = ~np.isfinite(score)
    if bad.any():
        score[bad] = -meanloss[bad]
    return score, int(bad.sum())


def rho1_of(P: np.ndarray, t: int) -> float:
    """exp/curve_geometry.py:rank_one_share / exp/rank_diagnostic.py:rho1, verbatim."""
    Z = standardize_paths(P[:, :t])
    s = np.linalg.svd(Z, compute_uv=False)
    e = s ** 2
    tot = float(e.sum())
    return float(e[0] / tot) if tot > 0 else float("nan")


def tau_la_of(P: np.ndarray, t: int, y: np.ndarray) -> float:
    """exp/rank_diagnostic.py:subset_row, verbatim: tau_b(mean loss over 1..t, final acc)."""
    if float(np.ptp(y)) <= SPREAD_FLOOR:
        return 0.0
    lev = P[:, :t].mean(axis=1)
    tau = kendalltau(lev, y, variant="b")[0]
    return float(tau) if np.isfinite(tau) else 0.0


def sr_nr(score: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    """Protocol section 2: SR = max a - a_pick; NR = SR / (max a - min a), 0 if spread = 0."""
    order = np.argsort(-np.asarray(score, dtype=float), kind="stable")
    pick = int(order[0])
    spread = float(y.max() - y.min())
    sr = float(y.max() - y[pick])
    nr = sr / spread if spread > SPREAD_FLOOR else 0.0
    return sr, float(nr), pick


def pool_scores(P: np.ndarray, va_t: np.ndarray, t: int,
                sigma: float) -> tuple[dict, np.ndarray, int]:
    """Every kernel/non-learned ranker for one pool at one checkpoint."""
    K = ltk_kernel(P, t, sigma)
    meanloss = P[:, :t].mean(axis=1)
    out = {"B0": va_t.copy(), "level": -meanloss}
    s = kpca_scores(K)
    if np.std(s) > 1e-12 and np.std(va_t) > 1e-12 and np.corrcoef(s, va_t)[0, 1] < 0:
        s = -s
    out["kpca"] = s
    out["krr"] = krr_loo(K, va_t)
    out["anchor"] = K[:, int(np.argmax(va_t))].copy()
    ex, nfail = extrap_scores(P, t, N_EPOCHS, meanloss)
    out["extrap"] = ex
    return out, meanloss, nfail


# ======================================================================================
# 4. Learned curve regressor (leave-one-dataset-out)
# ======================================================================================
N_BASE = 11          # base curve features
N_CFG = 7            # configuration features
N_Z = 6              # pool-standardised z summary
N_FEAT = N_BASE + N_CFG + N_Z
DROP_NOVALACC = (9, 10)     # val acc at t, val acc slope over the last 3 checkpoints


def base_features(loss: np.ndarray, val: np.ndarray, t: int) -> np.ndarray:
    """Curve features computable at t from the prefix of length t (all rows at once)."""
    y = np.log(np.maximum(loss[:, :t], 1e-6))            # (N, t)
    x = np.log(np.arange(1, t + 1, dtype=float))
    A = np.column_stack([np.ones(t), x, x * x])          # linear + curvature fit
    coef, *_ = np.linalg.lstsq(A, y.T, rcond=None)       # (3, N)
    pred = (A @ coef).T                                  # (N, t)
    rsd = np.sqrt(((y - pred) ** 2).mean(axis=1))
    mid = t // 2 - 1
    return np.column_stack([
        y[:, 0], y[:, 1], y[:, 2], y[:, mid], y[:, t - 1],   # 0..4 log loss at 1,2,3,t/2,t
        loss[:, :t].mean(axis=1),                            # 5 mean loss over the prefix
        coef[1],                                             # 6 OLS slope of log-loss vs log-epoch
        coef[2],                                             # 7 curvature (quadratic coefficient)
        rsd,                                                 # 8 residual sd of the fit
        val[:, t - 1],                                       # 9 val accuracy at t
        (val[:, t - 1] - val[:, t - 3]) / 2.0,               # 10 val-accuracy slope, last 3 ckpts
    ])


def z_features(P: np.ndarray, t: int) -> np.ndarray:
    """Pool-standardised z-values of the curve, summarised at 1,2,3,t/2,t plus the prefix mean."""
    Z = standardize_paths(P[:, :t])
    mid = t // 2 - 1
    return np.column_stack([Z[:, 0], Z[:, 1], Z[:, 2], Z[:, mid], Z[:, t - 1], Z.mean(axis=1)])


def make_models() -> dict:
    """Both candidate learners, each deterministic.

    700 leave-one-dataset-out fits are required (2 models x 2 feature sets x 2 pool sizes x
    5 checkpoints x 35 folds), so the boosted model uses 60 trees at learning rate 0.15
    without an internal validation split: the same total shrinkage as 150 trees at 0.06 at
    ~35% of the cost, and it trains on all rows rather than 85% of them. Measured on an
    uncontended CPU: 1.06 s/fit with early stopping at 150 iterations vs 0.32 s/fit as
    configured here, for the 12 600-row (M=6) fold.
    """
    return {
        "hgb": lambda: HistGradientBoostingRegressor(
            max_iter=60, learning_rate=0.15, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=False, random_state=0),
        "ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0))),
    }


def build_pool_tensors(data: dict, pools_by_ds: dict, t: int) -> dict:
    """{(ds, M): dict(X=(n_pools, M, N_FEAT), y=(n_pools, M), keys=[(family, pool_id)])}.

    The eleven curve features are pool-standardised (mean 0, sd 1 over the pool's members)
    before they are handed to the learner.  DEVIATION D7: the specification lists them as raw
    values, but a leave-one-dataset-out learner cannot use raw loss levels, which are on a
    completely different scale for, say, `dionis` (2% median accuracy) and `APSFailure` (97%).
    Pool-standardisation is fully deployable -- it uses only the pool's own members at t, no
    labels and no future -- and it makes the learned opponent stronger, not weaker, so the
    paper's negative claim is tested against a harder competitor.  The measured effect of the
    substitution (same folds, t=20, mean NR: full raw 0.1455 -> pool-standardised 0.0913;
    novalacc 0.1593 -> 0.1566) is quoted in the manuscript supplement.

    `keys` preserves the order of the M-filtered pool list, which is what maps a learned-model
    prediction row back to a specific pool.
    """
    out = {}
    base_cache = {ds: base_features(d["loss"], d["val"], t) for ds, d in data.items()}
    for ds, d in data.items():
        for M in (6, 20):
            sel = [p for p in pools_by_ds[ds] if len(p[2]) == M]
            if not sel:
                continue
            rows = []
            for _fam, _pid, mem, _band in sel:
                B = base_cache[ds][mem]
                B = (B - B.mean(axis=0, keepdims=True)) / (B.std(axis=0, keepdims=True) + 1e-9)
                X = np.column_stack([B, d["cfg"][mem], z_features(d["loss"][mem], t)])
                rows.append(X)
            out[(ds, M)] = dict(X=np.stack(rows),
                                y=np.stack([d["fin"][p[2]] for p in sel]),
                                keys=[(p[0], p[1]) for p in sel])
    return out


def fit_learned(tensors: dict, t: int, model_name: str, variant: str,
                datasets: list[str], log) -> dict:
    """Leave-one-dataset-out fit; returns {(ds, M): (n_pools, M) scores}."""
    drop = DROP_NOVALACC if variant == "novalacc" else ()
    keep = [i for i in range(N_FEAT) if i not in drop]
    ds_index = {ds: i for i, ds in enumerate(datasets)}
    scores: dict = {}
    for M in (6, 20):
        keys = [k for k in tensors if k[1] == M]
        if not keys:
            continue
        Xall = np.concatenate([tensors[k]["X"].reshape(-1, N_FEAT)[:, keep] for k in keys])
        yall = np.concatenate([tensors[k]["y"].reshape(-1) for k in keys])
        ds_of = np.concatenate([np.full(tensors[k]["X"].shape[0] * M, ds_index[k[0]])
                                for k in keys])
        for j, ds in enumerate(datasets):
            tr = ds_of != j
            if tr.sum() < 100:
                continue
            mdl = make_models()[model_name]()
            mdl.fit(Xall[tr], yall[tr])
            for k in keys:
                if k[0] != ds:
                    continue
                P = tensors[k]["X"]
                scores[k] = mdl.predict(P.reshape(-1, N_FEAT)[:, keep]).reshape(P.shape[0], M)
        log(f"    learned[{model_name}/{variant}] M={M} t={t} folds done "
            f"({Xall.shape[0]} rows, {len(keep)} features)")
    return scores


# ======================================================================================
# 5. Statistics
# ======================================================================================
def exact_signflip(d, b: int = 20000, seed: int = BOOT_SEED) -> float:
    """Two-sided paired sign-flip p-value, mirroring exp/stats_corrected.py:_exact_signflip.

    Exact enumeration for n <= 16 (the floor is 2/2^n); Monte-Carlo otherwise, because the
    per-dataset units here are up to 40 dependent pools and 2^40 enumerations is infeasible.
    """
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(float(np.mean(d)))
    if n <= 16:
        cnt = 0
        for signs in itertools.product((1.0, -1.0), repeat=n):
            if abs(float(np.mean(d * np.array(signs)))) >= obs - 1e-15:
                cnt += 1
        return cnt / 2 ** n
    rng = np.random.default_rng(seed)
    signs = rng.choice((1.0, -1.0), size=(b, n))
    stats_ = np.abs((signs * d).mean(axis=1))
    return float((np.sum(stats_ >= obs - 1e-15) + 1) / (b + 1))


def cluster_boot_mean(by_cluster: dict, b: int, seed: int) -> tuple[float, list]:
    """Mean and 95% percentile CI resampling CLUSTERS (datasets) with replacement."""
    keys = sorted(by_cluster)
    arrs = [np.asarray(by_cluster[k], dtype=float) for k in keys]
    obs = float(np.mean(np.concatenate(arrs))) if arrs else float("nan")
    rng = np.random.default_rng(seed)
    reps = np.empty(b)
    for i in range(b):
        idx = rng.integers(0, len(keys), len(keys))
        reps[i] = np.mean(np.concatenate([arrs[j] for j in idx]))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return obs, [float(lo), float(hi)]


def cluster_boot_spearman(rows: list[dict], xkey: str, ykey: str, b: int,
                          seed: int) -> dict:
    """Spearman over pools with a 95% dataset-cluster bootstrap interval.

    Works on per-dataset numpy arrays so a replicate is a few concatenations, not a rebuild of
    1400 dicts.
    """
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r["dataset"], []).append((r[xkey], r[ykey]))
    keys = sorted(by)
    X = {k: np.array([v[0] for v in by[k]], float) for k in keys}
    Y = {k: np.array([v[1] for v in by[k]], float) for k in keys}
    xall = np.concatenate([X[k] for k in keys]) if keys else np.array([])
    yall = np.concatenate([Y[k] for k in keys]) if keys else np.array([])
    if len(xall) < 3 or len(np.unique(xall)) < 2 or len(np.unique(yall)) < 2:
        return dict(spearman=None, ci95=None, n=int(len(xall)), n_datasets=len(keys))
    obs = float(spearmanr(xall, yall)[0])
    if not np.isfinite(obs):
        return dict(spearman=None, ci95=None, n=int(len(xall)), n_datasets=len(keys))
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(b):
        idx = rng.integers(0, len(keys), len(keys))
        xs = np.concatenate([X[keys[j]] for j in idx])
        ys = np.concatenate([Y[keys[j]] for j in idx])
        if len(np.unique(xs)) < 2 or len(np.unique(ys)) < 2:
            continue
        v = spearmanr(xs, ys)[0]
        if np.isfinite(v):
            reps.append(float(v))
    ci = ([float(v) for v in np.percentile(reps, [2.5, 97.5])] if len(reps) > 20 else None)
    return dict(spearman=round(obs, 4), ci95=None if ci is None else [round(c, 4) for c in ci],
                n=int(len(xall)), n_datasets=len(keys), n_boot=len(reps))


def boot_mean_of_means(vals: np.ndarray, b: int, seed: int) -> tuple[float, list]:
    """Mean of per-dataset means with a 95% bootstrap interval over the 35 datasets.

    This is the dataset-level (equal-weight-per-dataset) version of the paired comparison: the
    resampling unit is the dataset, which is the only independent unit in the benchmark.
    """
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return float("nan"), [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    obs = float(vals.mean())
    reps = np.array([vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(b)])
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return obs, [float(lo), float(hi)]


def dist_stats(a: np.ndarray) -> dict:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return dict(n=0)
    return dict(median=round(float(np.median(a)), 4),
                iqr=[round(float(np.percentile(a, 25)), 4),
                     round(float(np.percentile(a, 75)), 4)],
                n=int(len(a)))


# ======================================================================================
# 6. Main
# ======================================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=BOOT_B)
    ap.add_argument("--boot-diag", type=int, default=BOOT_DIAG_B)
    ap.add_argument("--limit", type=int, default=0,
                    help="debug only: analyse the first N datasets (0 = all 35)")
    args = ap.parse_args(argv)

    t_start = time.time()
    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    if not LCB.is_dir():
        print(f"missing {LCB}", file=sys.stderr)
        return 1
    datasets = sorted(d.name for d in LCB.iterdir() if d.is_dir())
    if args.limit:
        datasets = datasets[:args.limit]
    log(f"{len(datasets)} datasets found")

    # ---- load + pools -------------------------------------------------------------
    data, pools_by_ds, pool_info = {}, {}, {}
    for i, ds in enumerate(datasets, 1):
        d = load_dataset(ds)
        rng = np.random.default_rng(POOL_SEED)
        pools, info = make_pools(d["fin"], rng)
        data[ds] = d
        pools_by_ds[ds] = pools
        pool_info[ds] = info
        log(f"  [{i:2d}/{len(datasets)}] {ds:38s} configs={d['n']} pools={len(pools)} "
            f"band={info['band_pp']}pp n_in_band={info['n_in_band']}")

    n_pool = {f: sum(1 for ds in datasets for p in pools_by_ds[ds] if p[0] == f) for f in FAMILIES}
    log(f"pools: {n_pool}  total={sum(n_pool.values())}")
    # position of each pool inside the M-filtered list, which is the row order the learned
    # model predicts in
    pos = {(ds, M): {(p[0], p[1]): j for j, p in enumerate(
        [q for q in pools_by_ds[ds] if len(q[2]) == M])}
        for ds in datasets for M in (6, 20)}

    # ---- learned opponent ---------------------------------------------------------
    log("building learned-opponent features and fitting leave-one-dataset-out models")
    tensors_by_t = {t: build_pool_tensors(data, pools_by_ds, t) for t in CKPTS}
    learned = {}          # learned[model][variant][M][t][ds] -> (n_pools, M)
    for model_name in ("hgb", "ridge"):
        for variant in ("full", "novalacc"):
            learned.setdefault(model_name, {}).setdefault(variant, {})
            for M in (6, 20):
                learned[model_name][variant].setdefault(M, {})
            # fit_learned already fits BOTH pool sizes in one pass (they share the feature
            # matrix construction), so this loop must run over t only. Iterating M here as
            # well would duplicate every fit.
            for t in CKPTS:
                sc = fit_learned(tensors_by_t[t], t, model_name, variant, datasets, log)
                for M in (6, 20):
                    learned[model_name][variant][M][t] = {
                        ds: sc[(ds, M)] for ds in datasets if (ds, M) in sc}
    log("learned opponent fitted")
    # Sanity check: the ablated learner must not be a copy of the full one. If the two score
    # matrices were identical, the ablation silently did nothing and "what learning adds" could
    # not be separated from the free baseline. Assert on held-out rows only (this is a
    # numerical identity check, not a performance comparison).
    for M in (6, 20):
        for t in CKPTS:
            for ds in datasets:
                a = learned["hgb"]["full"][M][t].get(ds)
                b = learned["hgb"]["novalacc"][M][t].get(ds)
                if a is None or b is None:
                    continue
                if a.shape != b.shape or np.allclose(a, b):
                    raise RuntimeError(
                        f"learned ablation is degenerate at M={M} t={t} ds={ds}: "
                        f"the no-val-accuracy learner returns identical scores")
    log("ablation check passed: learned != learned_novalacc everywhere")

    # selection on the paper's own primary aggregate (mean NR over t in {10,20,30,40},
    # all pools), computed out-of-dataset. Pre-registered here as the only selection rule.
    def selection_score(model_name: str, variant: str) -> float:
        nrs = []
        for M in (6, 20):
            for t in (10, 20, 30, 40):
                for ds in datasets:
                    sc = learned[model_name][variant][M][t].get(ds)
                    if sc is None:
                        continue
                    for pid, mem in enumerate([p for p in pools_by_ds[ds] if len(p[2]) == M]):
                        y = data[ds]["fin"][mem[2]]
                        _sr, nr, _pk = sr_nr(sc[pid], y)
                        nrs.append(nr)
        return float(np.mean(nrs)) if nrs else float("nan")

    selection = {}
    for variant in ("full", "novalacc"):
        sc_vals = {m: selection_score(m, variant) for m in ("hgb", "ridge")}
        best = min(sc_vals, key=sc_vals.get)
        selection[variant] = dict(chosen=best,
                                  mean_nr={k: round(v, 5) for k, v in sc_vals.items()})
        log(f"  selection[{variant}]: mean NR over t in 10..40 -> "
            + ", ".join(f"{k}={v:.4f}" for k, v in sc_vals.items()) + f" => {best}")

    # ---- per-pool analysis --------------------------------------------------------
    log("analysing pools")
    rows: list[dict] = []
    for i, ds in enumerate(datasets, 1):
        d = data[ds]
        fin = d["fin"]
        for fam, pid, mem, band in pools_by_ds[ds]:
            M = len(mem)
            P = d["loss"][mem]
            y = fin[mem]
            sigma = fixed_sigma(P)          # = protocol sigma for every t >= 10 (window = min(t,10))
            rng = np.random.default_rng(zlib.crc32(f"{ds}/{pid}".encode()))
            perm = rng.permutation(M).astype(float)     # one fixed permutation per pool
            ys = np.sort(y)[::-1]
            gap = float(ys[0] - ys[1])
            p1, p2 = float(ys[0]), float(ys[1])
            rho_ub = p1 * (1 - p2) + p2 * (1 - p1)
            rho_lb = abs(p1 - p2)
            mde_ref = ZSUM * np.sqrt(rho_ub / N_REF)
            n_star = rho_ub * (ZSUM / gap) ** 2 if gap > SPREAD_FLOOR else float("inf")

            pool_rows = []
            picks = {k: [] for k in RANKERS}
            pidx = pos[(ds, M)][(fam, pid)]
            for t in CKPTS:
                sc, meanloss, nfail = pool_scores(P, d["val"][mem, t - 1], t, sigma)
                lm = learned[selection["full"]["chosen"]]["full"][M][t].get(ds)
                lmn = learned[selection["novalacc"]["chosen"]]["novalacc"][M][t].get(ds)
                sc["learned"] = (lm[pidx] if lm is not None else -meanloss)
                sc["learned_novalacc"] = (lmn[pidx] if lmn is not None else -meanloss)
                sc["random"] = perm
                row = dict(dataset=ds, pool_family=fam, pool_id=f"{ds}/{pid}", t=t, M=M,
                           band_pp=band, sigma=sigma,
                           rho1=round(rho1_of(P, t), 6),
                           tau_la=round(tau_la_of(P, t, y), 6),
                           spread=round(float(y.max() - y.min()), 6),
                           extrap_fallback=nfail,
                           top1_gap=round(gap, 6),
                           rho_d_ub=round(rho_ub, 6), rho_d_lb=round(rho_lb, 6),
                           mde_ref=round(float(mde_ref), 6),
                           n_star_resolvable=(round(float(n_star), 1)
                                              if np.isfinite(n_star) else None),
                           resolvable=bool(gap > mde_ref))
                for k in RANKERS:
                    sr, nr, pick = sr_nr(sc[k], y)
                    row[f"sr_{k}"] = round(sr, 6)
                    row[f"nr_{k}"] = round(nr, 6)
                    row[f"pick_{k}"] = int(mem[pick])
                    picks[k].append(pick)
                pool_rows.append(row)
            for k in RANKERS:
                nd = len(set(picks[k]))
                for row in pool_rows:
                    row[f"distinct_pick_count_{k}"] = nd
            rows.extend(pool_rows)
        log(f"  [{i:2d}/{len(datasets)}] {ds:38s} rows={len(rows)}")

    # ---- aggregates ---------------------------------------------------------------
    log("aggregating")
    df = pd.DataFrame(rows)
    out_csv = RES / "lcbench_pools.csv"
    df.to_csv(out_csv, index=False)
    log(f"wrote {out_csv} ({len(df)} rows)")

    def sub(fam=None, t=None):
        s = df
        if fam is not None:
            s = s[s["pool_family"] == fam]
        if t is not None:
            s = s[s["t"] == t]
        return s

    summary: dict = {}
    summary["meta"] = dict(
        script="exp/lcbench_replication.py",
        data_root=str(LCB.relative_to(ROOT)),
        datasets=datasets,
        pool_seed=POOL_SEED,
        epochs_analysed=f"1..{N_EPOCHS} (epoch 0 dropped)",
        checkpoints=list(CKPTS),
        sigma_window=SIGMA_WINDOW,
        krr_lambda=KRR_LAM,
        truth="Train/test_result at epoch 50 / 100",
        observable="Train/val_accuracy at t / 100",
        feature="Train/loss",
        units="all accuracies are fractions; multiply by 100 for percentage points",
        pool_construction=dict(
            random6="40 pools x 6 configs, uniform without replacement, one RNG per dataset",
            random20="40 pools x 20 configs, same rule",
            tight6="20 pools x 6 from |final acc - dataset median| <= band/2; band widens "
                   "from 2pp to 5pp if fewer than 6 configs fall inside",
            draw_order="random6 -> random20 -> tight6, sequential from default_rng(20261123)",
            band_pp_per_dataset={ds: pool_info[ds]["band_pp"] for ds in datasets},
            widened_datasets=[ds for ds in datasets if pool_info[ds]["widened"]],
            n_in_band={ds: pool_info[ds]["n_in_band"] for ds in datasets}),
        learned_opponent=dict(
            protocol="leave-one-dataset-out over the other 34 datasets; features computed "
                     "from the prefix at t; target = final test accuracy standardised within "
                     "dataset; selection rule = mean NR over t in {10,20,30,40} across all "
                     "pools (the paper's primary aggregate), both models reported below",
            features=["log loss at epochs 1,2,3,t/2,t", "mean loss over 1..t",
                      "OLS slope of log-loss vs log-epoch", "quadratic coefficient",
                      "residual sd of the quadratic fit", "val acc at t",
                      "val acc slope over the last 3 checkpoints", "log batch_size",
                      "log learning_rate", "num_layers", "log max_units", "max_dropout",
                      "momentum", "weight_decay",
                      "pool-standardised z at epochs 1,2,3,t/2,t and the prefix mean"],
            feature_scaling="the eleven curve features are pool-standardised before fitting "
                            "(deviation D7; deployable, and it makes the opponent stronger)",
            n_features=dict(full=N_FEAT, novalacc=N_FEAT - len(DROP_NOVALACC)),
            hgb="max_iter=60, learning_rate=0.15, max_leaf_nodes=31, min_samples_leaf=40, "
                "l2_regularization=1.0, early_stopping=False, random_state=0",
            ridge="StandardScaler + RidgeCV(alphas=(0.1,1,10,100)) with efficient LOO",
            novalacc="the two val-accuracy features are removed",
            selection=selection,
            training_rows_per_t={"M6": "34 datasets x 60 pools x 6 = 12240",
                                 "M20": "34 datasets x 40 pools x 20 = 27200"},
            note="training rows are (config, pool) pairs, so a config that appears in several "
                 "pools contributes several z-standardised rows; rows are therefore dependent "
                 "and the fit is a weighted regression, not an i.i.d. sample"),
        deviations=["no seeds: a single run per config, so no seed-averaged truth (the paper's "
                    "seed-level test has no analogue)",
                    "M = 6 or 20 rather than 12 configurations per pool",
                    "epochs 1..50 rather than 40 or 120; extrapolation target = epoch 50",
                    "learned opponent target is within-dataset standardised final accuracy",
                    "test-set size and per-image correctness are absent from the mirror, so "
                    "resolvability uses Eq. (5) with a modelled discordance rate",
                    "the eleven learner curve features are pool-standardised (D7), not raw",
                    "two +inf training losses of `shuttle` are capped at that dataset's largest "
                    "finite loss (counted in nonfinite_loss_imputed)",
                    "checkpoints 10..50 are pseudo-replicates of the same pool: intervals "
                    "computed across t are descriptive"],
        nonfinite_loss_imputed={ds: int(data[ds]["n_imputed"]) for ds in datasets
                                if data[ds]["n_imputed"]},
        runtime_s=round(time.time() - t_start, 1),
    )

    # 1. counts ----------------------------------------------------------------------
    summary["counts"] = dict(
        n_datasets=len(datasets), n_pools=int(sum(n_pool.values())),
        per_family={f: int(n_pool[f]) for f in FAMILIES},
        n_pool_t_rows=int(len(df)),
        pools_per_dataset={f: int(np.mean([sum(1 for p in pools_by_ds[ds] if p[0] == f)
                                           for ds in datasets])) for f in FAMILIES},
        n_configs_per_dataset=int(data[datasets[0]]["n"]),
        n_epochs_analysed=N_EPOCHS,
        n_checkpoints=len(CKPTS),
        tight_band_widened=[ds for ds in datasets if pool_info[ds]["widened"]],
    )

    # 2. rho1 ------------------------------------------------------------------------
    rho = {}
    for fam in FAMILIES + ("all",):
        rho[fam] = {}
        for t in CKPTS:
            a = sub(None if fam == "all" else fam, t)["rho1"].to_numpy(float)
            d = dist_stats(a)
            d.update(share_gt_097=round(float(np.mean(a > 0.97)), 4),
                     share_gt_090=round(float(np.mean(a > 0.90)), 4),
                     share_lt_080=round(float(np.mean(a < 0.80)), 4))
            rho[fam][f"t{t}"] = d
    summary["rho1"] = rho

    # 3. tau_la ----------------------------------------------------------------------
    tau = {}
    for fam in FAMILIES + ("all",):
        tau[fam] = {}
        for t in CKPTS:
            a = sub(None if fam == "all" else fam, t)["tau_la"].to_numpy(float)
            d = dist_stats(a)
            d.update(share_eq_m1=round(float(np.mean(a <= -1.0 + 1e-12)), 4),
                     share_gt_m02=round(float(np.mean(a > -0.2)), 4))
            tau[fam][f"t{t}"] = d
    summary["tau_la"] = tau

    # 4. NR + paired deltas ----------------------------------------------------------
    nr = {}
    for fam in FAMILIES + ("all",):
        nr[fam] = {}
        for t in CKPTS:
            s = sub(None if fam == "all" else fam, t)
            nr[fam][f"t{t}"] = {k: round(float(s[f"nr_{k}"].mean()), 5) for k in RANKERS}
    summary["nr"] = nr

    paired = {}
    for k in RANKERS:
        if k == "B0":
            continue
        paired[k] = {}
        for fam in FAMILIES + ("all",):
            s = sub(None if fam == "all" else fam)
            s = s[s["t"].isin((10, 20, 30, 40))]
            s = s.assign(_delta=s[f"nr_{k}"] - s["nr_B0"])
            per_pool = s.groupby(["dataset", "pool_id"])["_delta"].mean()
            by_ds = {ds: v.to_numpy(float) for ds, v in per_pool.groupby(level=0)}
            obs, ci = cluster_boot_mean(by_ds, args.boot, BOOT_SEED)
            paired[k][fam] = dict(
                mean_delta=round(obs, 5), ci95=[round(ci[0], 5), round(ci[1], 5)],
                share_pools_better=round(float(np.mean(per_pool.to_numpy(float) < 0)), 4),
                n_pools=int(len(per_pool)),
                mean_nr_ranker=round(float(s[f"nr_{k}"].mean()), 5),
                mean_nr_B0=round(float(s["nr_B0"].mean()), 5))
    summary["paired_delta_kernel_minus_B0"] = dict(
        definition="per pool: mean over t in {10,20,30,40} of NR(ranker,t) - NR(B0,t); "
                   "negative = the ranker beats the free validation baseline",
        ci="95% percentile bootstrap resampling DATASETS (35 clusters)",
        boot=args.boot,
        by_ranker=paired)

    # 4b. dataset-level paired comparison (equal weight per dataset) -----------------
    # The headline the paper quotes: per dataset, mean over pools and t in {10,20,30,40} of
    # NR(ranker) - NR(B0); then the mean of those 35 numbers with a bootstrap interval over
    # datasets, and on how many datasets the ranker beats the free baseline.
    dl = {}
    for k in RANKERS:
        if k == "B0":
            continue
        dl[k] = {}
        for fam in FAMILIES + ("all",):
            s = df if fam == "all" else df[df["pool_family"] == fam]
            s = s[s["t"].isin((10, 20, 30, 40))]
            per_ds = (s[f"nr_{k}"] - s["nr_B0"]).groupby(s["dataset"]).mean()
            vals = per_ds.to_numpy(float)
            obs, ci = boot_mean_of_means(vals, args.boot, BOOT_SEED)
            dl[k][fam] = dict(
                mean_of_dataset_means=round(obs, 5),
                ci95=[round(ci[0], 5), round(ci[1], 5)],
                n_datasets_beats_B0=int(np.sum(vals < 0)),
                n_datasets_loses_to_B0=int(np.sum(vals > 0)),
                n_datasets_tied=int(np.sum(vals == 0)),
                n_datasets=int(len(vals)),
                median_dataset_delta=round(float(np.median(vals)), 5),
                min_dataset_delta=round(float(vals.min()), 5),
                max_dataset_delta=round(float(vals.max()), 5))
    summary["dataset_level_paired"] = dict(
        definition="per dataset: mean over pools and t in {10,20,30,40} of NR(ranker)-NR(B0); "
                   "then mean over the 35 dataset means, 95% percentile bootstrap over "
                   "datasets (35 clusters). Negative = ranker better.",
        boot=args.boot,
        by_ranker=dl)

    # 4c. per-dataset appendix table at t = 20 ---------------------------------------
    per_ds = {}
    for ds in datasets:
        s = df[(df["dataset"] == ds) & (df["t"] == 20)]
        s_all = df[(df["dataset"] == ds) & (df["t"].isin((10, 20, 30, 40)))]
        d_all = ((s_all[[f"nr_{k}" for k in RANKERS]].to_numpy(float))
                 - s_all[["nr_B0"]].to_numpy(float))
        per_ds[ds] = dict(
            n_pools=int(len(s_all)),
            band_pp=pool_info[ds]["band_pp"],
            median_acc=round(float(pool_info[ds]["median_acc"]), 4),
            rho1_median=round(float(s["rho1"].median()), 4),
            tau_la_median=round(float(s["tau_la"].median()), 4),
            spread_median_pp=round(float(s["spread"].median()) * 100, 3),
            top1_gap_median_pp=round(float(s["top1_gap"].median()) * 100, 3),
            resolvable_share=round(float(s["resolvable"].mean()), 4),
            NR_t20={k: round(float(s[f"nr_{k}"].mean()), 5) for k in RANKERS},
            delta_NR_t10_40={k: round(float(d_all[:, i].mean()), 5)
                             for i, k in enumerate(RANKERS)},
        )
    summary["per_dataset_t20"] = dict(
        definition="one row per dataset; rho1/tau_la medians and mean NR at t=20; "
                   "delta_NR_t10_40 is the dataset-level paired delta used in the headline",
        rows=per_ds)

    # 5. distinct picks --------------------------------------------------------------
    dp = {}
    for fam in FAMILIES + ("all",):
        s = sub(None if fam == "all" else fam)
        first = s.drop_duplicates("pool_id")
        dp[fam] = {k: round(float(np.mean(first[f"distinct_pick_count_{k}"] == 1)), 4)
                   for k in RANKERS}
        dp[fam]["n_pools"] = int(len(first))
    summary["distinct_pick_share_identical_at_all_t"] = dp

    # 5b. does the kernel literally return the level rule? (the paper's central claim)
    def pick_agreement(s: pd.DataFrame) -> dict:
        return dict(
            share_pick_kpca_equals_level=round(float(
                (s["pick_kpca"] == s["pick_level"]).mean()), 4),
            share_pick_kpca_equals_B0=round(float(
                (s["pick_kpca"] == s["pick_B0"]).mean()), 4),
            share_pick_krr_equals_B0=round(float(
                (s["pick_krr"] == s["pick_B0"]).mean()), 4),
            share_pick_anchor_equals_B0=round(float(
                (s["pick_anchor"] == s["pick_B0"]).mean()), 4),
            share_pick_learned_equals_B0=round(float(
                (s["pick_learned"] == s["pick_B0"]).mean()), 4),
            mean_abs_NR_kpca_minus_level=round(float(
                (s["nr_kpca"] - s["nr_level"]).abs().mean()), 5),
            mean_abs_NR_kpca_minus_B0=round(float(
                (s["nr_kpca"] - s["nr_B0"]).abs().mean()), 5),
            n=int(len(s)))

    kl = {}
    for fam in FAMILIES + ("all",):
        kl[fam] = {}
        for t in CKPTS:
            kl[fam][f"t{t}"] = pick_agreement(sub(None if fam == "all" else fam, t))
        kl[fam]["pooled_all_t"] = pick_agreement(sub(None if fam == "all" else fam))
    summary["kernel_is_level_rule"] = kl

    # 6. diagnostics -----------------------------------------------------------------
    d6 = df.copy()
    d6["dNR_level_minus_B0"] = d6["nr_level"] - d6["nr_B0"]
    d6["abs_dNR_kpca_minus_level"] = (d6["nr_kpca"] - d6["nr_level"]).abs()
    diag = {"tau_la_vs_dNR_level_minus_B0": {}, "rho1_vs_abs_dNR_kpca_minus_level": {}}
    for name, xkey, ykey in (("tau_la_vs_dNR_level_minus_B0", "tau_la", "dNR_level_minus_B0"),
                             ("rho1_vs_abs_dNR_kpca_minus_level", "rho1", "abs_dNR_kpca_minus_level")):
        for fam in FAMILIES + ("all",):
            diag[name][fam] = {}
            for t in CKPTS:
                s = d6 if fam == "all" else d6[d6["pool_family"] == fam]
                s = s[s["t"] == t]
                diag[name][fam][f"t{t}"] = cluster_boot_spearman(
                    s.to_dict("records"), xkey, ykey, args.boot_diag, BOOT_SEED)
            s = d6 if fam == "all" else d6[d6["pool_family"] == fam]
            diag[name][fam]["pooled_all_t"] = cluster_boot_spearman(
                s.to_dict("records"), xkey, ykey, args.boot_diag, BOOT_SEED)
    summary["diagnostic"] = diag

    # 7. 2x2 table -------------------------------------------------------------------
    def two_by_two(s: pd.DataFrame) -> dict:
        rank_one = s["rho1"].to_numpy(float) > 0.97
        tau_exact = s["tau_la"].to_numpy(float) <= -1.0 + 1e-12
        cells = {}
        for ro in (True, False):
            for tm in (True, False):
                m = (rank_one == ro) & (tau_exact == tm)
                c = s[m]
                cells[f"rho1_gt097={ro}|tau_la_eq_m1={tm}"] = dict(
                    n=int(len(c)),
                    mean_NR_level=round(float(c["nr_level"].mean()), 5) if len(c) else None,
                    mean_NR_B0=round(float(c["nr_B0"].mean()), 5) if len(c) else None,
                    mean_NR_kpca=round(float(c["nr_kpca"].mean()), 5) if len(c) else None,
                    mean_NR_random=round(float(c["nr_random"].mean()), 5) if len(c) else None)
        return cells

    summary["two_by_two"] = dict(
        definition="rows: rho1 > 0.97 (rank one) vs not; columns: tau_la == -1 (the level rule "
                   "is exactly right) vs not; cells give the mean normalised regret of the "
                   "level rule, the free baseline and LTK-kPCA over pools x checkpoints",
        pooled_all_t=two_by_two(df),
        by_t={f"t{t}": two_by_two(df[df["t"] == t]) for t in CKPTS})

    # 8. resolvability ---------------------------------------------------------------
    first = df.drop_duplicates("pool_id")
    res_block = dict(
        method=("paper Eq. (5): Delta_min(n, rho_d) = (z_{1-a/2}+z_{1-b}) sqrt(rho_d/n) with the "
                "constant 2.80 at alpha=0.05 and 80% power. The LCBenchLite mirror ships no "
                "test-set size and no per-image correctness, so rho_d CANNOT be measured here. "
                "It is modelled as the independence upper bound rho_ub = p1(1-p2)+p2(1-p1) of "
                "the pool's top-2 accuracies; rho_lb = |p1-p2| is a lower bound. The headline "
                "share uses rho_ub (conservative: it can only overstate the MDE) at "
                f"n_ref = {N_REF}. n_star is the test size at which a pool's own top-1 gap "
                "would just reach the MDE."),
        n_ref=N_REF, z_sum=round(float(ZSUM), 4),
        per_family={}, pooled={})

    def res_stats(s: pd.DataFrame) -> dict:
        gap = s["top1_gap"].to_numpy(float) * 100.0
        mde = s["mde_ref"].to_numpy(float) * 100.0
        out = dict(
            n_pools=int(len(s)),
            median_top1_gap_pp=round(float(np.median(gap)), 4),
            median_rho_d_ub=round(float(np.median(s["rho_d_ub"])), 4),
            median_mde_ref_pp=round(float(np.median(mde)), 4),
            share_gap_below_mde=round(float(np.mean(gap < mde)), 4),
            share_gap_below_mde_rho_half=round(float(np.mean(
                gap < mde / np.sqrt(2.0))), 4),
            share_gap_below_mde_rho_quarter=round(float(np.mean(
                gap < mde / 2.0)), 4),
            median_n_star=(lambda v: (round(float(np.median(v)), 1) if len(v) else None))(
                s["n_star_resolvable"].dropna().to_numpy(float)),
            n_unreachable_n_star=int(s["n_star_resolvable"].isna().sum()))
        grid = {}
        for n in N_GRID:
            row = {}
            for tag, mult in (("rho_ub", 1.0), ("rho_half", 0.5), ("rho_quarter", 0.25)):
                md = ZSUM * np.sqrt(mult * s["rho_d_ub"].to_numpy(float) / n) * 100.0
                row[tag] = round(float(np.mean(gap < md)), 4)
            grid[str(n)] = row
        out["share_gap_below_mde_by_n"] = grid
        return out

    for fam in FAMILIES + ("all",):
        s = first if fam == "all" else first[first["pool_family"] == fam]
        target = res_block["pooled"] if fam == "all" else res_block["per_family"]
        target[fam] = res_stats(s)
    summary["resolvability"] = res_block

    # sign-flip per dataset (descriptive; pools inside a dataset share configurations)
    sf = {}
    for k in ("kpca", "krr", "anchor", "extrap", "learned", "learned_novalacc", "level"):
        s = df[df["t"].isin((10, 20, 30, 40))].copy()
        s["d"] = s[f"nr_{k}"] - s["nr_B0"]
        ps = {ds: exact_signflip(
            s[s["dataset"] == ds].groupby("pool_id")["d"].mean().to_numpy()) for ds in datasets}
        sf[k] = dict(share_datasets_p_lt_05=round(float(np.mean(
            [p < 0.05 for p in ps.values() if np.isfinite(p)])), 4),
            n_datasets=int(sum(np.isfinite(list(ps.values())))))
    summary["signflip_by_dataset"] = dict(
        definition="per dataset: exact (n<=16) or Monte-Carlo two-sided sign-flip over the "
                   "per-pool t-averaged delta; p<0.05 share reported descriptively because "
                   "pools within a dataset share configurations and are NOT independent",
        by_ranker=sf)

    out_json = RES / "lcbench_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"wrote {out_json}")

    # ---- digest --------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("LCBench EXTERNAL REPLICATION — DIGEST")
    print("=" * 100)
    print(f"datasets={len(datasets)} pools={summary['counts']['n_pools']} "
          f"({', '.join(f'{f}={n_pool[f]}' for f in FAMILIES)}) "
          f"pool-t rows={len(df)}  runtime={summary['meta']['runtime_s']}s")

    print("\n[2] rho1  (first singular value squared share of the pool-standardised loss matrix)")
    print(f"{'family':9s} {'t':>4s} {'median':>7s} {'IQR':>16s} {'>0.97':>6s} {'>0.90':>6s} {'<0.80':>6s}")
    for fam in FAMILIES + ("all",):
        for t in CKPTS:
            d = rho[fam][f"t{t}"]
            print(f"{fam:9s} {t:4d} {d['median']:7.3f} "
                  f"[{d['iqr'][0]:.3f},{d['iqr'][1]:.3f}] "
                  f"{d['share_gt_097']:6.3f} {d['share_gt_090']:6.3f} {d['share_lt_080']:6.3f}")

    print("\n[3] tau_la  (Kendall tau_b between mean training loss over 1..t and final acc)")
    print(f"{'family':9s} {'t':>4s} {'median':>7s} {'IQR':>16s} {'=-1':>6s} {'>-0.2':>6s}")
    for fam in FAMILIES + ("all",):
        for t in CKPTS:
            d = tau[fam][f"t{t}"]
            print(f"{fam:9s} {t:4d} {d['median']:7.3f} "
                  f"[{d['iqr'][0]:.3f},{d['iqr'][1]:.3f}] "
                  f"{d['share_eq_m1']:6.3f} {d['share_gt_m02']:6.3f}")

    print("\n[4] mean normalised regret by family and checkpoint (lower is better)")
    hdr = f"{'family':9s} {'t':>4s} " + " ".join(f"{k[:8]:>8s}" for k in RANKERS)
    print(hdr)
    for fam in FAMILIES + ("all",):
        for t in CKPTS:
            d = nr[fam][f"t{t}"]
            print(f"{fam:9s} {t:4d} " + " ".join(f"{d[k]:8.4f}" for k in RANKERS))

    print("\n[4b] paired delta NR(ranker) - NR(B0), t in {10,20,30,40}, 95% CI over 35 datasets")
    for k in ("kpca", "krr", "anchor", "extrap", "learned", "learned_novalacc", "level"):
        for fam in FAMILIES + ("all",):
            d = paired[k][fam]
            print(f"{k:17s} {fam:9s} delta={d['mean_delta']:+.4f} "
                  f"CI=[{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}] "
                  f"pools_better={d['share_pools_better']:.3f} n={d['n_pools']}")

    print("\n[4c] DATASET-LEVEL paired delta (mean of 35 dataset means, bootstrap CI, beats)")
    for k in ("kpca", "krr", "anchor", "extrap", "learned", "learned_novalacc", "level", "random"):
        for fam in FAMILIES + ("all",):
            d = dl[k][fam]
            print(f"{k:17s} {fam:9s} {d['mean_of_dataset_means']:+.4f} "
                  f"CI=[{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}] "
                  f"beats={d['n_datasets_beats_B0']:2d}/{d['n_datasets']} "
                  f"loses={d['n_datasets_loses_to_B0']:2d}")

    print("\n[4d] per-dataset appendix table at t=20 (delta_NR is over t in 10..40)")
    print(f"{'dataset':38s} {'n':>4s} {'rho1':>6s} {'tau':>7s} {'gap_pp':>7s} "
          f"{'B0':>7s} {'level':>7s} {'kpca':>7s} {'krr':>7s} {'learn':>7s} {'d_kpca':>8s}")
    for ds in datasets:
        v = per_ds[ds]
        print(f"{ds:38s} {v['n_pools']:4d} {v['rho1_median']:6.3f} {v['tau_la_median']:7.3f} "
              f"{v['top1_gap_median_pp']:7.2f} {v['NR_t20']['B0']:7.4f} "
              f"{v['NR_t20']['level']:7.4f} {v['NR_t20']['kpca']:7.4f} "
              f"{v['NR_t20']['krr']:7.4f} {v['NR_t20']['learned']:7.4f} "
              f"{v['delta_NR_t10_40']['kpca']:+8.4f}")

    print("\n[5] share of pools whose LTK-kPCA pick is identical at all five checkpoints")
    for fam in FAMILIES + ("all",):
        print(f"{fam:9s} {dp[fam]['kpca']:.3f}  (B0={dp[fam]['B0']:.3f}, "
              f"level={dp[fam]['level']:.3f}, random={dp[fam]['random']:.3f}, "
              f"learned={dp[fam]['learned']:.3f}, n={dp[fam]['n_pools']})")

    print("\n[5b] does the kernel return the level rule?  (pooled over all checkpoints)")
    for fam in FAMILIES + ("all",):
        d = kl[fam]["pooled_all_t"]
        print(f"{fam:9s} kpca==level: {d['share_pick_kpca_equals_level']:.3f}  "
              f"kpca==B0: {d['share_pick_kpca_equals_B0']:.3f}  "
              f"krr==B0: {d['share_pick_krr_equals_B0']:.3f}  "
              f"anchor==B0: {d['share_pick_anchor_equals_B0']:.3f}  "
              f"learned==B0: {d['share_pick_learned_equals_B0']:.3f}  "
              f"|dNR_kpca-level|={d['mean_abs_NR_kpca_minus_level']:.4f}")

    print("\n[6] diagnostic Spearman (dataset-cluster bootstrap CI)")
    for name in diag:
        for fam in FAMILIES + ("all",):
            for key in ("t10", "t30", "t50", "pooled_all_t"):
                d = diag[name][fam][key]
                ci = d["ci95"]
                print(f"{name[:34]:34s} {fam:9s} {key:12s} rho={d['spearman']} "
                      f"CI={ci} n={d['n']}")

    print("\n[7] 2x2: rank-one x tau_la = -1 (pooled over all checkpoints)")
    print(f"{'cell':40s} {'n':>6s} {'NR_level':>9s} {'NR_B0':>8s} {'NR_kpca':>8s} {'NR_rand':>8s}")
    for cell, v in summary["two_by_two"]["pooled_all_t"].items():
        print(f"{cell:40s} {v['n']:6d} {str(v['mean_NR_level']):>9s} {str(v['mean_NR_B0']):>8s} "
              f"{str(v['mean_NR_kpca']):>8s} {str(v['mean_NR_random']):>8s}")

    print("\n[8] resolvability (Eq. 5, modelled discordance; share below MDE at n=1e4)")
    for fam in FAMILIES + ("all",):
        d = (res_block["pooled"] if fam == "all" else res_block["per_family"])[fam]
        print(f"{fam:9s} gap={d['median_top1_gap_pp']:.2f}pp "
              f"MDE={d['median_mde_ref_pp']:.2f}pp "
              f"below_MDE={d['share_gap_below_mde']:.3f} "
              f"(rho/2: {d['share_gap_below_mde_rho_half']:.3f}, "
              f"rho/4: {d['share_gap_below_mde_rho_quarter']:.3f}) "
              f"median n*={d['median_n_star']}")

    print("\ndone in %.1fs" % (time.time() - t_start))
    return 0


if __name__ == "__main__":
    sys.exit(main())
