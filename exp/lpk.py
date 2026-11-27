"""LTK: loss-trajectory kernel, and the three ranking operationalisations.

an earlier internal review changes (see the internal-review notes):
  * renamed from T-LPK to LTK: this is an RBF on standardised loss prefixes, NOT the
    loss path kernel of Chen et al. (2023), which is a datapoint-level kernel built
    from gradient agreement [R1-06];
  * distances are averaged over the prefix (per-step mean squared difference), so the
    kernel is not dominated by prefix length and a single bandwidth stays meaningful
    for every t [R1-06];
  * the bandwidth is computed once from the first `sigma_window` checkpoints instead
    of being recomputed at every t [R1-06];
  * Kendall tau is tie-aware (`variant='b'` on scores, not argsort positions) [R1-11];
  * R2/R3 folds are balanced random permutations with a fixed analysis seed, not the
    parity of the config list (which in the `cross` pool would align with the
    sprinter/marathoner design axis) [R1-11].
"""
import numpy as np
from scipy.stats import kendalltau

SIGMA_WINDOW = 10
ANALYSIS_SEED = 20260101


def paths_from_metrics(rows, key="train_loss"):
    return np.array([r[key] for r in rows], dtype=np.float64)


def standardize_paths(P):
    """P: [M, T] -> z-score each checkpoint across the pool (removes common descent)."""
    mu = P.mean(axis=0, keepdims=True)
    sd = P.std(axis=0, keepdims=True) + 1e-8
    return (P - mu) / sd


def mean_sq_dist(Z):
    """[M,M] per-step mean squared difference between standardised prefixes."""
    T = Z.shape[1]
    sq = (Z * Z).sum(axis=1, keepdims=True)
    D2 = np.maximum(sq + sq.T - 2.0 * (Z @ Z.T), 0.0)
    return D2 / max(1, T)


def fixed_sigma(P, window=SIGMA_WINDOW):
    """Median-heuristic bandwidth from the first `window` checkpoints, computed once."""
    w = min(window, P.shape[1])
    D2 = mean_sq_dist(standardize_paths(P[:, :w]))
    iu = np.triu_indices(D2.shape[0], k=1)
    med = np.median(D2[iu]) if len(iu[0]) else 1.0
    return float(np.sqrt(max(med, 1e-12)))


def lpk_kernel(P, t=None, sigma=None, sigma_window=SIGMA_WINDOW):
    """LTK on the prefix of length t."""
    Q = P if t is None else P[:, :t]
    Z = standardize_paths(Q)
    D2 = mean_sq_dist(Z)
    if sigma is None:
        sigma = fixed_sigma(P, sigma_window)
    return np.exp(-D2 / (2.0 * sigma ** 2))


def krr_predict(Kc, kt, y, lam=1e-2):
    n = Kc.shape[0]
    alpha = np.linalg.solve(Kc + lam * np.eye(n), y)
    return kt @ alpha


def _order(score):
    """Deterministic best-first order; ties broken by index."""
    return np.argsort(-np.asarray(score, dtype=float), kind="stable")


def rank_r1_krr(K, y_acc, lam=1e-2):
    """R1: leave-one-config-out kernel ridge regression on the trajectory kernel.

    For each run i, calibrate on all OTHER configurations and predict i's final
    accuracy. No run's own final label is used.
    """
    M = K.shape[0]
    y = np.asarray(y_acc, dtype=np.float64)
    score = np.zeros(M)
    for i in range(M):
        cal = np.array([j for j in range(M) if j != i])
        score[i] = float(krr_predict(K[np.ix_(cal, cal)], K[i, cal], y[cal], lam=lam))
    return score, _order(score)


def balanced_folds(M, seed=ANALYSIS_SEED):
    """Two balanced random folds, independent of config ordering."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(M)
    half = M // 2
    return [np.sort(idx[:half]), np.sort(idx[half:])]


def kpca_scores(K):
    """Leading kernel-PCA score vector, sign-unfixed (for sign-invariant statistics)."""
    M = K.shape[0]
    J = np.eye(M) - np.ones((M, M)) / M
    Kc = J @ K @ J
    w, V = np.linalg.eigh(Kc)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    return V[:, 0] * np.sqrt(max(w[0], 0.0))


def rank_r2_kpca(K, y_acc, seeds=(ANALYSIS_SEED,)):
    """R2: unsupervised kernel-PCA axis; sign fixed on the complementary fold,
    averaged over several balanced fold partitions."""
    M = K.shape[0]
    vec = kpca_scores(K)
    y = np.asarray(y_acc, dtype=np.float64)
    signs = []
    for sd in seeds:
        for f in range(2):
            cal = balanced_folds(M, sd)[1 - f]
            s = np.corrcoef(vec[cal], y[cal])[0, 1] if np.std(vec[cal]) > 1e-12 else 0.0
            signs.append(-1.0 if (np.isfinite(s) and s < 0) else 1.0)
    score = vec * float(np.sign(np.mean(signs)) if np.mean(signs) != 0 else 1.0)
    return score, _order(score)


def rank_r3_anchor(K, y_acc, seeds=(ANALYSIS_SEED,)):
    """R3: similarity to the best configuration of the complementary balanced fold."""
    M = K.shape[0]
    y = np.asarray(y_acc, dtype=np.float64)
    score = np.zeros(M)
    counts = np.zeros(M)
    for sd in seeds:
        folds = balanced_folds(M, sd)
        for f in range(2):
            tgt, cal = folds[f], folds[1 - f]
            best = cal[np.argmax(y[cal])]
            s = K[np.ix_(tgt, [best])].ravel()
            score[tgt] += s
            counts[tgt] += 1
    score = score / np.maximum(counts, 1)
    return score, _order(score)


RANKERS = {"R1_krr": rank_r1_krr, "R2_kpca": rank_r2_kpca, "R3_anchor": rank_r3_anchor}


def score_tau(score, y_final, higher_better=True):
    """Tie-aware Kendall tau between a score vector and the final performance."""
    yv = np.asarray(y_final, dtype=np.float64)
    if not higher_better:
        yv = -yv
    t, _ = kendalltau(np.asarray(score, dtype=float), yv, variant="b")
    return float(t) if np.isfinite(t) else 0.0


def regret_of(ranking, y_final, higher_better=True):
    yv = np.asarray(y_final, dtype=np.float64)
    if higher_better:
        return float(yv.max() - yv[ranking[0]])
    return float(yv[ranking[0]] - yv.min())


def overlap_topk(ranking, y_final, k=3, higher_better=True):
    yv = np.asarray(y_final, dtype=np.float64)
    true_top = set(np.argsort(-yv if higher_better else yv)[:k].tolist())
    pred_top = set(np.asarray(ranking)[:k].tolist())
    return len(true_top & pred_top) / k


def evaluate_rankers(P, y_final, t, higher_better=True, variants=None):
    """One seed slice: P [M,T] trajectories, y_final [M]."""
    K = lpk_kernel(P, t)
    out = {}
    for name, fn in RANKERS.items():
        if variants is not None and name not in variants:
            continue
        score, rk = fn(K, y_final)
        out[name] = dict(tau=score_tau(score, y_final, higher_better),
                         regret=regret_of(rk, y_final, higher_better),
                         top3=overlap_topk(rk, y_final, 3, higher_better),
                         ranking=rk.tolist())
    return out
