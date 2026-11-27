"""Early-warning signals W1..W6 and the breakdown detector.

Design constraint: every signal at checkpoint t must be computable ONLINE from
data a practitioner actually has at t -- the loss paths and a validation set.
Nothing here may use a run's final performance, except the *training labels* of
the offline detector (which is what a deployed detector predicts without labels).

W1  kernel conditioning      geometry of the trajectory kernel
W2  unsupervised rank margin separation of the top two LPK-kPCA scores
W3  retro-consistency        LPK ranking at t vs. at t//2
W4  trajectory divergence    rate of change of pairwise path distances
W5  extrapolation residual   deviation from a power-law fit of the loss curve
W6  validation margin        top-1 vs top-2 validation accuracy gap / noise
"""
import numpy as np

from lpk import kpca_scores, lpk_kernel, rank_r2_kpca

SIGNAL_NAMES = ["W1_cond", "W2_margin", "W3_retro", "W4_div", "W5_extrap", "W6_valmargin"]


def _spearman(a, b):
    from scipy.stats import spearmanr
    r, _ = spearmanr(a, b)
    return float(r) if np.isfinite(r) else 0.0


def w1_conditioning(K, k=5):
    lam = np.linalg.eigvalsh(K)[::-1]
    lam = np.maximum(lam, 1e-12)
    kk = min(k, len(lam) - 1)
    return float(np.log(lam[0] / lam[kk]))


def w2_margin(K, boot=32, seed=0):
    """Top-1 vs top-2 gap of the unsupervised kPCA score, in bootstrap sd units."""
    from lpk import kpca_scores
    M = K.shape[0]
    rng = np.random.default_rng(seed)
    s0 = kpca_scores(K)
    gaps = []
    for _ in range(boot):
        A = rng.normal(size=(M, M))
        Kb = K + 1e-3 * (A @ A.T)   # small PSD perturbation
        s = kpca_scores(Kb)
        order = np.sort(s)[::-1]
        gaps.append(order[0] - order[1])
    sd = float(np.std(gaps)) + 1e-9
    order = np.sort(s0)[::-1]
    return float((order[0] - order[1]) / sd)


def w3_retro(P, t):
    """Sign-invariant disagreement between the kPCA ordering now and at t//2."""
    from scipy.stats import kendalltau
    t2 = max(3, t // 2)
    s_now = kpca_scores(lpk_kernel(P, t))
    s_old = kpca_scores(lpk_kernel(P, t2))
    tau, _ = kendalltau(s_now, s_old)
    return float(1.0 - abs(tau)) if np.isfinite(tau) else 0.0


def w4_divergence(P, t, dt=2):
    """Scale-free rate of change of pairwise trajectory separations."""
    if t <= dt + 1:
        return 0.0
    iu = np.triu_indices(P.shape[0], k=1)

    def dmat(prefix):
        Z = P[:, :prefix]
        Z = (Z - Z.mean(0, keepdims=True)) / (Z.std(0, keepdims=True) + 1e-8)
        sq = (Z * Z).sum(axis=1, keepdims=True)
        D = np.maximum(sq + sq.T - 2.0 * (Z @ Z.T), 0.0)
        return np.sqrt(D)

    D_now = dmat(t)
    D_prev = dmat(t - dt)
    Zn = D_now / (D_now[iu].mean() + 1e-8)
    Zp = D_prev / (D_prev[iu].mean() + 1e-8)
    return float(np.abs(Zn[iu] - Zp[iu]).mean() / dt)


def w5_extrapolation(P, t):
    """Mean normalized residual of a log-loss power-law fit over the prefix."""
    if t < 4:
        return 0.0
    res = []
    for i in range(P.shape[0]):
        y = np.log(np.maximum(P[i, :t], 1e-6))
        x = np.log(np.arange(1, t + 1))
        A = np.column_stack([np.ones_like(x), x])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ coef
        res.append(float(np.abs(y - pred).mean() / (np.abs(y).mean() + 1e-8)))
    return float(np.mean(res))


def w6_valmargin(acc_at_t):
    """acc_at_t: [M] validation accuracies at checkpoint t."""
    a = np.sort(np.asarray(acc_at_t, dtype=np.float64))[::-1]
    if len(a) < 2:
        return 0.0
    noise = max(1e-9, float(np.std(a) / np.sqrt(len(a))))
    return float((a[0] - a[1]) / noise)


def signal_row(P, acc_at_t, t):
    K = lpk_kernel(P, t)
    return dict(
        W1_cond=w1_conditioning(K),
        W2_margin=w2_margin(K),
        W3_retro=w3_retro(P, t),
        W4_div=w4_divergence(P, t),
        W5_extrap=w5_extrapolation(P, t),
        W6_valmargin=w6_valmargin(acc_at_t),
    )


def build_feature_table(records, tau_threshold=0.5, horizon=5):
    """records: list of dicts with keys dataset, pool, seed, t, tau_future, signals.

    Label: will tau drop below threshold within `horizon` checkpoints?
    """
    import pandas as pd
    rows = []
    for r in records:
        sig = r["signals"]
        row = dict(dataset=r["dataset"], pool=r["pool"], seed=r["seed"], t=r["t"],
                   tau=r["tau"], label=int(r["tau_future"] < tau_threshold))
        row.update(sig)
        rows.append(row)
    return pd.DataFrame(rows)


def fit_detector(df, feature_cols=None, group_col="pool"):
    """Leave-one-pool-out logistic regression; returns per-fold AUC and importances."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    feature_cols = feature_cols or SIGNAL_NAMES
    out = dict(folds=[], auc_mean=None, auc_std=None, coef=None)
    aucs = []
    for g in sorted(df[group_col].unique()):
        tr = df[df[group_col] != g]
        te = df[df[group_col] == g]
        if tr["label"].nunique() < 2 or te["label"].nunique() < 2:
            continue
        sc = StandardScaler().fit(tr[feature_cols])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(sc.transform(tr[feature_cols]), tr["label"].values)
        p = clf.predict_proba(sc.transform(te[feature_cols]))[:, 1]
        auc = float(roc_auc_score(te["label"].values, p))
        aucs.append(auc)
        out["folds"].append(dict(held_out=g, auc=auc, n_test=len(te)))
        out["coef"] = dict(zip(feature_cols, clf.coef_[0].round(4).tolist()))
    if aucs:
        out["auc_mean"] = float(np.mean(aucs))
        out["auc_std"] = float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0
    return out
