"""Ranking-reliability time series: tau(t), regret(t), breakdown time t*.

an earlier round (code audit) moved the three statistical primitives that had been copied into
`delta_paired.py` and `stats_corrected.py` (exact paired sign-flip test, Holm, collapse
flags) into this module, so there is exactly one implementation of each and the two
callers cannot drift apart.  `exact_signflip` and `holm` are regression-tested in
internal-review-notes/an earlier round/test_estimators.py against brute-force references.
"""
import itertools

import numpy as np
from scipy.stats import kendalltau


# ---------------------------------------------------------------- inference helpers
def exact_signflip(d) -> float:
    """Two-sided exact paired sign-flip (permutation) p-value.

    With S pairs there are 2^S sign assignments; the p-value is the fraction whose
    |mean| is at least the observed |mean| (ties counted, hence the tolerance).  The
    design floor is 2/2^S.  Single definition for every caller (an earlier round).
    """
    d = np.asarray(d, dtype=float)
    obs = abs(float(d.mean()))
    n = len(d)
    cnt = 0
    for signs in itertools.product((1.0, -1.0), repeat=n):
        if abs(float((d * np.array(signs)).mean())) >= obs - 1e-15:
            cnt += 1
    return cnt / 2 ** n


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values, in the input order.

    All-zero (identical) comparisons must enter the family with p=1.0, not be dropped:
    dropping them would shrink the family size and make the remaining corrections
    anti-conservative.  Callers are responsible for substituting 1.0 for an all-zero
    paired difference (see delta_paired.analyse).
    """
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ---------------------------------------------------------------- collapse flags
RATIO_STATS = ("deff", "rank90", "cond")


def collapse_flags(v, stat: str):
    """Three definitions of one spectral collapse event, plus right-censoring.

    `single_point`  : the condition occurs at least once after the extremum
    `stays`         : from the FIRST post-extremum checkpoint that satisfies it, it
                      holds to the end of training (the definition in the manuscript,
                      "staying below half from the first such checkpoint to the end")
    `three_consecutive` : three consecutive checkpoints satisfy it
    `censored`      : the extremum is in the last two checkpoints, so no post-extremum
                      fall can be observed at all

    an earlier round: this function is the single implementation; spectral_stats.py and
    stats_corrected.py both call it (they previously used two different censoring
    thresholds, len(post)<=2 vs <=1, so the same quantity had two values).

    Returns None when the curve cannot be scored (non-finite, or a ratio statistic
    whose maximum is non-positive so the halving criterion is undefined).  Note
    `log_lmin` is a *log* statistic and is legitimately negative, so the positivity
    guard must not be applied to it -- it previously was, which silently emptied the
    log_lmin column.
    """
    v = np.asarray(v, dtype=float)
    if v.size == 0 or not np.isfinite(v).all():
        return None
    if stat in RATIO_STATS and v.max() <= 0:
        return None
    worse_is_up = stat == "cond"                 # lower is better for the condition number
    pk = int(np.argmin(v) if worse_is_up else np.argmax(v))
    post = v[pk:]
    if worse_is_up:                              # collapse = a rise by a factor two
        hit = post >= 2.0 * v[pk]
    elif stat == "log_lmin":                     # collapse = the log-eigenvalue halves
        hit = (post - v[pk]) < -np.log(2.0)
    else:
        hit = post <= 0.5 * v[pk]
    if hit.size == 0:
        return None
    if hit.any():
        j0 = int(np.argmax(hit))                 # first point after the extremum
        stays = bool(np.all(hit[j0:]))
    else:
        stays = False
    three = bool(any(hit[j] and hit[j + 1] and hit[j + 2]
                     for j in range(max(0, len(hit) - 2))))
    return dict(single_point=bool(hit.any()),
                stays=stays,
                three_consecutive=three,
                censored=bool(len(post) <= 2))


def tau_series_from_runs(seed_slices, taus_by_t):
    """Aggregate tau(t) across seeds -> mean/std/ci."""
    out = {}
    for t, vals in taus_by_t.items():
        v = np.asarray(vals, dtype=np.float64)
        out[t] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                      n=int(len(v)), vals=v.tolist())
    return out


def breakdown_time(tau_by_t, tau0=0.5, window=3, min_t=5):
    """First t such that tau(t) < tau0 and stays below for `window` consecutive points.

    Returns None if never (censored observation -> handled as 'no breakdown' in stats).
    """
    ts = sorted(tau_by_t)
    for i, t in enumerate(ts):
        if t < min_t:
            continue
        if tau_by_t[t] >= tau0:
            continue
        nxt = ts[i:i + window]
        if len(nxt) < window:
            return None
        if all(tau_by_t[u] < tau0 for u in nxt):
            return t
    return None


def collapse_time(deff_by_t, frac=0.5, window=3):
    """First t **after the d_eff peak** where d_eff < frac*peak and stays there.

    an earlier internal review (F1): without the `t > argmax` constraint, a regime where
    d_eff rises from a low warmup value would be reported as "collapsed" during
    the rising phase. Collapse is only defined after the peak.
    """
    ts = sorted(deff_by_t)
    if not ts:
        return None
    peak_t = max(ts, key=lambda t: deff_by_t[t])
    peak = deff_by_t[peak_t]
    for i, t in enumerate(ts):
        if t <= peak_t:
            continue
        if deff_by_t[t] >= frac * peak:
            continue
        nxt = ts[i:i + window]
        if len(nxt) < window:          # not enough future observations => censored
            return None
        if all(deff_by_t[u] < frac * peak for u in nxt):
            return t
    return None


def bootstrap_ci(vals, stat=np.mean, n=1000, seed=0, alpha=0.05):
    vals = np.asarray(vals, dtype=np.float64)
    if len(vals) < 2:
        return (float(vals[0]) if len(vals) else float("nan"),) * 2
    rng = np.random.default_rng(seed)
    boots = [stat(rng.choice(vals, size=len(vals), replace=True)) for _ in range(n)]
    return (float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2)))


def partial_spearman(x, y, z):
    """Spearman correlation of x,y controlling for z (via residualisation on ranks)."""
    from scipy.stats import spearmanr
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rz = np.argsort(np.argsort(z)).astype(float)
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    r, p = spearmanr(ex, ey)
    return float(r), float(p)


def kaplan_meier(times, observed):
    """Kaplan-Meier survival estimate for right-censored event times.

    times    : array of observed times (event or censoring)
    observed : bool array, True where the event was actually observed
    Returns (grid, survival, n_at_risk, n_events) suitable for plotting/reporting.
    """
    times = np.asarray(times, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    uniq = np.unique(times)
    surv = []
    s = 1.0
    grid, n_risk, n_ev = [], [], []
    for t in uniq:
        at_risk = int(np.sum(times >= t))
        events = int(np.sum((times == t) & observed))
        if at_risk > 0:
            s *= (1.0 - events / at_risk)
        grid.append(float(t))
        surv.append(s)
        n_risk.append(at_risk)
        n_ev.append(events)
    return np.array(grid), np.array(surv), np.array(n_risk), np.array(n_ev)


def logrank_test(time_a, obs_a, time_b, obs_b):
    """Two-sample log-rank test. Returns (chi2, p_value)."""
    from scipy.stats import chi2 as chi2dist
    time = np.concatenate([time_a, time_b]).astype(float)
    obs = np.concatenate([obs_a, obs_b]).astype(bool)
    grp = np.concatenate([np.zeros(len(time_a), dtype=int), np.ones(len(time_b), dtype=int)])
    uniq = np.unique(time)
    o1 = e1 = v = 0.0
    for t in uniq:
        at_risk = time >= t
        n = at_risk.sum()
        n1 = (at_risk & (grp == 0)).sum()
        d = ((time == t) & obs).sum()
        d1 = ((time == t) & obs & (grp == 0)).sum()
        if n <= 1 or d == 0:
            continue
        o1 += d1
        e1 += d * n1 / n
        v += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    if v <= 0:
        return 0.0, 1.0
    chi2 = (o1 - e1) ** 2 / v
    return float(chi2), float(1 - chi2dist.cdf(chi2, 1))
