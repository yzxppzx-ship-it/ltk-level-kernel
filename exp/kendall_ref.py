"""Small tie-aware Kendall wrapper used by the free-baseline analysis."""
import numpy as np
from scipy.stats import kendalltau


def kendall_b(a, b) -> float:
    t, _ = kendalltau(np.asarray(a, dtype=float), np.asarray(b, dtype=float), variant="b")
    return float(t) if np.isfinite(t) else 0.0
