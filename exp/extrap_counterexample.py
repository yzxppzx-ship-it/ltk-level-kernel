"""Reproduce the counterexample of Appendix D: a power law is not a level rule.

The manuscript's Proposition 1 covers rankers whose score is a function of the Gram matrix.
A two-parameter power-law fit is not one: on an exactly rank-one curve family its predicted
final loss is not monotone in the level coordinate, and its top pick moves with the fit
window. This script prints both facts, so the appendix's numbers are reproducible rather than
transcribed.

Run: python exp/extrap_counterexample.py
"""
import numpy as np

U = np.array([-1.0, 0.0, 1.0, 2.0, 5.0, 20.0])
T = np.arange(1, 41, dtype=float)
C = 3.0 * T ** -0.2
D = 0.8 * T ** -0.8
L = C[None, :] + U[:, None] * D[None, :]          # exactly rank one: L_i(t) = c_t + u_i d_t


def fit_predict(window: int, horizon: int = 40) -> np.ndarray:
    pred = []
    x = np.log(T[:window])
    A = np.column_stack([np.ones_like(x), x])
    for i in range(len(U)):
        coef, *_ = np.linalg.lstsq(A, np.log(L[i, :window]), rcond=None)
        pred.append(float(np.exp(coef[0] + coef[1] * np.log(horizon))))
    return np.array(pred)


def main() -> int:
    p = fit_predict(10)
    print("predicted final loss, fit window t<=10:", np.round(p, 3).tolist())
    print("arg-min u at that window:", U[int(np.argmin(p))])
    print("monotone increasing in u?", bool(np.all(np.diff(p) > 0)))
    for w in (3, 5, 10, 15, 20, 30, 40):
        print(f"  window {w:2d}: pick u = {U[int(np.argmin(fit_predict(w)))]:+.0f}")
    print("\nreading: the true best run is u=-1. The extrapolator finds it only when the fit "
          "window spans the whole horizon; at short windows it picks u=5, one of the worst.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
