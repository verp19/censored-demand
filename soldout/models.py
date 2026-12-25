"""Regressions for a variable that is cut off from above at a limit that differs between observations.

y is what was recorded, limit is the ceiling of each observation (infinite if there is none). An observation
with y >= limit is censored: the latent value is known to be at least y and nothing more.
"""

import numpy as np
from scipy import optimize, sparse, special


def ols(X, y):
    """Coefficients and the standard deviation of residuals."""
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return b, np.sqrt(np.sum((y - X @ b) ** 2) / (len(y) - X.shape[1]))


def tobit(X, y, limit, Z=None, weights=None):
    """Maximum likelihood for y* = Xb + s * e with normal e, where y = min(y*, limit) is observed.

    The scale may differ between observations: log s = Zg, one constant if Z is not given.
    Returns b and g. Newton steps inside a trust region, with the exact Hessian.
    """
    censored = y >= limit
    Z = np.ones((len(y), 1)) if Z is None else Z
    w = (np.ones(len(y)) if weights is None else weights) / len(y)
    k = X.shape[1]

    def derivatives(theta):
        """Log-likelihood and its first and second derivatives in Xb and log s, observation by observation."""
        s = np.exp(Z @ theta[k:])
        z = (y - X @ theta[:k]) / s
        tail = special.log_ndtr(-z)
        hazard = np.exp(-0.5 * z**2 - tail) / np.sqrt(2 * np.pi)
        curve = hazard * (hazard - z)
        loglik = np.where(censored, tail, -np.log(s) - 0.5 * z**2)
        first = np.where(censored, hazard, z) / s, np.where(censored, hazard * z, z**2 - 1)
        second = (np.where(censored, curve, 1) / s**2, np.where(censored, curve * z + hazard, 2 * z) / s,
                  np.where(censored, curve * z**2 + hazard * z, 2 * z**2))
        return loglik, first, second

    def objective(theta):
        loglik, (d_mean, d_scale), _ = derivatives(theta)
        return -w @ loglik, -np.append(X.T @ (w * d_mean), Z.T @ (w * d_scale))

    def hessian(theta):
        mean, cross, scale = (w * second for second in derivatives(theta)[2])
        corner = X.T @ (Z * cross[:, None])
        return np.block([[X.T @ (X * mean[:, None]), corner], [corner.T, Z.T @ (Z * scale[:, None])]])

    b, s = ols(X, y)
    start = np.append(b, np.linalg.lstsq(Z, np.full(len(y), np.log(s)), rcond=None)[0])
    # a short step keeps the scale away from zero on the way
    fit = optimize.minimize(objective, start, jac=True, hess=hessian, method="trust-exact",
                            options={"gtol": 1e-6, "initial_trust_radius": 0.5, "max_trust_radius": 1.0})
    if not fit.success:
        raise RuntimeError(f"Tobit did not converge: {fit.message}")
    return fit.x[:k], fit.x[k:]


def lad(X, y):
    """Median regression through the dual linear programme: maximise y'd subject to X'd = 0, |d| <= 1.

    The coefficients are the shadow prices of the constraints.
    """
    dual = optimize.linprog(-y, A_eq=sparse.csc_matrix(X.T), b_eq=np.zeros(X.shape[1]), bounds=(-1, 1))
    return -dual.eqlin.marginals


def fitted(X, b):
    """Xb, or NaN for a row that needs a coefficient that could not be estimated."""
    known = ~np.isnan(b)
    return np.where(X[:, ~known].any(axis=1), np.nan, X[:, known] @ b[known])


def clad(X, y, limit, rounds=30):
    """Powell's censored least absolute deviations by the iterative algorithm of Buchinsky.

    The median of min(y*, limit) is min(Xb, limit), whatever the distribution of errors. So a median
    regression on the observations whose fitted median is below their limit estimates b; the set of such
    observations depends on b, and the two steps are repeated until the set stops changing.
    A coefficient that no kept observation depends on cannot be estimated and comes back as NaN.
    """
    keep = np.ones(len(y), dtype=bool)
    for _ in range(rounds):
        used = np.abs(X[keep]).sum(axis=0) > 0
        b = np.full(X.shape[1], np.nan)
        b[used] = lad(X[keep][:, used], y[keep])
        new = fitted(X, b) < limit
        if (new == keep).all():
            break
        keep = new
    return b


def expected_demand(median, s, floor):
    """E[exp(y*) | y* >= floor] for y* normal with mean `median` (all in logs) and deviation s."""
    a = (floor - median) / s
    return np.exp(median + s**2 / 2 + special.log_ndtr(s - a) - special.log_ndtr(-a))
