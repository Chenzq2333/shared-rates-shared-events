"""Exact-order Gamma quadrature for an affine rate and a common Poisson count."""
import numpy as np
from scipy.special import gammaln, logsumexp, roots_genlaguerre, xlogy


def log_probability(x, b, loadings, alpha, eta):
    x = np.asarray(x)
    lam = np.asarray(loadings, float)
    if (x.ndim != 1 or not len(x) or x.shape != lam.shape or np.any(x < 0)
            or np.any(x != np.floor(x)) or not np.all(np.isfinite(x))
            or not np.all(np.isfinite(lam)) or np.any(lam < 0)
            or not 0 <= eta <= b or not np.isfinite(b) or not alpha > 0):
        raise ValueError("Expected integer counts, nonnegative finite rates and positive shape.")
    x = x.astype(int)
    kappa = b - eta
    if np.isinf(alpha):
        rate = (kappa + lam)[None, :]
        log_weights = np.array([-sum(lam)])
    else:
        order = (int(x.sum()) + 2) // 2
        nodes, weights = roots_genlaguerre(order, alpha - 1)
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
            raise FloatingPointError("Quadrature weights outside the supported floating-point range")
        tilt = alpha + sum(lam)
        rate = kappa + nodes[:, None] * lam / tilt
        log_weights = np.log(weights / weights.sum()) - alpha * np.log1p(sum(lam) / alpha)
    terms = []
    for r in range(1 + (int(x.min()) if eta > 0 else 0)):
        y = x - r
        polynomial = (xlogy(y, rate) - gammaln(y + 1)).sum(axis=1)
        terms.append(xlogy(r, eta) - gammaln(r + 1) + logsumexp(log_weights + polynomial))
    return float(-eta - len(x) * kappa + logsumexp(terms))
