"""IID local power on the matched-margin Gamma bridge. Run directly with Python."""

import json
from pathlib import Path

import numpy as np
from scipy.special import digamma, gammaln
from scipy.stats import nbinom, norm, poisson


HERE = Path(__file__).resolve().parent
SETTINGS = {"main": (1, 1, 2, 2), "equal_loadings": (1, 2, 2, 2),
            "weak_overdispersion": (1, 1, 2, 10)}


def shifted(p, axis):
    moved = np.zeros_like(p)
    if axis == 0:
        moved[1:] = p[:-1]
    else:
        moved[:, 1:] = p[:, :-1]
    return moved


def private_convolution(p, rate):
    """Direct one-sided convolutions give every contribution inside the square."""
    weights = poisson.pmf(np.arange(len(p)), rate)
    def along(v):
        return np.convolve(v, weights)[:len(v)]
    return np.apply_along_axis(along, 1, np.apply_along_axis(along, 0, p))


def gamma_residual(x, y, l1, l2, a):
    d = a + l1 + l2
    n = x + y
    return np.exp(gammaln(a + n) - gammaln(a) - gammaln(x + 1) - gammaln(y + 1)
                  + a * np.log(a / d) + x * np.log(l1 / d) + y * np.log(l2 / d))


def mass(theta, eta, cutoff):
    b, l1, l2, a = theta
    k = np.arange(cutoff + 1)
    p = gamma_residual(k[:, None], k[None, :], l1, l2, a)
    private = private_convolution(p, b - eta)
    weights = poisson.pmf(k, eta)
    joint = weights[0] * private
    for r in range(1, len(k)):
        joint[r:, r:] += weights[r] * private[:-r, :-r]
    return joint


def outside_bound(cutoff, b, l1, l2, a):
    """Union bound from the exact one-coordinate Poisson + NB survival laws."""
    u = np.arange(cutoff + 1)
    return sum(poisson.sf(cutoff, b) + poisson.pmf(u, b) @ nbinom.sf(cutoff - u, a, a / (a + lam))
               for lam in (l1, l2))


def information(theta, cutoff):
    b, l1, l2, a = theta
    x, y = np.indices((cutoff + 1, cutoff + 1))
    n, d = x + y, a + l1 + l2
    residual = gamma_residual(x, y, l1, l2, a)
    p = private_convolution(residual, b)
    assert np.all(p > 0)
    s1, s2 = shifted(p, 0), shifted(p, 1)
    d_eta = shifted(s1, 1) - s1 - s2 + p
    d_b = s1 + s2 - 2 * p
    private_scores = [x / l1 - (a + n) / d, y / l2 - (a + n) / d,
                      digamma(a + n) - digamma(a) + np.log(a / d) + 1 - (a + n) / d]
    derivatives = [d_eta, d_b] + [private_convolution(residual * score, b) for score in private_scores]
    roots = np.stack([dp.ravel() / np.sqrt(p.ravel()) for dp in derivatives])
    fisher = roots @ roots.T
    projected = np.linalg.solve(fisher[1:, 1:], fisher[1:, 0])
    eff = fisher[0, 0] - fisher[0, 1:] @ projected
    mu1, mu2 = b + l1, b + l2
    e1, e2, cov = l1*l1/a, l2*l2/a, l1*l2/a
    ratio = l2/l1
    variance = ((ratio*mu1 + mu2/ratio)**2 + (l1+l2)**2/a)/2
    dx, dy = x-mu1, y-mu2
    psi = (dx*dy-cov - ratio/2*(dx**2 - dx - mu1 - e1)
           - (dy**2 - dy - mu2 - e2)/(2*ratio))
    inner = np.array([np.sum(psi * dp) for dp in derivatives])
    ares = dict(known=1/(variance*fisher[0,0]), estimated=1/(variance*eff))
    power = {label: float(norm.cdf(8*np.sqrt(i) - norm.ppf(.95))) for label, i in
             [("wald", 1/variance), ("score_known", fisher[0,0]), ("score_estimated", eff)]}
    result = dict(cutoff=cutoff, retained_mass=float(p.sum()),
                  outside_mass_upper_bound=float(outside_bound(cutoff, *theta)),
                  known_information=float(fisher[0,0]), efficient_information=float(eff),
                  are=ares, wald_variance=float(variance), local_power_at_h8=power,
                  nuisance_min_eigenvalue=float(np.linalg.eigvalsh(fisher[1:,1:]).min()),
                  score_mean_max_abs=float(max(abs(dp.sum()) for dp in derivatives)),
                  influence_inner=inner.tolist(), influence_variance=float(np.sum(p*psi**2)))
    return result, p, derivatives


def check_derivatives(theta):
    cutoff, t = 22, 1e-4
    result, p, derivatives = information(theta, cutoff)
    eta_slope = (-3*p + 4*mass(theta, t, cutoff) - mass(theta, 2*t, cutoff)) / (2*t)
    errors = [np.max(np.abs(eta_slope - derivatives[0]))]
    for j in range(4):
        shift = np.eye(4)[j] * t
        numeric = (mass(theta+shift, 0, cutoff) - mass(theta-shift, 0, cutoff)) / (2*t)
        errors.append(np.max(np.abs(numeric-derivatives[j+1])))
    assert max(errors) < 1e-8
    return [float(e) for e in errors]


def main():
    results = {}
    for name, params in SETTINGS.items():
        theta = np.array(params, dtype=float)
        grids = []
        for cutoff in (32, 64, 96):
            result, p, _ = information(theta, cutoff)
            grids.append(result)
        last = grids[-1]
        assert last["outside_mass_upper_bound"] < 1e-23
        assert max(abs(last[key]-grids[-2][key]) for key in ("known_information", "efficient_information")) < 1e-10
        np.testing.assert_allclose(last["influence_inner"], [1,0,0,0,0], atol=1e-10, rtol=0)
        np.testing.assert_allclose(last["influence_variance"], last["wald_variance"], atol=1e-10, rtol=0)
        assert last["nuisance_min_eigenvalue"] > 0
        t_vals = (1e-3, 1e-4)
        hellinger = [4*np.sum((np.sqrt(mass(theta,t,96))-np.sqrt(p))**2)/t**2 for t in t_vals]
        assert abs(hellinger[-1]/last["known_information"]-1) < 3e-5
        results[name] = dict(theta=theta.tolist(), grids=grids, derivative_order=["eta","b","lambda1","lambda2","alpha"],
                             max_abs_fd_error=check_derivatives(theta),
                             four_times_squared_root_distance_over_eta_squared=dict(zip(t_vals,hellinger)))
    (HERE/"score_theory.json").write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
