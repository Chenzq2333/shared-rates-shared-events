"""Moment diagnostic functions used by bootstrap_revision.py."""
import numpy as np
from scipy.special import gammaln
from scipy.stats import norm, poisson
from count_models import moment_diagnostic

LEVEL = .05
REGIMES = [
    {"regime": "main", "lambdas": [1., 2.], "alpha": 2., "b": 1.},
    {"regime": "symmetric", "lambdas": [2., 2.], "alpha": 2., "b": 1.},
    {"regime": "weak", "lambdas": [1., 2.], "alpha": 10., "b": 1.},
]
CRITICAL = float(norm.ppf(1-LEVEL))


def sigma0_squared(cfg):
    lam1, lam2 = cfg["lambdas"]
    a, b, v = lam2 / lam1, cfg["b"], 1 / cfg["alpha"]
    return .5 * ((a * (b+lam1) + (b+lam2)/a)**2 + v*(lam1+lam2)**2)


def batch_diagnostic(x):
    """x has shape (replication, observation, 2)."""
    n = x.shape[1]
    mu = np.mean(x, axis=1)
    centered = x - mu[:, None, :]
    v = np.mean(centered**2, axis=1)
    c = np.mean(centered[:, :, 0]*centered[:, :, 1], axis=1)
    delta = v - mu
    nonpositive = np.any(delta <= 0, axis=1)
    valid_delta = ~nonpositive & np.all(np.isfinite(delta), axis=1)
    d = np.full(len(x), np.nan)
    sw = np.full(len(x), np.nan)
    nul = np.full(len(x), np.nan)
    good = np.flatnonzero(valid_delta)
    if len(good):
        u = centered[good]
        vg, cg, dg, mg = v[good], c[good], delta[good], mu[good]
        a = np.sqrt(dg[:, 1]/dg[:, 0])
        d[good] = cg - np.sqrt(dg[:, 0]*dg[:, 1])
        psi_c = u[:, :, 0]*u[:, :, 1] - cg[:, None]
        psi_j = u[:, :, 0]**2 - vg[:, None, 0] - u[:, :, 0]
        psi_k = u[:, :, 1]**2 - vg[:, None, 1] - u[:, :, 1]
        psi = psi_c - .5*a[:, None]*psi_j - .5/a[:, None]*psi_k
        psi -= np.mean(psi, axis=1)[:, None]
        sw[good] = np.sqrt(np.mean(psi**2, axis=1)/n)
        nul[good] = np.sqrt(.5*((a*mg[:, 0]+mg[:, 1]/a)**2
                                     + (np.sqrt(dg[:, 0])+np.sqrt(dg[:, 1]))**2)/n)
    valid_sw = valid_delta & np.isfinite(sw) & (sw > 0)
    valid_null = valid_delta & np.isfinite(nul) & (nul > 0)
    reject_sw, reject_null = np.zeros(len(x), bool), np.zeros(len(x), bool)
    reject_sw[valid_sw] = d[valid_sw]/sw[valid_sw] > CRITICAL
    reject_null[valid_null] = d[valid_null]/nul[valid_null] > CRITICAL
    return {
        "D": d, "se_sandwich": sw, "se_null": nul,
        "delta1": delta[:, 0], "delta2": delta[:, 1],
        "nonpositive_delta": nonpositive,
        "valid_sandwich": valid_sw, "valid_null": valid_null,
        "reject_sandwich": reject_sw, "reject_null": reject_null,
    }


def simulate_batch(rng, cfg, batch):
    shape = (batch, cfg["n"])
    alpha = cfg["alpha"]
    if cfg["mixing"] == "gamma":
        tau = rng.gamma(alpha, 1/alpha, shape)
    else:
        lv = np.log1p(1/alpha)
        tau = np.exp(rng.normal(-.5*lv, np.sqrt(lv), shape))
    y = rng.poisson(tau[:, :, None]*np.asarray(cfg["lambdas"])[None, None, :])
    r = rng.poisson(cfg["eta"], shape)
    u = rng.poisson(cfg["b"]-cfg["eta"], shape+(2,))
    return y+u+r[:, :, None]


def independent_validation():
    # A direct finite pmf construction independent of batch_diagnostic.
    k = 160
    x, y = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    alpha, l1, l2, b = 2., 1., 2., 1.
    total = alpha+l1+l2
    p = np.exp(gammaln(alpha+x+y)-gammaln(alpha)-gammaln(x+1)-gammaln(y+1)
               + alpha*np.log(alpha/total)+x*np.log(l1/total)+y*np.log(l2/total))
    weights = poisson.pmf(np.arange(40), b)
    p = np.apply_along_axis(lambda a: np.convolve(a, weights)[:k], 0, p)
    p = np.apply_along_axis(lambda a: np.convolve(a, weights)[:k], 1, p)
    mu = np.array([b+l1, b+l2])
    delta = np.array([l1*l1/alpha, l2*l2/alpha])
    var = mu+delta
    cov = l1*l2/alpha
    a = l2/l1
    u, w = x-mu[0], y-mu[1]
    psi = u*w-cov-.5*a*(u*u-var[0]-u)-.5/a*(w*w-var[1]-w)
    exact = float(np.sum(p*psi**2))
    formula = sigma0_squared(REGIMES[0])
    assert abs(p.sum()-1)<1e-12
    assert abs(np.sum(p*psi))<1e-12
    assert abs(exact-formula)<1e-10

    # Moment-functional derivative under an infinitesimal point contamination.
    def d_from_raw(m1, m2, q1, q2, cross):
        return cross-m1*m2-np.sqrt((q1-m1*m1-m1)*(q2-m2*m2-m2))
    raw = np.array([mu[0], mu[1], var[0]+mu[0]**2,
                    var[1]+mu[1]**2, cov+mu[0]*mu[1]])
    xp = np.array([3., 5.])
    rawp = np.r_[xp, xp**2, xp.prod()]
    eps = 1e-7
    derivative = (d_from_raw(*((1-eps)*raw+eps*rawp))-d_from_raw(*raw))/eps
    direct_if = float(psi[3, 5])
    assert abs(derivative-direct_if)<2e-5

    # The conditional Poisson/Charlier identity for several tau/x values.
    identity_errors = []
    for tau in [.1, 1., 4.]:
        mj = b+np.array([l1,l2])*tau
        for z in [np.array([0.,0.]), np.array([2.,5.]), np.array([7.,1.])]:
            zz = z-mu
            q = (z-mj)**2-(z-mj)-mj
            left = zz.prod()-cov-.5*a*(zz[0]**2-var[0]-zz[0])-.5/a*(zz[1]**2-var[1]-zz[1])
            right = np.prod(z-mj)-.5*a*q[0]-.5/a*q[1]
            identity_errors.append(float(abs(left-right)))
    assert max(identity_errors)<1e-12

    # Same null variance under a non-Gamma two-point law, E tau=1, Var tau=.5.
    two_point = np.zeros_like(p)
    for tau in [1-np.sqrt(.5), 1+np.sqrt(.5)]:
        two_point += .5*np.outer(poisson.pmf(np.arange(k),b+l1*tau),
                                poisson.pmf(np.arange(k),b+l2*tau))
    two_point_variance = float(np.sum(two_point*psi**2))
    assert abs(two_point_variance-formula)<1e-10

    # Cross-check against the existing independent implementation.
    rng = np.random.default_rng(814003)
    cfg = {**REGIMES[0], "mixing":"gamma", "n":400, "eta":.3}
    data = simulate_batch(rng,cfg,8)
    diagnostics = batch_diagnostic(data)
    errors = []
    for i, sample in enumerate(data):
        existing = moment_diagnostic(sample)["pairs"][0]
        assert existing["valid"] == bool(diagnostics["valid_sandwich"][i])
        if existing["valid"]:
            errors += [abs(existing["D"]-diagnostics["D"][i]),
                       abs(existing["se"]-diagnostics["se_sandwich"][i])]
    assert max(errors)<1e-12
    return {
        "passed":True,"pmf_mass":float(p.sum()),"IF_mean":float(np.sum(p*psi)),
        "null_variance_pmf":exact,"null_variance_formula":formula,
        "IF_contamination_derivative":float(derivative),"IF_at_contamination":direct_if,
        "conditional_identity_max_error":max(identity_errors),
        "two_point_null_variance":two_point_variance,
        "existing_diagnostic_max_error":float(max(errors)),
        "scope":"deterministic algebra/implementation checks; not empirical test calibration",
    }


def wilson(count, n):
    z = norm.ppf(.975)
    p = count/n
    den = 1+z*z/n
    center = (p+z*z/(2*n))/den
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    # At p=0 or 1, floating point roundoff must not put the CI inside p.
    return float(max(0., min(p, center-half))), float(min(1., max(p, center+half)))


