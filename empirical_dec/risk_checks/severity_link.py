"""Does the average number of extra casualties vary with crash frequency?

Run python3 -B empirical_dec/risk_checks/severity_link.py from the project root.
This is an exploratory analysis of a previously inspected split. All diagnostic
replicates condition on the observed crash counts, covariates, and training
estimates. The regression predicts severity given C. It cannot predict C itself.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.optimize import root
from scipy.special import logsumexp
from scipy.stats import nbinom, poisson

HERE = Path(__file__).resolve().parent
EMP = HERE.parent
SEED = 670121
REPLICATES = 40000


def risk_scores(frame):
    """Compute E(tau|C,z) by allocating C between baseline and factor."""
    cfg = json.loads((EMP / 'exposure/results/overlapping_victims_fixed.json').read_text())
    fit = cfg['marginal_fit']
    alpha = fit['alpha']
    features = frame[['LONG.', 'IMD']].to_numpy()
    tr = frame.split == 'train'
    center = cfg['design']['log_covariate_training_center']
    reference = cfg['exposure_reference_training_mean_length_ADT']
    np.testing.assert_allclose(np.log(features[tr]).mean(axis=0), center, atol=1e-10)
    np.testing.assert_allclose(features[tr].prod(axis=1).mean(), reference, atol=1e-9)
    b = fit['b'] * features.prod(axis=1) / reference
    z = np.column_stack([np.ones(len(frame)), np.log(features) - center,
                         frame['T.RED'] == 'CP', frame['T.RED'] == 'CL'])
    lam = np.exp(z @ np.array(fit['beta'])[:, 0])
    c = frame.ACV.to_numpy(dtype=int)
    pearson = (c - b - lam) / np.sqrt(b + lam + lam**2/alpha)

    # Given C=c, the factor-driven count Y can range from 0 to c.
    # Conditional on Y=y the latent risk has shape alpha+y and rate alpha+lam.
    y = np.arange(c.max()+2)[:, None]
    log_y = nbinom.logpmf(y, alpha, alpha/(alpha+lam))
    terms = log_y + poisson.logpmf(c-y, b)
    log_c = logsumexp(terms, axis=0)
    weights = np.exp(terms - log_c)
    np.testing.assert_allclose(weights.sum(axis=0), 1., atol=1e-12)
    risk = (alpha + (weights*y).sum(axis=0)) / (alpha+lam)
    # Independent check from the adjacent probabilities of a mixed Poisson.
    log_next = logsumexp(log_y + poisson.logpmf(c+1-y, b), axis=0)
    np.testing.assert_allclose(b + lam*risk, (c+1)*np.exp(log_next-log_c),
                               rtol=1e-11, atol=1e-11)
    return np.column_stack([pearson, risk])


def correlations(values, scores):
    """Pearson correlations for one or more vectors of road averages."""
    x = values - values.mean(axis=1, keepdims=True)
    y = scores - scores.mean(axis=0)
    norms = np.linalg.norm(x, axis=1, keepdims=True) * np.linalg.norm(y, axis=0)
    assert np.all(norms > 0)
    return (x @ y) / norms


def check(c, extra, scores, families, rng):
    """All positive roads have equal weight, with their own observed denominator."""
    observed = correlations((extra/c)[None, :], scores)[0]
    np.testing.assert_allclose(observed, np.corrcoef(np.column_stack([extra/c, scores]).T)[0, 1:])
    intervals = {}
    for family, (mean, k) in families.items():
        size = (1000, len(c))
        draws = []
        for _ in range(REPLICATES//size[0]):
            if k is None:
                x = rng.poisson(c*mean, size=size)
            else:
                x = rng.negative_binomial(c*k, k/(k+mean), size=size)
            draws.append(correlations(x/c, scores))
        simulated = np.concatenate(draws)
        assert simulated.shape == (REPLICATES, 2)
        intervals[family] = np.quantile(simulated, [.025, .975], axis=0).T.tolist()
    return dict(roads=len(c), crashes=int(c.sum()), extras=int(extra.sum()),
                observed=observed.tolist(), conditional_95_intervals=intervals)


def slope_fit(c, extra, risk, train, mean, k):
    """One additional slope at fixed shape. Center with training positives only."""
    center = np.log(risk[train]).mean()
    z = np.column_stack([np.ones(len(c)), np.log(risk)-center])

    def score(beta):
        m = np.exp(z[train] @ beta)
        residual = extra[train] - c[train]*m
        if k is not None:
            residual *= k/(k+m)
        return z[train].T @ residual

    def logp(m):
        if k is None:
            return poisson.logpmf(extra, c*m)
        return nbinom.logpmf(extra, c*k, k/(k+m))

    # With k fixed the log likelihood is strictly concave in both coefficients.
    initial = np.array([np.log(mean), 0.])
    assert abs(score(initial)[0]) < 1e-8
    est = root(score, initial, tol=1e-11)
    assert est.success and np.linalg.norm(score(est.x)) < 1e-8
    delta = logp(np.exp(z @ est.x)) - logp(mean)
    assert np.isfinite(delta).all() and delta[train].sum() >= -1e-8
    d = delta[~train]
    return dict(training_log_risk_center=float(center), intercept=float(est.x[0]),
                slope=float(est.x[1]), mean_ratio_at_doubled_risk=float(2**est.x[1]),
                training_loglik_gain=float(delta[train].sum()),
                test_per_positive_road=float(d.mean()),
                paired_se=float(d.std(ddof=1)/np.sqrt(len(d))))


def main():
    r = pd.read_csv(EMP / 'data_2023_with_split.csv')
    assert len(r) == r.NOMBRE.nunique() == 498 and r['AÑO'].eq(2023).all()
    assert r.split.value_counts().to_dict() == {'train': 348, 'test': 150}
    assert (r.casualties == r.HERIDOS + r.MUERTOS).all()
    assert (r.casualties >= r.ACV).all() and (r.loc[r.ACV == 0, 'casualties'] == 0).all()
    positive = r.ACV.to_numpy() > 0
    x = risk_scores(r)[positive]
    data = r.loc[positive]
    train = data.split.to_numpy() == 'train'
    assert (train.sum(), (~train).sum()) == (163, 76)
    c = data.ACV.to_numpy(dtype=int)
    extra = data.casualties.to_numpy(dtype=int) - c
    source = json.loads((EMP / 'revision_checks/severity_fits.json').read_text())
    assert source['training_year'] == 2023 and source['n_train'] == 348
    fits = source['fitted_models']
    families = {}
    for name in ['poisson', 'geometric', 'nb']:
        model = fits[name+'_pooled']
        m = model['theta']['all']
        assert abs(m - extra[train].sum()/c[train].sum()) < 1e-12
        families[name] = (m, model['kappa'])

    rng = np.random.default_rng(SEED)
    out = dict(year=2023, seed=SEED, replicates_per_split_and_law=REPLICATES,
               interpretation='Exploratory checks at fixed C and fitted parameters, without fallback.',
               column_order=['Pearson crash residual', 'posterior mean of risk given C and covariates'],
               parameters_mean_and_shape=families,
               train=check(c[train], extra[train], x[train], families, rng),
               test=check(c[~train], extra[~train], x[~train], families, rng),
               conditional_log_score_gains={name: slope_fit(c, extra, x[:, 1], train, *params)
                                           for name, params in families.items()})
    (HERE / 'severity_link_results.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
