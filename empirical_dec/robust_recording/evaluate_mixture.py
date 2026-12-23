"""Evaluate frozen road forecasts with one Bayesian mixing weight."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import betainc, betaln, logsumexp, roots_jacobi

HERE = Path(__file__).resolve().parent
EMP = HERE.parent
sys.path.insert(0, str(EMP / 'recording_rule'))
from evaluate import score, verify_records

PRIORS = {'primary': (1, 99), 'uniform': (1, 1), 'arcsine': (0.5, 0.5)}
YEARS = (2023, 2022, 2021, 2020)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def profile(rows, core):
    """The training observations here all have positive density under both laws."""
    log_ratio = (rows.full_logp - rows[core + '_logp']).to_numpy()
    slopes = np.expm1(log_ratio)

    def derivative(weight):
        return np.sum(slopes / (1 + weight * slopes))

    d0, d1 = derivative(0), derivative(1)
    if d0 <= 0:
        mle = 0.0
    elif d1 >= 0:
        mle = 1.0
    else:
        mle = brentq(derivative, 0, 1, xtol=1e-14)
    # For each k, sum the likelihood ratios over all subsets of size k.
    # Combined with the Beta integral, these give nonnegative posterior weights.
    log_coefs = np.array([0.0])
    for value in log_ratio:
        log_coefs = np.logaddexp(np.r_[log_coefs, -np.inf],
                                 np.r_[-np.inf, log_coefs + value])
    out = dict(score_at_zero=d0, score_at_one=d1, mle=mle,
               log_likelihood_gain_mle_over_core=np.log1p(mle * slopes).sum(),
               n_full_more_likely=int((slopes > 0).sum()))
    return slopes, log_coefs, out


def quadrature_distribution(a, b, slopes, extra_degree=1):
    # The likelihood and its first moment have degrees n and n+1. Gaussian
    # quadrature against the Beta prior is exact for both in exact arithmetic.
    n_nodes = (len(slopes) + extra_degree) // 2 + 3
    nodes, weights = roots_jacobi(n_nodes, b - 1, a - 1)
    x = (nodes + 1) / 2
    log_mass = np.log(weights) + np.log1p(x[:, None] * slopes).sum(axis=1)
    return x, np.exp(log_mass - logsumexp(log_mass))


def posterior(a, b, slopes, log_coefs):
    n = len(slopes)
    k = np.arange(n + 1)
    aa, bb = a + k, b + n - k
    lp = log_coefs + betaln(aa, bb)
    posterior_weights = np.exp(lp - logsumexp(lp))
    mean = np.dot(posterior_weights, aa / (a + b + n))

    def quantile(p):
        return brentq(lambda x: posterior_weights @ betainc(aa, bb, x) - p,
                      0, 1, xtol=5e-15)

    x, law = quadrature_distribution(a, b, slopes)
    check = law @ x
    np.testing.assert_allclose(mean, check, atol=1e-10, rtol=0)
    return dict(a=a, b=b, mean=mean, median=quantile(0.5),
                lower95=quantile(0.025), upper95=quantile(0.975),
                quadrature_mean_abs_difference=abs(check - mean))


def mixture(rows, core, weight):
    if weight == 0:
        return rows[core + '_logp'].to_numpy()
    if weight == 1:
        return rows.full_logp.to_numpy()
    return np.logaddexp(np.log1p(-weight) + rows[core + '_logp'].to_numpy(),
                        np.log(weight) + rows.full_logp.to_numpy())


def attach_mixture(rows, name, core, weight):
    rows[name + '_logp'] = mixture(rows, core, weight)
    rows[name + '_impossible'] = weight * rows.full_impossible
    rows[name + '_p00'] = (1 - weight) * rows[core + '_p00'] + weight * rows.full_p00
    rows[name + '_responsibility'] = weight * np.exp(rows.full_logp - rows[name + '_logp'])
    if weight:
        np.testing.assert_allclose(rows.loc[~rows.valid_record, name + '_responsibility'], 1,
                                   atol=1e-12, rtol=0)
        rows.loc[~rows.valid_record, name + '_responsibility'] = 1.0
        assert rows[name + '_responsibility'].between(0, 1).all()


def summary(rows, name):
    lp = rows[name + '_logp']
    gain = lp - rows.full_logp
    finite = np.isfinite(lp).all()
    return dict(year=int(rows.year.iloc[0]), n=len(rows), invalid=int((~rows.valid_record).sum()),
                model=name, mean_logp=lp.mean(), gain_vs_full=gain.mean(),
                paired_se_vs_full=gain.sem() if finite else np.nan,
                mean_violation_mass=rows[name + '_impossible'].mean(),
                joint_zero_brier=((rows[name + '_p00'] - rows.observed_zero) ** 2).mean())


def flagged_cases(rows, name):
    responsibility = rows[name + '_responsibility']
    valid = rows.valid_record
    largest = rows.loc[responsibility[valid].idxmax()]
    return dict(valid_over_half=int((valid & (responsibility >= 0.5)).sum()),
                max_valid_responsibility=largest[name + '_responsibility'],
                max_valid_road=largest.road,
                max_valid_pair=[int(largest.crashes), int(largest.casualties)],
                median_valid_responsibility=responsibility[valid].median())


def main():
    raw = EMP / 'raw/accidentalidad_carretaras.csv'
    split_file = EMP / 'data_2023_with_split.csv'
    archived = EMP / 'recording_rule'
    fit_file = EMP / 'exposure/results/overlapping_victims_fixed.json'
    reference = json.loads((archived / 'summary.json').read_text())
    assert sha256(raw) == reference['source_sha256']
    assert sha256(fit_file) == reference['fit_sha256']
    data = pd.read_csv(raw, sep=';')
    split = pd.read_csv(split_file)
    assert split.NOMBRE.is_unique
    train_ids = set(split.loc[split.split == 'train', 'NOMBRE'])
    test_ids = set(split.loc[split.split == 'test', 'NOMBRE'])
    assert train_ids.isdisjoint(test_ids) and (len(train_ids), len(test_ids)) == (348, 150)
    fit = json.loads(fit_file.read_text())
    assert fit['n_train'] == 348 and fit['sharing_fit']['rho'] == 1
    train = data[(data['AÑO'] == 2023) & data.NOMBRE.isin(train_ids)]
    assert set(train.NOMBRE) == train_ids
    verify_records(train)
    extra = train.MUERTOS + train.HERIDOS - train.ACV
    theta = extra.sum() / train.ACV.sum()
    np.testing.assert_allclose(theta, reference['theta'], atol=1e-15, rtol=0)
    train_rows = score(train, train, fit, theta)
    assert train_rows.valid_record.all()
    details = dict(raw_sha256=sha256(raw), fit_sha256=sha256(fit_file), split_sha256=sha256(split_file),
                   training_roads=len(train), training_violations=0, mark_rate=theta,
                   training={}, panels={})
    for core in ('marked', 'conditioned'):
        slopes, coefs, fit_weight = profile(train_rows, core)
        fit_weight['posteriors'] = {prior: posterior(a, b, slopes, coefs)
                                    for prior, (a, b) in PRIORS.items()}
        details['training'][core] = fit_weight
    marked = details['training']['marked']
    weight = marked['posteriors']['primary']['mean']
    train_rows['full_to_marked_ratio'] = np.exp(train_rows.full_logp - train_rows.marked_logp)
    # Existing training rows informed the posterior. For their own allocations,
    # average P(Z_i=1 | eps,x_i) over that posterior. A new record uses the
    # ratio of posterior-predictive component masses in attach_mixture instead.
    slopes = train_rows.full_to_marked_ratio.to_numpy() - 1
    x, law = quadrature_distribution(*PRIORS['primary'], slopes)
    conditional = x[:, None] * (slopes + 1) / (1 + x[:, None] * slopes)
    train_rows['robust_responsibility'] = law @ conditional
    np.testing.assert_allclose((PRIORS['primary'][0] + train_rows.robust_responsibility.sum()) /
                               (sum(PRIORS['primary']) + len(train_rows)), weight, atol=1e-12, rtol=0)
    marked['training_responsibilities'] = flagged_cases(train_rows, 'robust')
    train_rows[['road', 'crashes', 'casualties', 'marked_logp', 'full_logp',
                'full_to_marked_ratio', 'robust_responsibility']].to_csv(HERE / 'training.csv', index=False)

    previous = pd.read_csv(archived / 'predictions.csv')
    previous = previous[previous.original_test_id].set_index(['year', 'road'])
    mixtures = {
        'robust': ('marked', weight),
        'robust_uniform': ('marked', marked['posteriors']['uniform']['mean']),
        'robust_arcsine': ('marked', marked['posteriors']['arcsine']['mean']),
        'mixture_mle': ('marked', marked['mle']),
        'conditioned_mixture': ('conditioned', details['training']['conditioned']['posteriors']['primary']['mean']),
        'conditioned_same_weight': ('conditioned', weight)
    }
    summaries, all_rows = [], []
    for year in YEARS:
        roads = data[(data['AÑO'] == year) & data.NOMBRE.isin(test_ids)]
        if not len(roads):
            details['panels'][str(year)] = {'n': 0, 'missing_ids': sorted(test_ids)}
            continue
        verify_records(roads)
        rows = score(train, roads, fit, theta)
        if year in previous.index.get_level_values('year'):
            old = previous.loc[year].loc[rows.road]
            for core in ('marked', 'full', 'conditioned', 'zero'):
                for metric in ('logp', 'impossible', 'p00'):
                    np.testing.assert_allclose(rows[core + '_' + metric], old[core + '_' + metric],
                                               atol=1e-10, rtol=0)
        for name, (core, eps) in mixtures.items():
            attach_mixture(rows, name, core, eps)
        for label in ('zero', 'full', 'conditioned', 'marked', *mixtures):
            summaries.append(summary(rows, label))
        same = rows.robust_logp - rows.conditioned_same_weight_logp
        separate = rows.robust_logp - rows.conditioned_mixture_logp
        gain = rows.robust_logp - rows.marked_logp
        valid = rows.valid_record
        observed = rows.crashes.to_numpy()
        excess = (rows.casualties - rows.crashes).to_numpy()
        meta = dict(n=len(rows), missing_ids=sorted(test_ids - set(rows.road)),
                    crash_total=int(observed.sum()), casualties=int(rows.casualties.sum()),
                    observed_joint_zero=rows.observed_zero.mean(), observed_invalid=int((~valid).sum()),
                    excess_per_crash_observed=excess.sum() / observed.sum(),
                    robust_vs_same_weight_conditioned=same.mean(), same_weight_paired_se=same.sem(),
                    robust_vs_fitted_weight_conditioned=separate.mean(), fitted_weight_paired_se=separate.sem(),
                    robust_vs_hard_valid_roads=gain[valid].mean(),
                    robust_vs_hard_valid_roads_se=gain[valid].sem(),
                    robust_vs_full_valid_roads=(rows.robust_logp - rows.full_logp)[valid].mean(),
                    audit=flagged_cases(rows, 'robust'))
        # One global weight is shared by all roads in a replicated panel.
        # Integrate the all-valid event conditional on that common weight.
        # The joint integrand has degree n_train+n_panel, so use enough nodes.
        eps, posterior_mass = quadrature_distribution(*PRIORS['primary'], slopes, extra_degree=len(rows))
        support_mass = rows.full_impossible.to_numpy()
        prob_any = -np.expm1(np.log1p(-eps[:, None] * support_mass).sum(axis=1))
        meta['replicated_panel_expected_violations'] = weight * support_mass.sum()
        meta['replicated_panel_probability_any_violation'] = posterior_mass @ prob_any
        meta['incompatible_records'] = rows.loc[~valid, [
            'road', 'crashes', 'casualties', 'full_logp', 'robust_logp',
            'robust_responsibility']].to_dict('records')
        details['panels'][str(year)] = meta
        all_rows.append(rows)
    pd.concat(all_rows, ignore_index=True).to_csv(HERE / 'predictions.csv', index=False)
    pd.DataFrame(summaries).to_csv(HERE / 'scores.csv', index=False)
    (HERE / 'summary.json').write_text(json.dumps(details, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
