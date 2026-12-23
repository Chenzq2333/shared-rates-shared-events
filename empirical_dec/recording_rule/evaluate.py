"""Score frozen 2023 road models against the definition of a casualty crash."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.integrate import quad_vec
from scipy.special import gammaln
from scipy.stats import gamma, poisson, skellam

HERE = Path(__file__).resolve().parent
EMP = HERE.parent
sys.path.insert(0, str(EMP / 'exposure'))
from exposure_analysis import ExposureJoint, ExposureMarginal, design

YEARS = (2023, 2022, 2021)
MODELS = ('zero', 'full', 'conditioned', 'marked')
PAIRS = (('full', 'zero'), ('conditioned', 'full'), ('marked', 'full'), ('marked', 'conditioned'))


def verify_records(roads):
    counts = roads[['ACV', 'ASV', 'MUERTOS', 'HERIDOS']].to_numpy()
    assert roads.NOMBRE.is_unique and (counts >= 0).all()
    np.testing.assert_array_equal(counts, counts.astype(int))
    assert (roads[['LONG.', 'IMD']] > 0).all().all()
    assert set(roads['T.RED']).issubset({'B', 'CL', 'CP'})
    scale = 1e8 / (365 * roads['LONG.'] * roads.IMD)
    np.testing.assert_allclose(roads.IP, scale * roads.ACV, atol=1e-9, rtol=0)
    np.testing.assert_allclose(roads.IAT, scale * (roads.ACV + roads.ASV), atol=1e-9, rtol=0)


def reversals(private_rates, baseline, alpha):
    """Integrate P(V-C<0 | tau) for zero and full sharing over Gamma activity."""
    # With W=alpha*tau and u=W**alpha, the Gamma density becomes smooth
    # at u=0 even when alpha<1. A common baseline count cancels in V-C.
    upper = gamma.isf(1e-13, alpha) ** alpha
    def integrand(u):
        w = u ** (1 / alpha)
        lc, lv = private_rates.T * (w / alpha)
        conditional = np.array([skellam.cdf(-1, lv + baseline, lc + baseline),
                                skellam.cdf(-1, lv, lc)])
        return conditional * np.exp(-w - gammaln(alpha + 1))
    probabilities, error = quad_vec(integrand, 0, upper, epsabs=1e-10, epsrel=1e-10, norm='max')
    assert error < 1e-9
    return probabilities


def score(train, roads, fit, theta):
    x = np.column_stack([roads.ACV, roads.MUERTOS + roads.HERIDOS]).astype(int)
    _, z, covariates = design(train, roads, True)
    np.testing.assert_allclose(covariates['log_covariate_training_center'],
                               fit['design']['log_covariate_training_center'])
    reference = (train['LONG.'] * train.IMD).mean()
    np.testing.assert_allclose(reference, fit['exposure_reference_training_mean_length_ADT'])
    exposure = (roads['LONG.'] * roads.IMD).to_numpy() / reference
    fitted = fit['marginal_fit']
    b, alpha, beta = fitted['b'], fitted['alpha'], np.array(fitted['beta'])
    baseline = b * exposure
    rates = np.exp(z @ beta)
    cc_logp = ExposureMarginal(x, z, exposure).evaluate(b, beta, alpha)[:, 0]
    # The two joint laws have exactly the same crash marginal.
    crash_zero = np.exp(-baseline - alpha * np.log1p(rates[:, 0] / alpha))
    log_joint = ExposureJoint(x, z, exposure)
    reversed_prob = reversals(rates, baseline, alpha)
    rows = pd.DataFrame(dict(year=roads['AÑO'].to_numpy(), road=roads.NOMBRE.to_numpy(),
                             crashes=x[:, 0], casualties=x[:, 1],
                             observed_zero=np.all(x == 0, axis=1)))
    valid = (x[:, 1] >= x[:, 0]) & ((x[:, 0] == 0) == (x[:, 1] == 0))
    rows['valid_record'] = valid
    for i, name in enumerate(('zero', 'full')):
        rows[name + '_logp'] = log_joint.evaluate(b, beta, alpha, rho=float(i))
        p00 = np.exp((i - 2) * baseline - alpha * np.log1p(rates.sum(axis=1) / alpha))
        rows[name + '_p00'] = p00
        rows[name + '_reversal'] = reversed_prob[i]
        rows[name + '_zero_crashes_positive_casualties'] = crash_zero - p00
        rows[name + '_impossible'] = reversed_prob[i] + crash_zero - p00
    illegal = rows['full_impossible']
    assert ((illegal >= 0) & (illegal < 1)).all()
    rows['conditioned_logp'] = np.where(valid, rows['full_logp'] - np.log1p(-illegal), -np.inf)
    rows['conditioned_p00'] = rows['full_p00'] / (1 - illegal)
    rows['marked_logp'] = cc_logp + poisson.logpmf(x[:, 1] - x[:, 0], x[:, 0] * theta)
    rows['marked_p00'] = crash_zero
    for name in ('marked', 'conditioned'):
        rows[name + '_impossible'] = 0.0
    for name in MODELS:
        expected_finite = valid if name in ('conditioned', 'marked') else np.ones(len(rows), dtype=bool)
        np.testing.assert_array_equal(np.isfinite(rows[name + '_logp']), expected_finite)
        assert rows[name + '_p00'].between(0, 1).all()
        rows[name + '_brier'] = (rows[name + '_p00'] - rows.observed_zero) ** 2
    return rows


def summarize(rows):
    models = {}
    for name in MODELS:
        models[name] = {metric: rows[name + '_' + metric].mean()
                        for metric in ('p00', 'impossible', 'brier')}
        score = rows[name + '_logp']
        models[name]['logp'] = score.mean() if np.isfinite(score).all() else '-Infinity'
        if name in ('zero', 'full'):
            for event in ('reversal', 'zero_crashes_positive_casualties'):
                models[name][event] = rows[name + '_' + event].mean()
    pairs = {}
    for new, old in PAIRS:
        score_new, score_old = (rows[k + '_logp'] for k in (new, old))
        if np.isfinite(score_new).all() and np.isfinite(score_old).all():
            difference = score_new - score_old
            gain, se = difference.mean(), difference.sem()
        else:
            # Two zero probabilities for the same observed record give an
            # undefined log ratio. Preserve that fact in valid JSON.
            gain = '-Infinity' if np.isfinite(score_old).all() else None
            se = None
        loss = rows[old + '_brier'] - rows[new + '_brier']
        pairs[new + '_vs_' + old] = dict(log_gain=gain, paired_road_se=se,
                                         brier_reduction=loss.mean(), paired_brier_se=loss.sem())
    return dict(n=len(rows), observed_invalid=int((~rows.valid_record).sum()), observed_zero_fraction=rows.observed_zero.mean(),
                models=models, comparisons=pairs)


def main():
    source = EMP / 'raw/accidentalidad_carretaras.csv'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest == '859ea0f1d72565809bab0383011c6ad9720cf15a8b33fe46544e0f2bd3094ad4'
    data = pd.read_csv(source, sep=';')
    split = pd.read_csv(EMP / 'data_2023_with_split.csv')
    training_ids = set(split.loc[split.split == 'train', 'NOMBRE'])
    test_ids = set(split.loc[split.split == 'test', 'NOMBRE'])
    assert training_ids.isdisjoint(test_ids) and (len(training_ids), len(test_ids)) == (348,150)
    train = data[(data['AÑO'] == 2023) & data.NOMBRE.isin(training_ids)]
    verify_records(train)
    train_v = train.HERIDOS + train.MUERTOS
    assert (train_v >= train.ACV).all() and ((train_v == 0) == (train.ACV == 0)).all()
    fit_dir = EMP / 'exposure/results'
    fit_file = fit_dir / 'overlapping_victims_fixed.json'
    fit = json.loads(fit_file.read_text())
    assert fit['n_train'] == len(train) and fit['sharing_fit']['rho'] == 1
    n_crashes = int(train.ACV.sum())
    extra = int((train.HERIDOS + train.MUERTOS - train.ACV).sum())
    theta = extra / n_crashes
    output = dict(source_sha256=digest, fit_sha256=hashlib.sha256(fit_file.read_bytes()).hexdigest(),
                  training_crashes=n_crashes, training_extra_casualties=extra, theta=theta, samples={})
    years = []
    for year in YEARS:
        group = data.loc[data['AÑO'] == year].copy()
        if year == 2023:
            group = group.loc[group.NOMBRE.isin(test_ids)]
        verify_records(group)
        rows = score(train, group, fit, theta)
        rows['road_seen_in_training'] = rows.road.isin(training_ids)
        rows['original_test_id'] = rows.road.isin(test_ids)
        test = rows.loc[rows.original_test_id]
        # Some road identifiers may change historically. Record the actual intersection.
        output['samples'][str(year) + '_test_ids'] = summarize(test)
        output['samples'][str(year) + '_test_ids']['missing_original_ids'] = sorted(test_ids - set(test.road))
        if not test.valid_record.all():
            output['samples'][str(year) + '_test_ids_valid_only'] = summarize(test.loc[test.valid_record])
            output['samples'][str(year) + '_test_ids']['invalid_records'] = test.loc[
                ~test.valid_record, ['road','crashes','casualties']].to_dict('records')
        if year != 2023:
            output['samples'][str(year) + '_all'] = summarize(rows)
        if year == 2023:
            previous = pd.read_csv(fit_dir / 'overlapping_victims_fixed_heldout.csv').set_index('road').loc[rows.road]
            for old, new in [('MI', 'full'), ('M0', 'zero')]:
                for quantity in ('logp', 'p00'):
                    np.testing.assert_allclose(rows[new + '_' + quantity], previous[old + '_' + quantity],
                                               atol=1e-10, rtol=0)
        years.append(rows)
    pd.concat(years, ignore_index=True).to_csv(HERE / 'predictions.csv', index=False)
    (HERE / 'summary.json').write_text(json.dumps(output, allow_nan=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
