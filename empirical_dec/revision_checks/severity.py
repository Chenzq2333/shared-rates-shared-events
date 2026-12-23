"""Retrospective severity checks, conditional on the existing 2023 crash fit.

From the project root run python3 empirical_dec/revision_checks/severity.py.
The archived score comparisons preceded this analysis. No year is a fresh
validation set for these additional fits. Means and shapes use only the
structural likelihood in the 348 training roads. We then integrate a separate
fallback weight for each fit, holding both components fixed.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import digamma
from scipy.stats import nbinom, poisson

HERE = Path(__file__).resolve().parent
EMP = HERE.parent
sys.path.insert(0, str(EMP.parent))
from empirical_dec.robust_recording.evaluate_mixture import profile, posterior, mixture
from empirical_dec.exposure.exposure_analysis import ExposureJoint, ExposureMarginal, design


def panels():
    """Read the original split and use the class and covariates of each year."""
    split = pd.read_csv(EMP / 'data_2023_with_split.csv')
    raw = pd.read_csv(EMP / 'raw/accidentalidad_carretaras.csv', sep=';')
    assert len(split) == split.NOMBRE.nunique() == 498
    frame = raw[raw['AÑO'].between(2019, 2023)].merge(
        split[['NOMBRE', 'split']], on='NOMBRE', how='inner', validate='many_to_one')
    train = frame[(frame['AÑO'] == 2023) & (frame.split == 'train')].copy()
    test = frame[frame.split == 'test'].copy()
    assert not set(train.NOMBRE).intersection(test.NOMBRE)
    assert len(train) == 348 and not test.duplicated(['AÑO', 'NOMBRE']).any()
    assert test.groupby('AÑO').size().to_dict() == {
        2023: 150, 2022: 150, 2021: 150, 2020: 149, 2019: 149}
    for df in [train, test]:
        df['extra'] = df.HERIDOS + df.MUERTOS - df.ACV
        assert df['T.RED'].isin(['B', 'CL', 'CP']).all()
        counts = df[['ACV', 'HERIDOS', 'MUERTOS']].to_numpy()
        assert (np.isfinite(counts) & (counts >= 0) & (counts == np.floor(counts))).all()
    assert (train.extra >= 0).all() and (train.loc[train.ACV == 0, 'extra'] == 0).all()
    assert (train.extra.sum(), train.ACV.sum()) == (216, 485)
    return train, test


def crash_and_fallback(train, rows):
    cfg = json.loads((EMP / 'exposure/results/overlapping_victims_fixed.json').read_text())
    params = cfg['marginal_fit']
    _, z, _ = design(train, rows, True)
    exposure = (rows['LONG.'] * rows.IMD).to_numpy() / cfg['exposure_reference_training_mean_length_ADT']
    obs = np.column_stack((rows.ACV, rows.ACV + rows.extra)).astype(int)
    args = params['b'], np.array(params['beta']), params['alpha']
    rows['crash_logp'] = ExposureMarginal(obs, z, exposure).evaluate(*args)[:, 0]
    rows['full_logp'] = ExposureJoint(obs, z, exposure).evaluate(*args, rho=1)


def extras_logp(c, e, theta, k):
    """The extra count is zero with probability one for c=0 in the strict law."""
    if k is None:
        return poisson.logpmf(e, c * theta)
    lp = np.where(e == 0, 0., -np.inf)
    pos = c > 0
    lp[pos] = nbinom.logpmf(e[pos], c[pos] * k, k / (k + theta[pos]))
    return lp


def profile_shape(rows, theta):
    """For each mean group, the MLE sum(e)/sum(c) holds at every common k."""
    pos = (rows.ACV > 0).to_numpy()
    c = rows.ACV.to_numpy()[pos]
    e = rows.extra.to_numpy()[pos]
    m = theta[pos]

    def score(log_k):
        k = np.exp(log_k)
        terms = c * (digamma(e + c*k) - digamma(c*k) - np.log1p(m/k))
        return k * (terms + (c*m - e)/(k+m)).sum()

    def ll(log_k):
        return extras_logp(c, e, m, np.exp(log_k)).sum()

    grid = np.linspace(-8, 8, 161)
    signs = np.sign([score(x) for x in grid])
    assert np.sum(np.diff(signs) != 0) == 1 and signs[0] > 0 > signs[-1]
    root = brentq(score, grid[0], grid[-1], xtol=1e-12)
    opt = minimize_scalar(lambda x: -ll(x), bounds=(-6, 6), method='bounded',
                          options={'xatol': 1e-10})
    assert opt.success and abs(root - opt.x) < 1e-5 and abs(score(root)) < 1e-8
    ll_pois = extras_logp(c, e, m, None).sum()
    assert ll(root) >= max(ll(0), ll_pois)
    return float(np.exp(root)), dict(log_shape_score=float(score(root)),
        check_abs_log_shape_difference=float(abs(root - opt.x)),
        training_log_gain_over_geometric=float(ll(root)-ll(0)),
        training_log_gain_over_poisson=float(ll(root)-ll_pois))


def mean_by_group(rows, means):
    if 'all' in means:
        return np.full(len(rows), means['all'])
    return rows['T.RED'].map(means).to_numpy(dtype=float)


def fit(train, test):
    grouped = train.groupby('T.RED')[['extra', 'ACV']].sum()
    means = {'pooled': {'all': float(train.extra.sum()/train.ACV.sum())},
             'class': (grouped.extra / grouped.ACV).to_dict()}
    fits = {}
    for grouping, rates in means.items():
        shape, check = profile_shape(train, mean_by_group(train, rates))
        for family, k in [('poisson', None), ('geometric', 1.), ('nb', shape)]:
            name = family + '_' + grouping
            for rows in [train, test]:
                lp = extras_logp(rows.ACV.to_numpy(), rows.extra.to_numpy(),
                                 mean_by_group(rows, rates), k)
                rows['strict_logp'] = rows.crash_logp + lp
            slopes, coefs, _ = profile(train, 'strict')
            post = posterior(1, 99, slopes, coefs)
            so = train[train.NOMBRE == 'SO-920'].iloc[0]
            fits[name] = dict(theta=rates, kappa=k, fallback_weight=float(post['mean']),
                weight_check=float(post['quadrature_mean_abs_difference']),
                so920_ratio=float(np.exp(so.full_logp - so.strict_logp)))
            if family == 'nb':
                fits[name]['fit_check'] = check
            test[name] = mixture(test, 'strict', post['mean'])
            assert np.isfinite(test[name]).all()
    return fits


def verify(test, fits):
    """Recover archived Poisson and geometric mixture results for all years."""
    reference = json.loads((EMP / 'mark_sensitivity/summary.json').read_text())
    old = pd.read_csv(EMP / 'robust_recording/predictions.csv')
    hist = pd.read_csv(EMP / 'transfer_2019/road_scores.csv')
    keys = ['year', 'road']
    df = test.rename(columns={'AÑO': 'year', 'NOMBRE': 'road'}).set_index(keys)
    old = old.set_index(keys)
    hist = hist.set_index(keys)
    np.testing.assert_allclose(df.loc[old.index, 'poisson_pooled'], old.robust_logp, atol=1e-9, rtol=0)
    for family in ['geometric', 'poisson']:
        name = family + '_pooled'
        w = reference['training'][family]['posterior_mean']
        np.testing.assert_allclose(fits[name]['fallback_weight'], w, atol=1e-10, rtol=0)
        for year, group in reference['years'].items():
            mean = group['mean_logp'][family + '_mixture']
            np.testing.assert_allclose(df.loc[int(year), name].mean(), mean, atol=1e-9, rtol=0)
        np.testing.assert_allclose(df.loc[hist.index, name], hist[family + '_logp'], atol=1e-9, rtol=0)
    full = pd.concat([old.full_logp, hist.full_logp])
    np.testing.assert_allclose(df.loc[full.index, 'full_logp'], full, atol=1e-9, rtol=0)


def summarize(test, fits):
    rows = []
    for year, df in test.groupby('AÑO', sort=True):
        for name in fits:
            info = dict(year=int(year), roads=len(df), model=name, score=df[name].mean())
            for ref, col in [('full', 'full_logp'), ('poisson', 'poisson_pooled'),
                             ('geometric', 'geometric_pooled'), ('nb', 'nb_pooled')]:
                diff = df[name] - df[col]
                info['vs_' + ref] = diff.mean()
                info['se_' + ref] = diff.std(ddof=1) / np.sqrt(len(diff))
            rows.append(info)
    return pd.DataFrame(rows)


def main():
    train, test = panels()
    crash_and_fallback(train, train)
    crash_and_fallback(train, test)
    fits = fit(train, test)
    verify(test, fits)
    report = dict(status='Retrospective sensitivity analysis of previously inspected panels',
                  training_year=2023, n_train=len(train), fitted_models=fits)
    (HERE / 'severity_fits.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    summarize(test, fits).to_csv(HERE / 'severity_scores.csv', index=False, float_format='%.12g')


if __name__ == '__main__':
    main()

