"""Predict published road-year crash and casualty counts with the frozen 2023 fit."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

EMP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EMP.parent))
from analysis.count_models import Kernel
from empirical_dec.recording_rule.evaluate import reversals

COVARIATES = ('length_km', 'adt', 'road_class')
COUNTS = ('crashes', 'casualties')


def numeric_column(column):
    if any(isinstance(value, (bool, np.bool_)) for value in column):
        raise ValueError(f'{column.name} must be numeric, not Boolean.')
    return pd.to_numeric(column, errors='raise').to_numpy(dtype=float, na_value=np.nan)


def validate_inputs(rows):
    if not isinstance(rows, pd.DataFrame) or rows.empty or not rows.columns.is_unique:
        raise ValueError('Supply a nonempty DataFrame with unique column names.')
    missing = set(COVARIATES) - set(rows)
    if missing:
        raise ValueError('Missing required columns: ' + ', '.join(sorted(missing)))
    exposure = np.column_stack([numeric_column(rows[name]) for name in COVARIATES[:2]])
    if not (np.isfinite(exposure) & (exposure > 0)).all():
        raise ValueError('Each length_km and adt must be finite and positive.')
    road_class = rows.road_class.astype('string').str.strip()
    if not road_class.isin(('B', 'CP', 'CL')).all():
        raise ValueError('Each road_class must be B, CP or CL.')
    if set(COUNTS).issubset(rows.columns):
        counts = np.column_stack([numeric_column(rows[name]) for name in COUNTS])
        if (np.isnan(counts[:, 0]) != np.isnan(counts[:, 1])).any():
            raise ValueError('Supply both counts together, or leave both blank.')
        supplied = counts[~np.isnan(counts[:, 0])]
        if not (np.isfinite(supplied) & (supplied == np.floor(supplied)) &
                (supplied >= 0) & (supplied < 2**53)).all():
            raise ValueError('Query counts must be exactly represented, nonnegative integers.')
    elif set(COUNTS).intersection(rows.columns):
        raise ValueError('A query needs both crashes and casualties columns.')
    else:
        counts = np.full((len(rows), 2), np.nan)
    return exposure, road_class, counts


def predict_roads(rows, mark='poisson'):
    """Return one prediction per input row. Optional counts are scored as a new record."""
    if mark not in ('poisson', 'geometric'):
        raise ValueError('mark must be poisson or geometric.')
    cov, road_class, counts = validate_inputs(rows)
    fit = json.loads((EMP / 'exposure/results/overlapping_victims_fixed.json').read_text())
    primary = json.loads((EMP / 'robust_recording/summary.json').read_text())
    weight = primary['training']['marked']['posteriors']['primary']['mean']
    theta = primary['mark_rate']
    if mark == 'geometric':
        sensitivity = json.loads((EMP / 'mark_sensitivity/summary.json').read_text())
        weight = sensitivity['training']['geometric']['posterior_mean']
        if not np.isclose(theta, sensitivity['mean_extra']):
            raise ValueError('The archived mark fits use different rates.')
    if fit['sharing_fit']['rho'] != 1 or fit['design']['columns'] != [
            'intercept', 'log_length_centered', 'log_adt_centered', 'class_CP', 'class_CL']:
        raise ValueError('The saved fit does not have the expected full-sharing design.')
    margin = fit['marginal_fit']
    alpha = margin['alpha']
    centered_logs = np.log(cov) - np.array(fit['design']['log_covariate_training_center'])
    classes = road_class.to_numpy(dtype=str)
    z = np.column_stack([np.ones(len(rows)), centered_logs, classes == 'CP', classes == 'CL'])
    with np.errstate(over='ignore', under='ignore'):
        rates = np.exp(z @ np.asarray(margin['beta']))
        baseline = margin['b'] * (cov[:, 0] / fit['exposure_reference_training_mean_length_ADT']) * cov[:, 1]
    if not ((np.isfinite(rates) & (rates > 0)).all() and (np.isfinite(baseline) & (baseline > 0)).all()):
        raise ValueError('These covariates exceed the numerical range of the fitted rates.')

    crash_zero = np.exp(-baseline - alpha * np.log1p(rates[:, 0] / alpha))
    full_zero = np.exp(-baseline - alpha * np.log1p(rates.sum(axis=1) / alpha))
    _, prob_casualties_less_than_crashes = reversals(rates, baseline, alpha)
    fallback_off_rule = prob_casualties_less_than_crashes + (crash_zero - full_zero)
    if not np.isfinite(fallback_off_rule).all() or not ((fallback_off_rule >= 0) & (fallback_off_rule <= 1)).all():
        raise ArithmeticError('The fitted off-rule probabilities could not be resolved.')
    passed = [key for key in ('year', 'road', *COVARIATES, *COUNTS) if key in rows]
    out = rows[passed].copy()
    out['mark'] = mark
    out['p_joint_zero'] = (1 - weight) * crash_zero + weight * full_zero
    out['p_off_rule'] = weight * fallback_off_rule
    if 'crashes' not in out:
        return out
    compatible = []
    log_probabilities = np.full(len(rows), np.nan)
    allocations = np.full(len(rows), np.nan)
    for pos, pair in enumerate(counts):
        if np.isnan(pair[0]):
            compatible.append(pd.NA)
            continue
        c, v = pair.astype(np.int64)
        valid = (c == 0 and v == 0) or (0 < c <= v)
        compatible.append(bool(valid))
        # Kernel I enumerates one shared count up to min(c,v), with the
        # residual rates mixed by the archived Gamma activity. In one
        # dimension the same kernel gives the shared crash marginal.
        f = Kernel(np.array([[c, v]]), 'I').evaluate(np.r_[baseline[pos], rates[pos]], alpha)[0]
        fallback_term = np.log(weight) + f
        lp = fallback_term
        if valid:
            crash_lp = Kernel(np.array([[c]]), 'I').evaluate([baseline[pos], rates[pos, 0]], alpha)[0]
            mark_lp = 0.0
            if c > 0:
                mark_lp = (poisson.logpmf(v - c, c * theta) if mark == 'poisson'
                           else nbinom.logpmf(v - c, c, 1 / (1 + theta)))
            lp = np.logaddexp(np.log1p(-weight) + crash_lp + mark_lp, fallback_term)
        log_probabilities[pos] = lp
        allocations[pos] = np.exp(fallback_term - lp)
    out['query_satisfies_rule'] = pd.array(compatible, dtype='boolean')
    out['query_log_probability'] = log_probabilities
    out['query_fallback_probability'] = allocations
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', nargs='?', type=argparse.FileType('r'), default=sys.stdin,
                        help='CSV input file (default: standard input). Predictions go to standard output.')
    parser.add_argument('--mark', choices=('poisson', 'geometric'), default='poisson')
    args = parser.parse_args()
    try:
        result = predict_roads(pd.read_csv(args.input), mark=args.mark)
    except (ValueError, ArithmeticError, MemoryError) as error:
        parser.exit(2, f'Cannot score input: {error}\n')
    result.to_csv(sys.stdout, index=False)


if __name__ == '__main__':
    main()
