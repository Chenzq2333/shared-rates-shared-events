"""Predict the number of double zeros on the 2023 test roads, conditional on fixed fits."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def summarize(model, p, observed, expected_violations):
    # With independent roads, each indicator adds either zero or one to the count.
    assert p.between(0, 1).all()
    mass = np.array([1.0])
    for prob in p:
        mass = np.convolve(mass, [1 - prob, prob])
    count = np.arange(len(mass))
    np.testing.assert_allclose([mass.sum(), mass @ count], [1, p.sum()], rtol=1e-12)
    lower, upper = np.searchsorted(mass.cumsum(), [0.025, 0.975])
    return dict(model=model, roads=len(p), observed_zeros=observed, expected_zeros=p.sum(),
                q025=lower, q975=upper, expected_violations=expected_violations)


def main():
    predictions = pd.read_csv(HERE.parent / 'robust_recording' / 'predictions.csv')
    data = predictions.query('year == 2023').set_index('road', verify_integrity=True).sort_index()
    scores = pd.read_csv(HERE / 'roads.csv').query("pair == 'overlapping_victims'")
    assert len(data) == 150 and data.index.notna().all()

    def matched(model):
        fit = scores[scores.model == model].set_index('road', verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(data.index, fit.index)
        np.testing.assert_array_equal(data[['crashes', 'casualties']], fit[['x1', 'x2']])
        return fit

    refit = matched('jointly_fitted_zero').p_joint_zero
    full = matched('anchored_full')
    np.testing.assert_allclose(full.p_joint_zero, data.full_p00, atol=1e-12)
    np.testing.assert_allclose(full.p1_zero, data.marked_p00, atol=1e-12)

    zeros = (data.crashes == 0) & (data.casualties == 0)
    np.testing.assert_array_equal(zeros, data.observed_zero)
    assert (zeros | ((data.crashes >= 1) & (data.casualties >= data.crashes))).all()
    # Preserving the crash margin moves all mass at C=0<V to the double zero.
    np.testing.assert_allclose(data.marked_p00 - data.full_p00,
                               data.full_zero_crashes_positive_casualties, atol=1e-12)
    # The refitted null has a separate fit. The archived violation masses refer
    # only to the fixed-margin full-sharing model and its two revisions.
    rows = [summarize('jointly_fitted_zero', refit, zeros.sum(), None)]
    for name in ('full', 'conditioned', 'marked'):
        rows.append(summarize(name, data[name + '_p00'], zeros.sum(),
                              data[name + '_impossible'].sum()))
    pd.DataFrame(rows).to_csv(HERE / 'double_zero_check.csv', index=False, float_format='%.10f')


if __name__ == '__main__':
    main()
