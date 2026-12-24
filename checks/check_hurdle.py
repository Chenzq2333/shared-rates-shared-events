"""Separate the chance of extra casualties from their number when C = 1."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import geom

from check_forecasts import paired
from check_severity import check as severity_check


def check(project):
    emp = project / 'empirical_dec'
    folder = emp / 'risk_checks'
    cfg = json.loads((folder / 'joint_summary.json').read_text())['years']
    raw = pd.read_csv(emp / 'raw/accidentalidad_carretaras.csv', sep=';')
    raw = raw[(raw.NOMBRE != 'TOTAL') & (raw['AÑO'] >= 2018)].copy()
    raw['extra'] = raw.MUERTOS + raw.HERIDOS - raw.ACV

    names = ['road', 'year']
    one = pd.read_csv(folder / 'single_crash_scores.csv').set_index(names, verify_integrity=True)
    joint = pd.read_csv(folder / 'joint_scores.csv').set_index(names, verify_integrity=True)
    assert len(one) == len(joint) == 2477 and one.index.difference(joint.index).empty
    rows = []
    for year, dat in one.groupby(level='year'):
        past = raw[raw['AÑO'] < year]
        valid = past.loc[(past.ACV == 1) & (past.extra >= 0), 'extra']
        # MLE of the probability of any extras and the mean given a positive count.
        pi = (valid > 0).mean()
        positive_mean = valid[valid > 0].mean()
        assert 0 < pi < 1 and positive_mean > 1
        np.testing.assert_allclose(pi * positive_mean, valid.mean())
        par = cfg[str(year)]
        w = par['laws']['geometric']['weight']
        co = joint.loc[dat.index]
        theta = par['theta']
        f_tail = dat.full / np.exp(dat.prior_log_one)
        assert f_tail.between(0, 1).all()

        def cond(tail):
            return (1 - w) * tail + w * f_tail

        np.testing.assert_allclose(cond(theta / (1 + theta)), dat.p_multi_given_one, atol=1e-9)
        s = dat[['event', 'c', 'v', 'p_one']].copy()
        s['pooled'] = dat.p_multi_given_one
        s['single'] = cond(valid.mean() / (1 + valid.mean()))
        s['hurdle'] = cond(pi)
        s['prior_prevalence'] = ((past.ACV == 1) & (past.extra >= 1)).mean()
        # Recover the probability of the observed V under the fresh-factor fallback.
        single = s.c == 1
        y = s.loc[single, 'v'] - 1
        fall = np.exp(co.loc[single, 'full'] - co.loc[single, 'reset_logp'])

        def logprob(core):
            return np.log((1 - w) * core + w * fall)

        base = logprob(geom.pmf(y + 1, 1 / (1 + theta)))
        np.testing.assert_allclose(base, (co.geometric_history - co.history_logp)[single], atol=1e-9)
        positive = pi * geom.pmf(y, 1 / positive_mean)
        hurdle_logp = logprob(np.where(y == 0, 1 - pi, positive))
        single_logp = logprob(geom.pmf(y + 1, 1 / (1 + valid.mean())))
        s['log_vs_pooled'] = 0.
        s['log_vs_single'] = 0.
        s.loc[single, 'log_vs_pooled'] = hurdle_logp - base
        s.loc[single, 'log_vs_single'] = hurdle_logp - single_logp
        rows.append(s)
        print(year, 'earlier single-crash records', len(valid), 'P(extra > 0)', pi, 'positive mean', positive_mean)
    result = pd.concat(rows)

    # Figure 7 computes the same probabilities directly from the annual fits.
    figure = severity_check(project).reset_index().set_index(names, verify_integrity=True)
    cols = ["pooled", "single", "hurdle"]
    observed = result.loc[result.c == 1, cols]
    np.testing.assert_allclose(observed, figure.loc[observed.index, cols], rtol=0, atol=1e-9)
    return result


def describe(d):
    cols = ['pooled', 'single', 'hurdle']
    t = d[d.c == 1].copy()
    assert len(t) == 498 and d.event.sum() == t.event.sum() == 128
    print(t.groupby(level='year')[cols + ['event']].sum().to_string())
    for frame, factor, label in [(t, 1., 'conditional'), (d, d.p_one, 'joint')]:
        print(label, len(frame))
        loss = {}
        for x in cols:
            pred = frame[x] * factor
            loss[x] = (pred - frame.event)**2
            print(x, 'expected', pred.sum(), 'Brier', loss[x].mean())
        for x in cols[:2]:
            print('hurdle vs', x, 'paired gain (SE by road)')
            print('Brier reduction', paired(loss[x] - loss['hurdle']))
            print('Log gain', paired(frame['log_vs_' + x]))
    print('prior event prevalence Brier', ((d.prior_prevalence - d.event)**2).mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Project root")
    describe(check(parser.parse_args().project.resolve()))
