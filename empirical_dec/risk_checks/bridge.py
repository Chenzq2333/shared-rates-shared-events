"""Does past frequency help if the additive exposure baseline stays in the model?

Run python3 -B empirical_dec/risk_checks/bridge.py from the project root.
Each origin uses the paper's two-margin composite likelihood over past rows.
Conditional on its fitted global parameters, the two forecasts differ only
in whether the road's earlier crash counts update its local Gamma factor.
This is a retrospective rolling comparison on roads present the previous year.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EMP = HERE.parent
sys.path.insert(0, str(EMP / "exposure"))
from exposure_analysis import ExposureMarginal, fit_nuisance, design, write_json, sha

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp, roots_genlaguerre, xlogy


def transition(alpha, rate, logw, c, baseline, loading):
    """Predict c and zero, then update component index = cumulative factor crashes.

    Component k has shape alpha+k and common rate. Given total c, any j in
    0..c can be factor-driven, leaving c-j baseline crashes. Each transition
    has Poisson times negative binomial mass. Sum over paths ending at k+j.
    """
    k = np.arange(logw.size)[:, None]
    j = np.arange(c+1)[None, :]
    shape = alpha+k
    zero_lp = -baseline + logsumexp(logw[:, None]-shape*np.log1p(loading/rate))
    prior = logw[:, None] + xlogy(c-j, baseline) - baseline - gammaln(c-j+1)
    mass = (prior + gammaln(shape+j) - gammaln(shape) - gammaln(j+1)
            - shape*np.log1p(loading/rate) - j*np.log1p(rate/loading))
    updated = np.full(logw.size+c, -np.inf)
    np.logaddexp.at(updated, (k+j).ravel(), mass.ravel())
    predictive_lp = logsumexp(updated)
    return predictive_lp, -np.expm1(zero_lp), rate+loading, updated-predictive_lp


def integral(alpha, counts, base, load, nodes, log_weights):
    """Independent integration. The weighted polynomial has degree sum(counts)."""
    assert counts.sum() < 2*len(nodes)
    rate = alpha + load.sum()
    logpoly = np.log(base + nodes[:, None]*load/rate) @ counts
    return (alpha*np.log(alpha/rate) - gammaln(alpha) - base.sum()
            - gammaln(counts+1).sum() + logsumexp(log_weights+logpoly))


def forecast(alpha, c, base, load, nodes, log_weights):
    rate, logw = alpha, np.zeros(1)
    for observed, b, lam in zip(c[:-1], base[:-1], load[:-1]):
        _, _, rate, logw = transition(alpha, rate, logw, observed, b, lam)
    # Only lagged inputs enter the forecast. Evaluate the mass at the target count.
    lp, risk, _, _ = transition(alpha, rate, logw, c[-1], base[-1], load[-1])
    prior_lp, prior_risk, _, _ = transition(alpha, alpha, np.zeros(1), c[-1],
                                            base[-1], load[-1])
    args = nodes, log_weights
    history_lp = integral(alpha, c[:-1], base[:-1], load[:-1], *args)
    direct = integral(alpha, c, base, load, *args) - history_lp
    zero = integral(alpha, np.r_[c[:-1], 0], base, load, *args) - history_lp
    err = max(abs(lp-direct), abs(risk+np.expm1(zero)), abs(logsumexp(logw)))
    assert err < 1e-9 and 0 < risk <= 1 and 0 < prior_risk <= 1, (err,risk,prior_risk,c)
    return prior_lp, lp, prior_risk, risk, err


def predict(data, year):
    history = data[data['AÑO'] < year].reset_index(drop=True)
    lagged = history[history['AÑO']==year-1].copy()
    assert history['AÑO'].max()==year-1 and lagged.NOMBRE.is_unique
    z, zlag, dsgn = design(history, lagged, True)
    x = history[['ACV', 'V']].to_numpy(int)
    exposure = (history['LONG.']*history.IMD).to_numpy()
    reference = exposure.mean()
    exposure /= reference
    fit = fit_nuisance(x, z, exposure)
    alpha, b, beta = fit["alpha"], fit["b"], np.array(fit["beta"])
    assert fit['success'] and fit['gradient_inf'] < 1e-5 and 0 < alpha < 9990 and b > 0
    base = b*exposure
    load = np.exp(z @ beta[:, 0])
    target = data[data['AÑO']==year].set_index('NOMBRE')['ACV']
    assert target.index.is_unique and set(lagged.NOMBRE) <= set(target.index)
    counts = target.loc[lagged.NOMBRE].to_numpy(int)
    # Confirm reset against the original cross-sectional probability kernel.
    kernel = ExposureMarginal(np.column_stack([counts,np.zeros_like(counts)]),
                              zlag, exposure[lagged.index])
    reference_lp = kernel.evaluate(b, beta, alpha)[:, 0]
    # Independent check. The polynomial degree is at most 191.
    order = 96
    nodes, weights = roots_genlaguerre(order, alpha-1)
    assert np.all(weights > 0)
    logweights = np.log(weights)
    rows = []
    for i, (road, idx) in enumerate(history.groupby('NOMBRE', sort=False).indices.items()):
        assert lagged.NOMBRE.iat[i] == road and lagged.index[i] == idx[-1]
        # Duplicate the last available design, never the outcome.
        known = np.r_[idx, idx[-1]]
        c = np.r_[x[idx,0], counts[i]]
        vals = forecast(alpha, c, base[known], load[known], nodes, logweights)
        rows.append((year, road, counts[i], *vals))
    result = pd.DataFrame(rows, columns=['year','road','c','reset_logp','history_logp',
                                         'reset_risk','history_risk','err'])
    err = np.max(np.abs(result.reset_logp - reference_lp))
    assert err < 1e-10
    details = dict(year=year, training_rows=len(history), new_ids=len(target)-len(lagged),
                   design=dsgn, exposure_reference=reference, b=b, alpha=alpha, beta=beta,
                   starts=len(fit['starts']), composite_loglik=fit['loglik'],
                   gradient_inf=fit['gradient_inf'], laguerre_order=order,
                   max_quadrature_error=result.err.max(), max_reset_error=err)
    return result, details


def summary(frame):
    event = (frame.c > 0).astype(int)
    br0 = (frame.reset_risk-event)**2
    br1 = (frame.history_risk-event)**2

    def cluster_se(d):
        # Conditional on these fits. Clustering by ID allows repeated observations.
        sums = (d-d.mean()).groupby(frame.road).sum()
        return np.sqrt(len(sums)/(len(sums)-1)*np.sum(sums**2))/len(d)

    gain = frame.history_logp-frame.reset_logp
    reduction = br0-br1
    return dict(rows=len(frame), unique_roads=frame.road.nunique(), affected=event.sum(),
                reset_expected=frame.reset_risk.sum(), history_expected=frame.history_risk.sum(),
                reset_logp=frame.reset_logp.mean(), history_logp=frame.history_logp.mean(),
                mean_gain=gain.mean(), se_gain_by_road=cluster_se(gain),
                reset_brier=br0.mean(), history_brier=br1.mean(),
                brier_reduction=reduction.mean(), se_reduction_by_road=cluster_se(reduction))


def main():
    raw = EMP/'raw/accidentalidad_carretaras.csv'
    assert sha(raw)=='859ea0f1d72565809bab0383011c6ad9720cf15a8b33fe46544e0f2bd3094ad4'
    data = pd.read_csv(raw, sep=';')
    data = data.loc[(data['AÑO']>=2018)&(data.NOMBRE!='TOTAL')].copy()
    data = data.sort_values(['NOMBRE','AÑO']).reset_index(drop=True)
    data['V'] = data.HERIDOS+data.MUERTOS
    assert data.groupby("AÑO").size().tolist()==[494,494,495,497,497,498]
    assert not data.duplicated(['NOMBRE','AÑO']).any()
    assert data['T.RED'].isin(['B','CL','CP']).all()
    assert (data[['LONG.','IMD']] > 0).all().all()
    values = data[['ACV','V']].to_numpy()
    assert (values >= 0).all() and (values == np.floor(values)).all()
    frames, fits = [], []
    for year in range(2019, 2024):
        out, params = predict(data, year)
        frames.append(out)
        fits.append(params)
    pooled = pd.concat(frames, ignore_index=True)
    assert len(pooled)==2477 and pooled.road.nunique()==497
    pooled.to_csv(HERE/'bridge_scores.csv',index=False,float_format='%.16g')
    results = dict(raw_sha256=sha(raw), fit="expanding composite marginal (C,V)",
                   design="Last observed covariates, prior C updates only, no target exposure",
                   scores="Positive differences favor history. SEs cluster by road ID.",
                   pooled=summary(pooled), annual={str(y):summary(d) for y,d in pooled.groupby("year")},
                   fits=fits)
    write_json(HERE/'bridge_results.json', results)


if __name__=='__main__':
    main()
