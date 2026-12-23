"""Check predictions for a single casualty crash with at least two casualties.

Exploratory check motivated by SO-920. All parameters come from the archived
rolling forecasts. Only the prior road list, covariates and earlier crashes
enter each forecast. The event concerns both C and V, unlike the risk C > 0.
"""
import json
import numpy as np
import pandas as pd
from scipy.special import roots_genlaguerre

from bridge import EMP, HERE, design, forecast, sha
from joint_forward import conditional
from forward import auc, paired


def single_crash(past, params, checks):
    # The V given C part of the full-sharing fit is frozen at the current
    # origin's marginal fit, including when the crash margin is updated.
    last = past[past["AÑO"] == params["year"]-1]
    z, zlast, _ = design(past, last, True)
    a, b = params["alpha"], params["b"]
    base = b*(past["LONG."]*past.IMD).to_numpy()/params["exposure_reference"]
    rates = np.exp(z @ np.array(params["beta"]))
    load = rates[:,0]
    nodes, weights = roots_genlaguerre(96, a-1)
    rows = []
    for road, ix in past.groupby("NOMBRE", sort=False).indices.items():
        ix2 = np.r_[ix,ix[-1]]
        counts = np.r_[past.ACV.to_numpy()[ix].astype(int),1]
        lp, updated, _, _, err = forecast(a, counts, base[ix2], load[ix2], nodes, np.log(weights))
        rows.append((road,lp,updated,err))
    out = pd.DataFrame(rows,columns=['road','prior_log_one','updated_log_one','error'])
    assert out.road.tolist()==last.NOMBRE.tolist()
    low = []
    for v in (0,1):
        x = np.tile([1,v],(len(last),1))
        lc, h = conditional(last,x,zlast,params)
        np.testing.assert_allclose(lc,out.prior_log_one,atol=1e-10,rtol=0)
        low.append(h)
    more = -np.expm1(np.logaddexp(*low))
    assert np.all((more>=-1e-12)&(more<=1))
    # Check F(1,0), F(1,1) directly. For V=0 the shared count must be 0.
    # For V=1 the shared count can be 0 or 1. Integrate the Gamma factor.
    u, v = rates[last.index].T
    base0 = base[last.index]
    joint_zero = np.exp(-base0 - a*np.log1p((u+v)/a))
    scaled = a/(a+u+v)
    m10 = joint_zero*u*scaled
    m11 = joint_zero*(base0 + u*v*(a+1)/a*scaled**2)
    m1 = np.exp(-base0 - a*np.log1p(u/a))*(base0 + a*u/(a+u))
    np.testing.assert_allclose(np.exp(out.prior_log_one),m1,rtol=1e-10,atol=1e-13)
    np.testing.assert_allclose((m1-m10-m11)/m1,more,rtol=0,atol=1e-10)
    out['full'] = np.exp(out.prior_log_one)*more
    theta = checks['theta']
    for law, strict in [('poisson',-np.expm1(-theta)),('geometric',theta/(1+theta))]:
        w = checks['laws'][law]['weight']
        cond = (1-w)*strict+w*more
        out[law] = np.exp(out.prior_log_one)*cond
        out[law+'_history'] = np.exp(out.updated_log_one)*cond
    out['year'] = params['year']
    return out


def main():
    archive = json.loads((HERE/'bridge_results.json').read_text())
    joint = json.loads((HERE/'joint_summary.json').read_text())
    raw = EMP/'raw/accidentalidad_carretaras.csv'
    assert sha(raw)==archive["raw_sha256"]
    data = pd.read_csv(raw,sep=';')
    data = data.loc[(data['AÑO']>=2018)&(data.NOMBRE!='TOTAL')].copy()
    data = data.sort_values(['NOMBRE','AÑO']).reset_index(drop=True)
    data['V'] = data.MUERTOS+data.HERIDOS
    predictions = []
    for params in archive['fits']:
        year = params['year']
        past = data[data['AÑO']<year].reset_index(drop=True)
        assert len(past)==params['training_rows']
        predictions.append(single_crash(past, params, joint['years'][str(year)]))
    keys = ['year','road']
    scores = pd.read_csv(HERE/'joint_scores.csv')
    simple = pd.read_csv(HERE/'forward_scores.csv')
    df = pd.concat(predictions).merge(scores[keys+['c','v','reset_risk','history_risk','history_logp']],
                                      on=keys,validate='1:1')
    df = df.merge(simple[keys+['C','history_positive']], on=keys,validate='1:1')
    assert len(df)==2477 and (df.c==df.C).all() and df.error.max()<1e-10
    df = df.set_index('road')
    df['event'] = ((df.c==1)&(df.v>=2)).astype(int)
    df['p_one'] = np.exp(df.updated_log_one)
    df['p_multi_given_one'] = df.geometric_history/df.p_one
    one = df.c == 1
    np.testing.assert_allclose(np.log(df.p_one[one]),df.history_logp[one],atol=1e-10,rtol=0)
    assert df.p_multi_given_one.between(0,1).all()
    def describe(g):
        return dict(n=len(g), observed=int(g.event.sum()), one=int((g.c==1).sum()),
                    predicted_one=float(g.p_one.sum()),
                    predicted_given_one=float(g.loc[g.c==1,'p_multi_given_one'].sum()))
    annual = {}
    for year,g in df.groupby('year'):
        annual[str(year)] = describe(g)
        for key in ['reset_risk','history_risk','history_positive']:
            annual[str(year)][key] = dict(auc=float(auc(g.c.to_numpy()>0, g[key].to_numpy())),
                                           brier=float(((g[key]-(g.c>0).astype(float))**2).mean()))
        assert abs(annual[str(year)]['history_risk']['auc']-joint['years'][str(year)]['history']['auc'])<1e-12
    total = describe(df)
    total['max_abs_error'] = float(df.error.max())
    base_loss = (df.full-df.event)**2
    for key in ['full','poisson','geometric','poisson_history','geometric_history']:
        loss = (df[key]-df.event)**2
        total[key] = dict(expected=float(df[key].sum()),brier=float(loss.mean()),
                          reduction=paired(base_loss-loss))
        for year,g in df.groupby('year'):
            annual[str(year)][key] = float(g[key].sum())
    for key in ['reset_risk','history_risk','history_positive']:
        total[key] = dict(brier=float(((df[key]-(df.c>0).astype(float))**2).mean()),
                          auc=float(np.mean([g[key]['auc'] for g in annual.values()])))
    assert total['one']==498 and total['observed']==128
    df.to_csv(HERE/'single_crash_scores.csv',float_format='%.15g')
    (HERE/'single_crash.json').write_text(json.dumps(dict(total=total,annual=annual),indent=2)+'\n')
    print(json.dumps(total,indent=2))


if __name__ == '__main__':
    main()

