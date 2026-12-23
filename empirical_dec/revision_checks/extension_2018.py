"""Score the fixed conditional severity fits on the preceding historical year."""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson
from diagnostics import count_law, max_law
from severity import EMP, HERE, panels, crash_and_fallback, extras_logp, mean_by_group
from empirical_dec.robust_recording.predict_roads import predict_roads


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(train, rows, fits):
    crash_and_fallback(train, rows)
    c = rows.ACV.to_numpy(dtype=int)
    v = (rows.HERIDOS + rows.MUERTOS).to_numpy(dtype=int)
    report = pd.DataFrame(dict(road=rows.NOMBRE, crashes=c, casualties=v,
                               full=rows.full_logp))
    query = pd.DataFrame(dict(road=rows.NOMBRE, length_km=rows['LONG.'], adt=rows.IMD,
                              road_class=rows['T.RED'], crashes=c, casualties=v))
    for name, model in fits.items():
        weights = model['fallback_weight']
        extra = extras_logp(c, v-c, mean_by_group(rows, model['theta']), model['kappa'])
        report[name] = np.logaddexp(np.log1p(-weights) + rows.crash_logp + extra,
                                    np.log(weights) + rows.full_logp)
        assert np.isfinite(report[name]).all()
        if name in ('poisson_pooled', 'geometric_pooled'):
            check = predict_roads(query, name.split('_')[0])
            np.testing.assert_allclose(report[name], check.query_log_probability, atol=1e-9, rtol=0)
    contrasts = {}
    for x, y in [('poisson_pooled','full'), ('geometric_pooled','poisson_pooled'),
                 ('nb_pooled','geometric_pooled'), ('nb_class','nb_pooled')]:
        differences = report[x] - report[y]
        contrasts[x+'__vs__'+y] = dict(gain=differences.mean(),
            se=differences.std(ddof=1)/np.sqrt(len(rows)))
    report.to_csv(HERE/'historical_scores.csv', index=False, float_format='%.12g')
    return contrasts


def positive_roads(rows):
    cfg = json.loads((EMP/'exposure/results/overlapping_victims_fixed.json').read_text())
    fit = cfg['marginal_fit']
    logs = np.log(rows[['LONG.', 'IMD']].to_numpy()) - cfg['design']['log_covariate_training_center']
    z = np.column_stack([np.ones(len(rows)), logs, rows['T.RED']=='CP', rows['T.RED']=='CL'])
    rates = np.exp(z @ np.array(fit['beta']))
    base = fit['b'] * (rows['LONG.']*rows.IMD).to_numpy()/cfg['exposure_reference_training_mean_length_ADT']
    alpha = fit['alpha']
    def probabilities(loading):
        return -np.expm1(-base-alpha*np.log1p(loading/alpha))

    def any_positive(loading):
        return float(probabilities(loading).sum())
    c = rows.ACV > 0
    v = (rows.HERIDOS + rows.MUERTOS) > 0
    return dict(observed_C=int(c.sum()), observed_V=int(v.sum()), observed_either=int((c|v).sum()),
                full_C=any_positive(rates[:,0]), full_V=any_positive(rates[:,1]),
                full_either=any_positive(rates.sum(axis=1)), per_crash_all=any_positive(rates[:,0]),
                per_crash_check=count_law(probabilities(rates[:,0]),int(c.sum())))


def main():
    raw = EMP/'raw/accidentalidad_carretaras.csv'
    assert digest(raw) == '859ea0f1d72565809bab0383011c6ad9720cf15a8b33fe46544e0f2bd3094ad4'
    fits = json.loads((HERE/'severity_fits.json').read_text())['fitted_models']
    train, old = panels()
    test_ids = list(old.loc[old['AÑO']==2023,'NOMBRE'])
    table = pd.read_csv(raw, sep=';')
    rows = table.loc[(table['AÑO']==2018) & table.NOMBRE.isin(test_ids)].copy().reset_index(drop=True)
    assert len(rows)==rows.NOMBRE.nunique()==149 and not set(rows.NOMBRE) & set(train.NOMBRE)
    assert rows['T.RED'].isin(['B','CL','CP']).all()
    assert (rows[['LONG.','IMD']]>0).all().all()
    counts = rows[['ASV','ACV','HERIDOS','MUERTOS']].to_numpy()
    assert np.isfinite(counts).all() and (counts>=0).all() and (counts==np.floor(counts)).all()
    scale = 1e8/(365*rows['LONG.']*rows.IMD)
    mismatch = (abs(rows.IP-scale*rows.ACV)>1e-9)|(abs(rows.IAT-scale*(rows.ACV+rows.ASV))>1e-9)
    # The 2018 indices have lower reported precision. Audit in count units as well.
    deviations = np.column_stack([rows.IP/scale - rows.ACV, rows.IAT/scale - rows.ACV - rows.ASV])
    assert np.isfinite(deviations).all()
    max_deviation = np.abs(deviations).max(axis=0)
    assert np.all(max_deviation < .5)
    c = rows.ACV.to_numpy(dtype=int)
    v = (rows.HERIDOS+rows.MUERTOS).to_numpy(dtype=int)
    rows['extra'] = v-c
    valid = ((c==0)&(v==0))|((c>0)&(v>=c))
    report = dict(year=2018, matched=len(rows), unmatched=sorted(set(test_ids)-set(rows.NOMBRE)),
                  index_discrepancy_above_1e_minus_9=rows.NOMBRE[mismatch].tolist(),
                  max_count_error_IP_IAT=max_deviation.tolist(), outside=rows.NOMBRE[~valid].tolist(),
                  positive_2018=positive_roads(rows), positive_2023=positive_roads(old[old['AÑO']==2023]),
                  protocol=digest(HERE/'PROTOCOL.md'), raw=digest(raw),
                  paired=scores(train, rows, fits), conditional={})
    positive = c[c>0]
    for name in ('poisson_pooled','geometric_pooled','nb_pooled'):
        theta = fits[name]['theta']['all']
        k = fits[name]['kappa']
        law = poisson(positive*theta) if k is None else nbinom(positive*k,k/(k+theta))
        report['conditional'][name] = dict(positive_roads=len(positive),
            equal=count_law(law.pmf(0), int(((v==c)&(c>0)).sum())),
            ge4=count_law(law.sf(3),int((v-c>=4).sum())), maximum=max_law(law,int((v-c).max())))
    (HERE/'historical_summary.json').write_text(
        json.dumps(report, indent=2, default=lambda x:x.item(), allow_nan=False)+'\n')


if __name__=='__main__':
    main()
