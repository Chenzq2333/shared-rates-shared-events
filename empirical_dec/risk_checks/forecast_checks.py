"""Prior-year groups, paired score differences, and a separate traffic sensitivity.

Run after joint_forward.py. Read saved 2020 estimates and forecast records. Replace
only daily traffic in the prediction year, holding road length, class, fits,
and the whole history fixed. No refitting and no change to any forecast file.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp

from forward import paired, panel

HERE = Path(__file__).resolve().parent


def traffic_check():
    summary = json.loads((HERE / 'bridge_results.json').read_text())
    raw = HERE.parent / 'raw/accidentalidad_carretaras.csv'
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == summary['raw_sha256']
    data = pd.read_csv(raw, sep=';')
    data = data[data.NOMBRE != 'TOTAL']
    year = 2020
    past = data[data['AÑO'].between(2018, year-1)]
    last = past[past['AÑO'] == year-1].set_index('NOMBRE').sort_index()
    actual = data[data['AÑO'] == year].set_index('NOMBRE').loc[last.index]
    saved = pd.read_csv(HERE / 'bridge_scores.csv')
    scores = saved[saved.year == year].set_index('road').loc[last.index]
    assert len(last) == len(actual) == len(scores) == 494
    np.testing.assert_array_equal(scores.c, actual.ACV)
    fit = next(f for f in summary['fits'] if f['year'] == year)
    alpha = fit['alpha']
    center = np.array(fit['design']['log_covariate_training_center'])
    beta = np.array(fit['beta'])[:, 0]

    def rates(row, traffic):
        log_controls = np.log([row['LONG.'], traffic]) - center
        z = np.r_[1., log_controls, row['T.RED']=='CP', row['T.RED']=='CL']
        b = fit['b'] * row['LONG.'] * traffic / fit['exposure_reference']
        return b, np.exp(z @ beta)

    lagged, revised = [], []
    for road, history in past.groupby('NOMBRE', sort=True):
        # Expand the past likelihood as in Appendix F.
        p, d = np.ones(1), alpha
        for _, row in history.iterrows():
            b, lam = rates(row, row.IMD)
            d += lam
            for _ in range(int(row.ACV)):
                p = np.convolve(p, [b, lam])
                p /= p.sum()
        shape = alpha + np.arange(len(p))
        lw = np.log(p) + gammaln(shape) - shape * np.log(d)
        w = np.exp(lw - logsumexp(lw))
        for output, traffic in [(lagged, last.at[road, 'IMD']),
                                (revised, actual.at[road, 'IMD'])]:
            b, lam = rates(last.loc[road], traffic)
            output.append(1 - np.exp(-b) * (w @ (d / (d + lam))**shape))
    np.testing.assert_allclose(lagged, scores.history_risk, atol=1e-12, rtol=0)
    exposure = [(df['LONG.'] * df.IMD).sum() for df in (last, actual)]
    return dict(year=year, roads=len(last), vehicle_km_per_day=exposure,
                change_pct=100*(exposure[1]/exposure[0]-1),
                forecast=sum(lagged), observed_traffic_only=sum(revised),
                observed=int((actual.ACV > 0).sum()))


def main():
    df = pd.read_csv(HERE / "joint_scores.csv")
    keys = ["road", "year"]
    current = panel()[keys+["C"]]
    previous = current.rename(columns={"C":"prior_c"}).copy()
    previous.year += 1
    # Group by what was known before the year began, not by model response.
    df = df.merge(previous, on=keys, validate="1:1").merge(current, on=keys, validate="1:1")
    assert len(df)==2477 and (df.C==df.c).all()
    df = df.set_index("road")
    df["affected"] = df.c>0

    def describe(frame):
        groups = []
        for last in (False, True):
            group=frame[(frame.prior_c>0)==last]
            groups.append(dict(previous=last, n=len(group), positive=int(group.affected.sum()),
                               observed=group.affected.mean(), reset=group.reset_risk.mean(),
                               history=group.history_risk.mean(),
                               expected_fresh=group.reset_risk.sum(),
                               expected_updated=group.history_risk.sum()))
        return groups

    bands=[]
    for lo,hi in zip([0,.2,.4,.6,.8],[.2,.4,.6,.8,1.]):
        part=df[(df.reset_risk>=lo)&((df.reset_risk<hi)|(hi==1))]
        bands.extend(dict(lo=lo,hi=hi,**row) for row in describe(part))
    assert sum(x["n"] for x in bands)==len(df)
    assert [(x["n"],x["positive"]) for x in bands[4:6]]==[(245,97),(256,146)]
    freq = df.history_logp - df.reset_logp
    cond = df.geometric_reset - df.full
    total = df.geometric_history - df.full
    for law in ["geometric","poisson"]:
        np.testing.assert_allclose(df[law+"_history"] - df[law+"_reset"],freq,atol=1e-11,rtol=0)
    np.testing.assert_allclose(freq+cond,total,atol=1e-11,rtol=0)
    # At zero the indicator score is the entire count score, avoiding log(1-p)
    # for the few probabilities printed to machine precision as 1.
    presence = np.where(df.affected, np.log(df.history_risk) - np.log(df.reset_risk),freq)
    out = dict(bands=bands, all_roads=describe(df),
               by_year={str(y):describe(g) for y,g in df.groupby("year")},
               gain=dict(conditional=paired(cond),frequency=paired(freq),joint=paired(total),
                         occurrence=paired(pd.Series(presence,index=df.index)),
                         positive_count=paired(freq-presence)),
               traffic=traffic_check())
    (HERE/"forecast_checks.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
