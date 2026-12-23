"""Rolling forecasts for roads on the previous year's list."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, digamma
from scipy.stats import nbinom, rankdata

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "raw/accidentalidad_carretaras.csv"
PREFIXES = ["AV","BU","LE","P","SA","SG","SO","VA","ZA"]
TARGETS = range(2019, 2024)
MODELS = ["reset", "last", "history", "refit", "prefix"]
XCOL = ["km","traffic"]


def panel():
    data = pd.read_csv(SOURCE, sep=";")
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == "859ea0f1d72565809bab0383011c6ad9720cf15a8b33fe46544e0f2bd3094ad4"
    data = data.rename(columns={"AÑO":"year","NOMBRE":"road","T.RED":"kind",
                                "LONG.":"km","IMD":"traffic","ACV":"C"})
    assert list(data.loc[data.road=="TOTAL","year"]) == [2019]
    data = data[(data.year >= 2018)&(data.road != "TOTAL")].copy()
    assert data.groupby("year").size().tolist() == [494,494,495,497,497,498]
    assert not data.duplicated(["year","road"]).any()
    assert data.kind.isin(["CL","CP","B"]).all() and (data[XCOL] > 0).all().all()
    scale = 365 * data.km * data.traffic / 1e8
    for rates, values in [(data.IP,data.C),(data.IAT,data.C+data.ASV)]:
        np.testing.assert_array_equal(np.rint(rates*scale), values)
    assert (data.C>=0).all() and (data.C==data.C.astype(int)).all()
    data["C"] = data.C.astype(int)
    data["prefix"] = data.road.str.split("-").str[0]
    data.loc[~data.prefix.isin(PREFIXES),"prefix"] = "other"
    return data.sort_values(["year","road"]).reset_index(drop=True)


def design(rows, center, prefix=False):
    z = np.column_stack([np.ones(len(rows)), np.log(rows[XCOL].values)-center,
                         rows.kind=="CP", rows.kind=="CL"])
    if prefix:
        z = np.column_stack([z]+[rows.prefix==p for p in PREFIXES[1:]])  # AV reference, other is the baseline B class
    return z


def criterion(z, c, group):
    """Negative integrated log likelihood and gradient in beta and log(shape)."""
    total = np.bincount(group, weights=c)
    const = gammaln(c+1).sum()
    def evaluate(params):
        a = np.exp(params[-1])
        linear = z @ params[:-1]
        lam = np.exp(linear)
        intensity = np.bincount(group, weights=lam)
        rate = a + intensity
        post = a + total
        value = (linear @ c - const + np.sum(gammaln(post)-gammaln(a)
                                              + a*np.log(a) - post*np.log(rate)))
        gb = z.T @ (c - lam*(post/rate)[group])
        ga = a*np.sum(digamma(post)-digamma(a)+np.log(a/rate)+1-post/rate)
        return -value, -np.r_[gb,ga]
    return evaluate


def estimate(train, independent=False, prefix=False):
    center = np.log(train[XCOL].values).mean(axis=0)
    z = design(train,center,prefix)
    assert np.linalg.matrix_rank(z)==z.shape[1]
    c = train.C.to_numpy()
    group = np.arange(len(c)) if independent else np.unique(train.road,return_inverse=True)[1].reshape(-1)
    obj = criterion(z,c,group)
    sols = []
    for a in [0.5, 4., 20.]:
        start = np.r_[np.log(c.mean()), np.zeros(z.shape[1]-1), np.log(a)]
        result = minimize(obj, start, method="L-BFGS-B", jac=True,
                          bounds=[(-15,15)]*z.shape[1]+[(-7,10)],
                          options=dict(maxiter=1500,ftol=1e-14,gtol=1e-8,maxls=50))
        if result.success:
            sols.append(result)
    assert len(sols)>=2
    best = min(sols,key=lambda r:r.fun)
    assert sum(abs(sol.fun-best.fun)<1e-6 for sol in sols)>=2
    v = best.x
    assert max(abs(best.jac))<.003 and np.max(np.abs(v))<7
    direction = np.cos(np.arange(len(v))+1.)
    point = v+.08*direction
    step = 1e-5*direction
    error = abs((obj(point+step)[0]-obj(point-step)[0])/2e-5-obj(point)[1]@direction)
    assert error<5e-5
    return dict(beta=v[:-1].tolist(), alpha=np.exp(v[-1]),center=center.tolist(),
                prefix=prefix, independent=independent, n=len(train), loglik=-best.fun,
                max_gradient=float(max(abs(best.jac))), derivative_error=float(error),
                converged_nll=[float(r.fun) for r in sols])


def update(train, model, memory, previous):
    """Predictions use only rows from the history, including covariates."""
    lam = np.exp(design(train,model["center"],model["prefix"]) @ model["beta"])
    past = train[["year","road","C"]].assign(lam=lam)
    last = past[past.year==previous].set_index("road").sort_index()
    if memory=="all":
        totals = past.groupby("road")[["C","lam"]].sum().loc[last.index]
    elif memory=="one":
        totals = last[["C","lam"]]
    elif memory=="none":
        totals = 0.*last[["C","lam"]]
    else:
        raise ValueError(memory)
    a = model["alpha"]
    s = a + totals.C.values
    rate = a + totals.lam.values
    forecast = last.lam.values
    prob = rate/(rate+forecast)
    pos = -np.expm1(-s*np.log1p(forecast/rate))
    np.testing.assert_allclose(pos,nbinom.sf(0,s,prob),atol=1e-12)
    return pd.DataFrame(dict(shape=s,rate=rate,lam=forecast,prob=prob,
                             positive=pos,mean=forecast*s/rate), index=last.index)


def issue(train, year):
    assert train.year.max()==year-1 and train.year.min()==2018
    shared = estimate(train)
    separate = estimate(train,independent=True)
    geographic = estimate(train,prefix=True)
    last = train.loc[train.year==year-1].set_index("road").sort_index()
    y = last[["km","traffic","kind","prefix"]].copy()
    gb = train.groupby("road")
    y["years"] = gb.size()
    y["crashes"] = gb.C.sum()
    y["recent"] = last.C
    y["fraction"] = train.assign(flag=train.C>0).groupby("road").flag.mean()
    y["constant"] = float((train.C>0).mean())
    for name, fit, memory in [("reset",shared,"none"),("last",shared,"one"),
                              ("history",shared,"all"),("refit",separate,"none"),
                              ("prefix",geographic,"all")]:
        pred = update(train,fit,memory,year-1)
        y = y.join(pred.add_prefix(name+"_"),validate="one_to_one")
    assert y.notna().all().all()
    if year==2019:
        np.testing.assert_allclose(y.history_positive,y.last_positive)
        np.testing.assert_allclose(y.reset_positive,y.refit_positive)
    return y,dict(panel=shared,refit=separate,prefix=geographic)


def check_history_likelihood(train, scored, model):
    """Predictive scores also follow by differencing integrated log likelihoods."""
    def loglik(frame):
        z = design(frame, model["center"])
        group = np.unique(frame.road,return_inverse=True)[1].reshape(-1)
        obj = criterion(z,frame.C.to_numpy(),group)
        return -obj(np.r_[model["beta"],np.log(model["alpha"])])[0]
    extended = pd.concat([train,scored.reset_index()[["road","km","traffic","kind","C"]]], ignore_index=True)
    err = abs(loglik(extended)-loglik(train)-scored.history_logp.sum())
    assert err<1e-7
    return float(err)


def score(issued, actual):
    assert issued.index.isin(actual.index).all()
    y = issued.copy()
    y["C"] = actual.C
    y["observed"] = y.C>0
    y["km_change"] = (actual.loc[y.index,"km"]/y.km-1).abs()
    for name in MODELS:
        s,p = y[name+"_shape"],y[name+"_prob"]
        y[name+"_logp"] = nbinom.logpmf(y.C, s,p)
        y[name+"_brier"] = (y[name+"_positive"]-y.observed)**2
    y["gain"] = y.history_logp-y.reset_logp
    y["brier_reduction"] = y.reset_brier-y.history_brier
    assert np.isfinite(y.gain).all()
    return y


def auc(binary,prob):
    n1 = binary.sum()
    n0 = len(binary)-n1
    return float((rankdata(prob)[binary].sum()-n1*(n1+1)/2)/(n1*n0))


def describe(y):
    info = dict(n=len(y),affected=int(y.observed.sum()),crashes=int(y.C.sum()),
                n_changed=int((y.km_change>.05).sum()))
    for name in MODELS:
        prob = y[name+"_positive"]
        pmf = np.array([1.])
        for p in prob:
            pmf = np.convolve(pmf,[1-p,p])
        info[name] = dict(logp=y[name+"_logp"].mean(),brier=y[name+"_brier"].mean(),
                          npos=prob.sum(),auc=auc(y.observed,prob),
                          counts=y[name+"_mean"].sum(),
                          interval=np.searchsorted(pmf.cumsum(),[.025,.975]).tolist())
    info["historical_brier"] = ((y.fraction-y.observed)**2).mean()
    info["base_brier"] = ((y.constant-y.observed)**2).mean()
    return info


def paired(d):
    # Cluster the centered differences by recurring identifier. Descriptive only.
    total = (d-d.mean()).groupby(level="road").sum()
    g = len(total)
    return dict(mean=float(d.mean()),id_se=float(np.sqrt(g/(g-1)*(total**2).sum())/len(d)),
                n=len(d),ids=g)


def main():
    table = panel()
    fits = {}
    results = []
    years = {}
    for t in TARGETS:
        train = table.loc[table.year<t].copy()
        issued, fit = issue(train, t)
        actual = table.loc[table.year==t].set_index("road")
        values = score(issued,actual)
        fit["predictive_identity_error"] = check_history_likelihood(train,values,fit["panel"])
        fit["new_ids"] = sorted(set(actual.index)-set(values.index))
        fits[t]=fit
        results.append(values)
        years[t]=describe(values)
    all_scores = pd.concat(results,keys=TARGETS,names=["year","road"])
    assert len(all_scores)==2477 and not all_scores.index.has_duplicates
    # Pooled metrics average individual road-year losses, not annual percentages.
    summary = dict(source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                   annual=years,comparisons={},methods={})
    for name in MODELS:
        summary["methods"][name]=dict(logp=all_scores[name+"_logp"].mean(),
                                      brier=all_scores[name+"_brier"].mean(),
                                      mean_annual_auc=float(np.mean([r[name]["auc"] for r in years.values()])))
    for name in MODELS+["fraction"]:
        if name=="history":
            continue
        if name=="fraction":
            delta = None
            brier = (all_scores.fraction-all_scores.observed)**2
        else:
            delta = paired(all_scores.history_logp - all_scores[name+"_logp"])
            brier = all_scores[name+"_brier"]
        summary["comparisons"][name]=dict(history_log_gain=delta,
                                          brier_reduction=paired(brier-all_scores.history_brier))
    summary["stable_length"] = {v:paired(all_scores.loc[all_scores.km_change<=.05,v])
                                for v in ["gain","brier_reduction"]}
    all_scores.to_csv(HERE/"forward_scores.csv",float_format="%.13g")
    for name, data in [("forward_fits",fits),("forward_summary",summary)]:
        (HERE/(name+".json")).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

