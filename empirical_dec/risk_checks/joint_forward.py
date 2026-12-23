"""Decompose joint log scores in the additive-baseline forecasting experiment.

Run bridge.py first. The frequency update uses earlier C counts only.
At each origin, fit identical conditional severity laws for both forecasts.
The predictive differences for the pair equal those for the C margin.
"""
import json

import numpy as np
import pandas as pd
from scipy.special import betaln, logsumexp
from scipy.stats import nbinom, poisson
from scipy.integrate import quad

from bridge import EMP, HERE, design, ExposureMarginal, write_json, sha
from exposure_analysis import ExposureJoint
from forward import auc, paired


def conditional(data, x, z, pars):
    exposure = (data["LONG."]*data.IMD).to_numpy()/pars["exposure_reference"]
    args = (pars["b"], np.array(pars["beta"]), pars["alpha"])
    lc = ExposureMarginal(x,z,exposure).evaluate(*args)[:,0]
    both = ExposureJoint(x,z,exposure).evaluate(*args,rho=1.)
    assert np.all(both<=lc+1e-10)
    return lc, both-lc


def extras(c,v,theta,law):
    out = np.where((c==0)&(v==0),0.,-np.inf)
    p = c>0
    if law=="poisson":
        out[p] = poisson.logpmf(v[p]-c[p],theta*c[p])
    else:
        out[p] = nbinom.logpmf(v[p]-c[p],c[p],1/(1+theta))
    return out


def weight(core,fallback):
    # Expand the product in epsilon^k (1-epsilon)^(N-k). Invalid pairs can
    # only increment k. This recursion also handles histories containing SG-222.
    coefs = np.zeros(1)
    for g,f in zip(core,fallback):
        coefs = np.logaddexp(np.r_[coefs+g, -np.inf],np.r_[-np.inf,coefs+f])
    n = len(core)
    k = np.arange(n+1)
    x = coefs+betaln(1+k,99+n-k)
    w = float(np.exp(x-logsumexp(x)) @ ((1+k)/(100+n)))
    # Independent numerical integration after centering the log density.
    def logp(e):
        return 98*np.log1p(-e) + np.logaddexp(np.log1p(-e)+core,np.log(e)+fallback).sum()
    anchor = logp(w)
    def mass(e):
        return np.exp(logp(e)-anchor)
    norm = quad(mass,0,1,points=[w,0.05],epsabs=1e-12)[0]
    alt = quad(lambda e:e*mass(e),0,1,points=[w,0.05],epsabs=1e-12)[0]/norm
    assert abs(w-alt)<1e-9
    return w,abs(w-alt)


def count_interval(probs):
    law = np.array([1.])
    for p in probs:
        law=np.convolve(law,[1-p,p])
    return np.searchsorted(law.cumsum(),[.025,.975]).tolist()


def evaluate(data,params,scores):
    t = params["year"]
    past = data[data["AÑO"]<t]
    last = past.loc[past["AÑO"]==t-1]
    assert len(past)==params["training_rows"] and past["AÑO"].max()==t-1
    z, zt, ds = design(past,last,True)
    np.testing.assert_allclose(ds["log_covariate_training_center"],
                               params["design"]["log_covariate_training_center"])
    x = past[["ACV","V"]].to_numpy(int)
    _,fall = conditional(past,x,z,params)
    c,v = x.T
    valid = (c>0)&(v>=c)
    theta = (v[valid]-c[valid]).sum()/c[valid].sum()
    laws = {}
    for law in ["poisson","geometric"]:
        g = extras(c,v,theta,law)
        w,err = weight(g,fall)
        laws[law] = dict(weight=w,quadrature_error=err,forced=int((~np.isfinite(g)).sum()))
    # Look up outcomes only after fitting. Every target design row is from t-1.
    target = data.loc[data["AÑO"]==t].set_index("NOMBRE").loc[last.NOMBRE]
    y = scores.loc[scores.year==t].set_index("road").loc[last.NOMBRE].copy()
    y.index.name="road"
    observed = target[["ACV","V"]].to_numpy(int)
    np.testing.assert_array_equal(y.c,observed[:,0])
    lc,f = conditional(last,observed,zt,params)
    np.testing.assert_allclose(y.reset_logp,lc,atol=1e-10,rtol=0)
    y["v"]=observed[:,1]
    y["full"]=lc+f
    for law,info in laws.items():
        w=info["weight"]
        g=extras(*observed.T,theta,law)
        h=np.logaddexp(np.log1p(-w)+g,np.log(w)+f)
        y[law+"_reset"]=lc+h
        y[law+"_history"]=y.history_logp+h
        assert np.isfinite(y[law+"_history"]).all()
        np.testing.assert_allclose(y[law+"_history"]-y[law+"_reset"],
                                   y.history_logp-y.reset_logp,atol=1e-10,rtol=0)
    checks=dict(theta=float(theta),laws=laws)
    event = (y.c>0).to_numpy()
    for name in ["reset","history"]:
        p=y[name+"_risk"].to_numpy()
        checks[name]=dict(auc=auc(event,p), interval=count_interval(p))
    checks["pair_scores"]={a:float(y[a].mean()) for a in
        ["full","poisson_reset","poisson_history","geometric_reset","geometric_history"]}
    return y,checks


def main():
    archive=json.loads((HERE/"bridge_results.json").read_text())
    raw=EMP/"raw/accidentalidad_carretaras.csv"
    assert sha(raw)==archive["raw_sha256"]
    data=pd.read_csv(raw,sep=";")
    data=data.loc[(data["AÑO"]>=2018)&(data.NOMBRE!="TOTAL")].copy()
    data=data.sort_values(["NOMBRE","AÑO"]).reset_index(drop=True)
    data["V"]=data.MUERTOS+data.HERIDOS
    scores=pd.read_csv(HERE/"bridge_scores.csv")
    years,result={},[]
    for params in archive["fits"]:
        y,stat=evaluate(data,params,scores)
        years[params["year"]]=stat
        result.append(y)
    joined=pd.concat(result)
    assert len(joined)==2477 and joined.index.nunique()==497
    joined.to_csv(HERE/"joint_scores.csv",float_format="%.15g")
    primary=paired(joined.poisson_history-joined.poisson_reset)
    assert abs(primary["mean"]-archive["pooled"]["mean_gain"])<1e-10
    mean_auc={key:float(np.mean([d[key]["auc"] for d in years.values()]))
              for key in ["reset","history"]}
    pooled=dict(update=primary,structure=paired(joined.poisson_reset-joined.full),
                both=paired(joined.poisson_history-joined.full),
                geometric_vs_poisson=paired(joined.geometric_history-joined.poisson_history),
                mean_annual_auc=mean_auc)
    # Descriptive check of the direction of revisions within the same risk band.
    bands=[]
    for lo,hi in zip([0,.2,.4,.6,.8],[.2,.4,.6,.8,1.]):
        keep=(joined.reset_risk>=lo)&((joined.reset_risk<hi)|(hi==1))
        for raised in [False,True]:
            group=joined[keep & ((joined.history_risk>joined.reset_risk)==raised)]
            bands.append(dict(lo=lo,hi=hi,raised=raised,n=len(group),
                           positive=int((group.c>0).sum()),observed=(group.c>0).mean(),
                           reset=group.reset_risk.mean(),history=group.history_risk.mean()))
    write_json(HERE/"joint_summary.json",dict(years=years,pooled=pooled,bands=bands))


if __name__=="__main__":
    main()

