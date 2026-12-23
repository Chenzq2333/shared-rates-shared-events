"""Posterior diagnostics and frozen road-year predictions; run after fit.py."""
import json
import tempfile
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata, norm, nbinom, poisson
from fit import HERE,EMP,NAMES,MODEL_SIZES,load_roads,compile_kernel,Likelihood,start_point


def rhat(values):
    within=values.var(axis=1,ddof=1).mean()
    return float(np.sqrt((values.shape[1]-1)/values.shape[1]+np.var(values.mean(axis=1),ddof=1)/within))


def ess(values):
    m,n=values.shape
    means=values.mean(axis=1,keepdims=True)
    f=np.fft.rfft(values-means,n=2*n,axis=1)
    ac=np.fft.irfft(f*np.conjugate(f),n=2*n,axis=1)[:,:n].mean(axis=0)/n
    within=ac[0]*n/(n-1)
    var_plus=(n-1)*within/n+n*np.var(means[:,0],ddof=1)/n
    rho=1.-(within-ac)/var_plus;rho[0]=1.
    pairs=rho[::2]+rho[1::2]
    nonpositive=np.flatnonzero(pairs<=0)
    last=int(nonpositive[0]) if len(nonpositive) else len(pairs)
    tau=-1.+2*np.minimum.accumulate(pairs[:last]).sum()
    return float(m*n/max(1.,tau))


def diagnostics(chains):
    def scores(values):
        ranks=rankdata(values).reshape(values.shape)
        return norm.ppf((ranks-3/8)/(values.size+1/4))
    m,n,d=chains.shape
    assert n%4==0
    split=np.concatenate((chains[:,:n//2,:],chains[:,n//2:,:]))
    out={}
    for j in range(d):
        x=split[:,:,j]; z=scores(x)
        q=np.quantile(x,[.05,.95])
        out[NAMES[j]]=dict(rank_folded_split_rhat=max(rhat(z),rhat(scores(abs(x-np.median(x))))),
                         bulk_ess=ess(z),tail_ess=min(ess((x<=q[0]).astype(float)),ess((x>=q[1]).astype(float))))
    return out


def parameter_table(draws):
    cols=draws.reshape(-1,draws.shape[-1]).copy()
    names=NAMES[:cols.shape[1]]
    out={}
    for j,tag in enumerate(names):
        v=cols[:,j]
        if tag.startswith("log_"): tag=tag[4:];v=np.exp(v)
        elif tag=="logit_epsilon": tag="epsilon";v=expit(v)
        out[tag]={"mean":float(v.mean()),"median":float(np.median(v)),"q025":float(np.quantile(v,.025)),
                  "q975":float(np.quantile(v,.975))}
    return out


def benchmark(kernel,roads):
    train=pd.read_csv(EMP/"robust_recording/training.csv").assign(year=2023)
    test=pd.read_csv(EMP/"robust_recording/predictions.csv")
    old=pd.concat((train,test)).set_index(["year","road"]).loc[list(zip(roads["AÑO"],roads.NOMBRE))]
    params=start_point("nb_mixture")
    theta=216/485; params[12:]=[np.log(theta),0.,-4.6]
    buf=np.empty((kernel.n,4));kernel.calc(params,"nb_mixture",buf)
    c,v=kernel.x.T;valid=(c>0)&(v>=c);extra=v[valid]-c[valid]
    mn=old.marked_logp.to_numpy(copy=True)
    mn[valid]+=nbinom.logpmf(extra,c[valid],1/(1+theta))-poisson.logpmf(extra,c[valid]*theta)
    finite=np.isfinite(mn)
    np.testing.assert_equal(finite,np.isfinite(buf[:,0]))
    a=float(np.max(abs(mn[finite]-buf[finite,0])))
    b=float(np.max(abs(old.full_logp.to_numpy()-buf[:,1])))
    assert max(a,b)<1.e-10
    return old,dict(geometric_logp_max_abs_error=a,full_sharing_logp_max_abs_error=b,rows=kernel.n)


def aggregate(kernel,samples,model):
    m,ndraw,d=samples.shape; n=kernel.n
    # Per-chain means allow a direct Monte Carlo uncertainty check for scores.
    p=np.zeros((m,n)); zprob=np.zeros_like(p); part=np.zeros_like(p); training=np.zeros((m,348))
    off=np.zeros_like(p); rho_sq=np.zeros_like(p)
    buf=np.empty((n,4)); sensitivity={}
    if model=="nb_mixture":
        # Direct importance tilts of the fitted prior (unchanged likelihood).
        strong=np.exp(100*np.log1p(-expit(samples[:,:,-1])))
        weak=np.exp(-50*np.log1p(-expit(samples[:,:,-1])))
        for label,w in [("beta_1_199",strong),("beta_1_49",weak)]:
            sensitivity[label]=dict(weights=w,masses=np.zeros(n),fallback=np.zeros(n))
    for ci,chain in enumerate(samples):
        rng=np.random.default_rng(1200926+ci)
        for j,q in enumerate(chain):
            kernel.calc(q,model,buf)
            if model=="full_only":
                p[ci]+=np.exp(buf[:,1]);zprob[ci]+=np.exp(buf[:,3])
                continue
            w=expit(q[-1]);joint=np.exp(buf[:,2]);fallback=w*np.exp(buf[:,1])
            p[ci]+=joint;part[ci]+=fallback
            training[ci]+=np.exp(np.log(w)+buf[:348,1]-buf[:348,2])
            zprob[ci]+=np.exp(buf[:,3])
            for sc in sensitivity.values():
                sc["masses"]+=sc["weights"][ci,j]*joint
                sc["fallback"]+=sc["weights"][ci,j]*fallback
            # A variance-reduced predictive estimate of off-rule probability:
            # simulate private counts from the fallback, integrate R=0 exactly.
            a=np.exp(q[11]);tau=rng.gamma(a,1./a,n)
            y1=rng.poisson(tau*np.exp(kernel.z@q[:5]));y2=rng.poisson(tau*np.exp(kernel.z@q[5:10]))
            inc=w*((y2<y1)+((y1==0)&(y2>0))*np.exp(-np.exp(q[10])*kernel.e))
            off[ci]+=inc;rho_sq[ci]+=inc**2
    result={"p":p/ndraw,"p00":zprob/ndraw}
    if model=="nb_mixture":
        result.update(fallback=part/ndraw,train_alloc=training/ndraw,
                      off_rule=off/ndraw,off_rule_second_moment=rho_sq/ndraw)
        for sc in sensitivity.values():
            sc["masses"]/=sc["weights"].sum();sc["fallback"]/=sc["weights"].sum()
    return result,sensitivity


def score_pair(a,b):
    x=np.asarray(a)-np.asarray(b)
    return {"gain":float(x.mean()),"paired_road_se":float(x.std(ddof=1)/np.sqrt(len(x)))}

def main():
    roads,z,e,x,info=load_roads(); samples=np.load(HERE/"draws.npz")
    result={"diagnostics":{},"parameters":{},"years":{},"prior_sensitivity":{}}
    with tempfile.TemporaryDirectory() as td:
        kern=Likelihood(compile_kernel(td),z,e,x)
        old,result["kernel_check"]=benchmark(kern,roads)
        pred={}
        for model in MODEL_SIZES:
            result["diagnostics"][model]=diagnostics(samples[model])
            result["parameters"][model]=parameter_table(samples[model])
            pred[model],sens=aggregate(kern,samples[model],model)
            if model=="nb_mixture": scenarios=sens
    mix,full=pred["nb_mixture"],pred["full_only"]
    primary_p=mix["p"].mean(axis=0)
    assert np.all(primary_p>0)
    frame=pd.DataFrame(dict(year=roads["AÑO"],road=roads.NOMBRE,sample=["training"]*348+["evaluation"]*(len(roads)-348),
        crashes=x[:,0],casualties=x[:,1],mixture_logp=np.log(primary_p),
        full_bayes_logp=np.log(full["p"].mean(axis=0)),frozen_full_logp=old.full_logp.to_numpy(),
        frozen_poisson_mixture_logp=old.robust_logp.to_numpy(),
        mixture_p00=mix["p00"].mean(axis=0),full_bayes_p00=full["p00"].mean(axis=0),
        mixture_offrule_probability_mc=mix["off_rule"].mean(axis=0)))
    allocation=mix["fallback"].mean(axis=0)/primary_p
    allocation[:348]=mix["train_alloc"].mean(axis=0)
    frame["fallback_allocation"]=np.clip(allocation,0,1)
    train=frame.iloc[:348];test=frame.iloc[348:]
    for yr,g in test.groupby("year",sort=False):
        idx=g.index.to_numpy();observed=(g.crashes==0)&(g.casualties==0)
        d=(np.log(mix["p"][:,idx])-np.log(full["p"][:,idx])).mean(axis=1)
        off_chain=mix["off_rule"][:,idx].mean(axis=1)
        result["years"][str(yr)]=dict(n=len(g),observed_off_rule=int(((g.casualties<g.crashes)|((g.crashes==0)&(g.casualties>0))).sum()),
            mixture_logp=g.mixture_logp.mean(),full_bayes_logp=g.full_bayes_logp.mean(),
            vs_full_bayes=score_pair(g.mixture_logp,g.full_bayes_logp),vs_frozen_full=score_pair(g.mixture_logp,g.frozen_full_logp),
            vs_frozen_poisson_mixture=score_pair(g.mixture_logp,g.frozen_poisson_mixture_logp),chain_mcse_gain_full_bayes=d.std(ddof=1)/np.sqrt(len(d)),
            joint_zero_predicted=g.mixture_p00.mean(),joint_zero_observed=observed.mean(),joint_zero_brier=((g.mixture_p00-observed)**2).mean(),
            predicted_off_rule=g.mixture_offrule_probability_mc.mean(),off_rule_chain_mcse=off_chain.std(ddof=1)/np.sqrt(len(off_chain)))
    result["selected_allocations"]=frame.loc[((frame.year==2023)&frame.road.isin(["SO-920","CL-605"]))|
        ((frame.year==2021)&(frame.road=="SG-222"))|((frame.year==2020)&(frame.road=="A-601")),
        ["year","road","sample","crashes","casualties","fallback_allocation","mixture_logp"]].to_dict("records")
    result["above_half"]=frame.loc[frame.fallback_allocation>.5,["year","road","sample","crashes","casualties","fallback_allocation"]].to_dict("records")
    result["expected_fallback_training_labels"]=float(train.fallback_allocation.sum())
    for label,sc in scenarios.items():
        w=sc["weights"]; size=w.sum()**2/(w*w).sum(); eps=expit(samples["nb_mixture"][:,:,-1])
        zeta=sc["masses"]
        result["prior_sensitivity"][label]=dict(kish_draw_ess=float(size),
           mean_epsilon=float((w*eps).sum()/w.sum()),
           year_logp={str(y):float(np.log(zeta[g.index]).mean()) for y,g in test.groupby("year",sort=False)})
    frame.to_csv(HERE/"road_posteriors.csv",index=False,float_format="%.11g")
    (HERE/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__": main()
