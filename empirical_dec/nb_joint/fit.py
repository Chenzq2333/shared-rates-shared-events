"""Joint posterior for the road frequency, casualty marks and fallback probability."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(key,"1")
import argparse
import ctypes
import hashlib
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln

HERE=Path(__file__).resolve().parent
EMP=HERE.parent
sys.path.insert(0,str(EMP))
from empirical_analysis import design

NAMES=["crash_intercept","crash_length","crash_traffic","crash_CP","crash_CL",
       "fallback_victim_intercept","fallback_victim_length","fallback_victim_traffic",
       "fallback_victim_CP","fallback_victim_CL","log_b","log_alpha","log_theta","log_r","logit_epsilon"]
LOCATION=np.array([0.]*10+[np.log(.5),0.,np.log(.5),0.])
SCALE=np.array([1.5]*10+[1.25,1.25,1.,1.25])
MODEL_SIZES={"nb_mixture":15,"full_only":12}
RAW_DIGEST="859ea0f1d72565809bab0383011c6ad9720cf15a8b33fe46544e0f2bd3094ad4"

def load_roads():
    raw=EMP/"raw/accidentalidad_carretaras.csv"
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==RAW_DIGEST
    data=pd.read_csv(raw,sep=";")
    split=pd.read_csv(EMP/"data_2023_with_split.csv")
    tr=set(split.loc[split.split=="train","NOMBRE"])
    te=set(split.loc[split.split=="test","NOMBRE"])
    assert len(tr)==348 and len(te)==150 and not tr&te
    train=data[(data["AÑO"]==2023)&data.NOMBRE.isin(tr)].copy()
    panels=[data[(data["AÑO"]==y)&data.NOMBRE.isin(te)].copy() for y in [2023,2022,2021,2020]]
    assert len(train)==len(tr) and [len(x) for x in panels]==[150,150,150,149]
    roads=pd.concat([train]+panels,ignore_index=True)
    _,z,info=design(train,roads,True)
    reference=float((train["LONG."]*train.IMD).mean())
    exposure=(roads["LONG."]*roads.IMD).to_numpy()/reference
    counts=np.column_stack((roads.ACV,roads.MUERTOS+roads.HERIDOS)).astype(np.int32)
    assert (counts>=0).all() and (exposure>0).all()
    return roads,z,exposure,counts,dict(columns=info["columns"],centers=np.asarray(info["log_covariate_training_center"]).tolist(),
        exposure_reference=reference,training_count=len(train))

def compile_kernel(outdir):
    target=Path(outdir)/"road_kernel.so"
    subprocess.run([os.environ.get("CXX","c++"),"-std=c++11","-O3","-fPIC","-shared",
                    str(HERE/"road_kernel.cpp"),"-o",str(target)],check=True)
    handle=ctypes.CDLL(str(target))
    dptr=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    iptr=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
    fn=handle.road_loglik
    fn.argtypes=[ctypes.c_int,ctypes.c_int,dptr,dptr,iptr,dptr,dptr,ctypes.c_int,ctypes.c_void_p]
    fn.restype=ctypes.c_double
    return fn

class Likelihood:
    def __init__(self,fn,z,e,x):
        self.fn=fn
        self.z=np.ascontiguousarray(z,dtype=np.float64); self.e=np.ascontiguousarray(e,dtype=np.float64)
        self.x=np.ascontiguousarray(x,dtype=np.int32)
        self.n=len(x); self.maximum=int(x.sum(axis=1).max())
        self.log_fact=np.ascontiguousarray(gammaln(np.arange(self.maximum+1)+1.))
    def calc(self,pars,model,rows=None):
        pars=np.ascontiguousarray(pars,dtype=float)
        if model=="full_only":
            pars=np.concatenate((pars,[np.log(.5),0.,-4.]))
        outptr=rows.ctypes.data if rows is not None else None
        return self.fn(self.n,self.maximum,self.z,self.e,self.x,self.log_fact,pars,int(model=="full_only"),outptr)
    def posterior(self,pars,model):
        k=min(len(pars),14)
        # These are priors on the coordinates we sample. Include the logit
        # Jacobian for a Beta(1,99) prior specified on the probability scale.
        lp=-.5*np.sum(((pars[:k]-LOCATION[:k])/SCALE[:k])**2)
        if model=="nb_mixture":
            t=pars[-1]
            lp-=np.logaddexp(0.,-t)+99*np.logaddexp(0.,t)
        return lp+self.calc(pars,model)

def start_point(model):
    fit=json.loads((EMP/"exposure/results/overlapping_victims_fixed.json").read_text())["marginal_fit"]
    start=np.r_[np.array(fit["beta"]).T.ravel(),np.log(fit["b"]),np.log(fit["alpha"])]
    return start if model=="full_only" else np.r_[start,np.log(.45),0.,-4.6]

def mode_metric(kernel,model):
    start=start_point(model); d=len(start)
    objective=lambda q:-kernel.posterior(q,model)
    guesses=[start,start*.45]
    attempts=[minimize(objective,x,method="L-BFGS-B",options={"maxiter":800,"ftol":1.e-12,"gtol":1.e-5}) for x in guesses]
    chosen=min(attempts,key=lambda a:a.fun)
    q=chosen.x
    step=.001; hess=np.empty((d,d)); unit=np.eye(d)*step; base=objective(q)
    for i in range(d):
        hess[i,i]=(objective(q+unit[i])+objective(q-unit[i])-2*base)/step**2
        for j in range(i):
            hess[i,j]=hess[j,i]=(objective(q+unit[i]+unit[j])+objective(q-unit[i]-unit[j])
                -objective(q+unit[i]-unit[j])-objective(q-unit[i]+unit[j]))/(4*step**2)
    eig,vec=np.linalg.eigh(hess)
    cov=(vec*(1./np.maximum(eig,.05)))@vec.T
    return q,cov,dict(logpost_modes=[float(-a.fun) for a in attempts],
        successful_starts=[bool(a.success) for a in attempts],metric_eigen_min=eig[0],metric_eigen_max=eig[-1])

def sample_stage(kernel,model,initial,center,cov,n,keep,seed):
    d=len(center); chol=np.linalg.cholesky(cov+1.e-9*np.eye(d))
    # Independence-t and Gaussian random-walk kernels individually preserve
    # the target. The proposal center and covariance are fixed within a stage.
    inv=np.linalg.inv(chol)
    def logt(x):
        v=inv@(x-center)
        return -.5*(d+7)*np.log1p(v@v/7)
    rng=np.random.default_rng(seed)
    state=np.copy(initial); target=kernel.posterior(state,model)
    samples=[]; accept=np.zeros(2,int); proposed=np.zeros(2,int)
    for iteration in range(n):
        kind=int(rng.random()<.45)
        noise=chol@rng.standard_normal(d)
        if kind:
            candidate=center+noise*np.sqrt(7/rng.chisquare(7))
            correction=logt(state)-logt(candidate)
        else:
            candidate=state+noise*(2.15/np.sqrt(d))
            correction=0.
        proposed[kind]+=1
        proposal=kernel.posterior(candidate,model)
        if np.log(rng.random())<proposal-target+correction:
            state=candidate; target=proposal; accept[kind]+=1
        if (iteration+1)%keep==0: samples.append(state.copy())
    return np.array(samples),(accept/proposed).tolist()

def fit_model(kern,model,seed,n=20000,nwarm=4000,thin=4):
    q,cov,info=mode_metric(kern,model); rng=np.random.default_rng(seed)
    chol=np.linalg.cholesky(cov)
    states=[q+1.4*chol@rng.normal(size=len(q)) for _ in range(4)]
    def run(states,center,metric,nstep,skip,offset):
        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(lambda j:sample_stage(kern,model,states[j],center,metric,nstep,skip,seed+offset+997*j), range(4)))
    # Two warmup stages only. The four production chains use independent
    # streams and one common fixed metric learned before retained simulation.
    pilot=run(states,q,cov,nwarm,4,10)
    warm=np.concatenate([x[0][len(x[0])//2:] for x in pilot]); metric=.90*np.cov(warm.T)+.10*cov
    pilot=run([x[0][-1] for x in pilot],warm.mean(0),metric,nwarm,4,10000)
    warm=np.concatenate([x[0][len(x[0])//2:] for x in pilot]); metric=.97*np.cov(warm.T)+.03*cov
    prod=run([x[0][-1] for x in pilot],warm.mean(0),metric,n,thin,20000)
    info.update(production_acceptance_RW_and_t=[x[1] for x in prod],seed=seed,
                warmup_per_chain=2*nwarm,production_per_chain=n,thin=thin)
    return np.stack([x[0] for x in prod]),info

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--iterations",type=int,default=24000); parser.add_argument("--warmup-stage",type=int,default=4000)
    args=parser.parse_args()
    _,z,e,x,design_info=load_roads()
    info={"source_sha256":RAW_DIGEST,"design":design_info}
    with tempfile.TemporaryDirectory() as td:
        fn=compile_kernel(td); kernel=Likelihood(fn,z[:348],e[:348],x[:348]); arrays={}
        for j,model in enumerate(MODEL_SIZES):
            draws,results=fit_model(kernel,model,20261209+j*100000,args.iterations,args.warmup_stage)
            arrays[model]=draws; info[model]=results
            print(model,draws.shape,results,flush=True)
        np.savez_compressed(HERE/"draws.npz",**arrays)
    (HERE/"sampler.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")

if __name__=="__main__": main()
