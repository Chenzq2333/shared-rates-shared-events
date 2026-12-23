"""Fixed-design exact-likelihood study. Run from the project root."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json, csv, hashlib, time, platform, sys, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import scipy
from count_models import Kernel, fit, simulate, pgf, moment_diagnostic

ROOT=Path(__file__).resolve().parents[1]
SCENARIOS=[
 ('null_gamma','0',(1.,2.),2.,0.,'gamma'),
 ('partial_gamma','P',(1.,2.),2.,.4,'gamma'),
 ('full_gamma','I',(1.,2.),2.,1.,'gamma'),
 ('scaled_gamma','G',(1.,2.),2.,None,'gamma'),
 ('partial_lognormal','P',(1.,2.),2.,.4,'lognormal'),
 ('symmetric_partial','P',(2.,2.),2.,.4,'gamma')]
NS=[100,400,1600]; REPS=80; NTEST=2000
GRID=np.array([[0.,0.],[.25,.25],[.5,.5],[.25,.75],[.75,.25]])

def run_one(job):
 si,ni,rep=job
 name,true,lam,alpha,eta,mix=SCENARIOS[si];n=NS[ni]
 rng=np.random.default_rng(np.random.SeedSequence([20261028,si,ni,rep]))
 out={'scenario':name,'n':n,'rep':rep,'seed':[20261028,si,ni,rep],'fits':{},'failures':{}}
 train=simulate(rng,n,lam,alpha,true,baseline=1.,eta=eta,mixing=mix)
 test=simulate(rng,NTEST,lam,alpha,true,baseline=1.,eta=eta,mixing=mix)
 empirical=np.prod(GRID[:,None,:]**test[None,:,:],axis=-1).mean(axis=1)
 out['D']=moment_diagnostic(train);out['test_pgf']=empirical.tolist()
 try: sf=fit(train,'S')
 except Exception as e:
  out['failures']['shared']=repr(e);sf=None
 endpoints={}
 for model in ['0','I','G','P']:
  try:
   f=fit(train,model,shared_fit=sf,endpoint_fits=endpoints if model=='P' and len(endpoints)==2 else None)
   pred=Kernel(test,model).evaluate(f['rates'],f['alpha'])
   if not np.all(np.isfinite(pred)): raise FloatingPointError('Nonfinite held-out log probabilities')
   f['test_mean_logp']=float(pred.mean());f['test_se_conditional']=float(pred.std(ddof=1)/np.sqrt(NTEST))
   modelpgf=pgf(GRID,f['rates'],f['alpha'],model)
   f['pgf_squared_error']=float(np.mean((modelpgf-empirical)**2))
   f['predicted_pgf']=modelpgf.tolist()
   f['training_AIC']=float(2*(5 if model=='P' else 4)-2*f['loglik'])
   if model=='P': f['eta']=f['rates'][1];f['baseline']=sum(f['rates'][:2])
   if model in ['0','I']: endpoints[model]=f
   out['fits'][model]=f
  except Exception as e:out['failures'][model]=repr(e)
 return out

def summarize(records):
 rows=[]
 for name,*_ in SCENARIOS:
  for n in NS:
   block=[r for r in records if r['scenario']==name and r['n']==n]
   for model in ['0','I','G','P']:
    good=[r['fits'][model] for r in block if model in r['fits']]
    vals=np.array([f['test_mean_logp'] for f in good])
    pairs=[r['fits']['P']['test_mean_logp']-r['fits'][model]['test_mean_logp'] for r in block if 'P' in r['fits'] and model in r['fits']]
    row=dict(scenario=name,n=n,model=model,repetitions=len(block),finite=len(good),
     mean_test_logp=float(vals.mean()) if len(vals) else None,
     mcse_test_logp=float(vals.std(ddof=1)/np.sqrt(len(vals))) if len(vals)>1 else None,
     P_minus_model=float(np.mean(pairs)) if pairs else None,
     mcse_difference=float(np.std(pairs,ddof=1)/np.sqrt(len(pairs))) if len(pairs)>1 else None,
     paired_n=len(pairs),selected_optimizer_warnings=sum(not f['success'] for f in good),
     any_start_warnings=sum(any(not s['success'] for s in f['starts']) for f in good),
     shape_upper_bound=sum(f['shape_upper_bound'] for f in good),
     selected_boundary=sum(f['branch']!='finite_gamma' for f in good),
     mean_pgf_loss=float(np.mean([f['pgf_squared_error'] for f in good])) if good else None)
    if model=='P':
     et=np.array([f['eta'] for f in good]);target=next(s[4] for s in SCENARIOS if s[0]==name)
     row.update(mean_eta=float(et.mean()),sd_eta=float(et.std(ddof=1)),
                rmse_eta=float(np.sqrt(np.mean((et-target)**2))) if target is not None else None)
    rows.append(row)
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with (ROOT/'results/fitting_summary.csv').open('w') as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
 (ROOT/'results/fitting_summary.json').write_text(json.dumps(rows,indent=2))
 return rows

if __name__=='__main__':
 tic=time.perf_counter();outdir=ROOT/'results';outdir.mkdir(exist_ok=True)
 path=outdir/'fitting_runs.jsonl'
 records=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
 done={(r['scenario'],r['n'],r['rep']) for r in records}
 jobs=[(si,ni,rep) for si in range(len(SCENARIOS)) for ni in range(len(NS)) for rep in range(REPS)
       if (SCENARIOS[si][0],NS[ni],rep) not in done]
 with path.open('a',buffering=1) as f, ProcessPoolExecutor(max_workers=4) as pool:
  fs=[pool.submit(run_one,j) for j in jobs]
  for future in as_completed(fs):
   r=future.result();records.append(r);f.write(json.dumps(r)+'\n')
   if len(records)%80==0:print(f'{len(records)}/{len(SCENARIOS)*len(NS)*REPS} complete; {time.perf_counter()-tic:.1f}s',flush=True)
 summarize(records)
 meta={'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),
       'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'analysis/count_models.py']},
       'scenarios':SCENARIOS,'n':NS,'repetitions':REPS,'test_n':NTEST,'seconds_this_run':time.perf_counter()-tic,
       'completed':len(records),'failing_datasets':sum(bool(r['failures']) for r in records)}
 (outdir/'fitting_metadata.json').write_text(json.dumps(meta,indent=2))
 print(json.dumps(meta,indent=2),flush=True)
