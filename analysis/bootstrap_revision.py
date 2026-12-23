"""Frozen post-hoc Gamma-null bootstrap revision; see SIMULATIONS.md.

python3 analysis/bootstrap_revision.py --workers 2
python3 analysis/bootstrap_revision.py --from-archive
python3 analysis/bootstrap_revision.py --smoke --workers 2

No original result or model implementation is modified. Independent per-sample
streams make the production result independent of multiprocessing order.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import platform
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import numpy as np
import scipy
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from count_models import fit, simulate, moment_diagnostic
from power_study import batch_diagnostic, independent_validation, wilson

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'analysis/SIMULATIONS.md'
SEED, REPS, BOOTS, LEVEL = 20261103, 400, 399, .05
METHODS = ['sandwich_wald','null_se_wald','studentized_bootstrap','positive_part_bootstrap']
LABELS = ['Sandwich Wald','Null-SE Wald','Studentized bootstrap','Positive-part bootstrap']
PAIRS = [(2,0),(3,0),(3,2),(1,0)]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean_json(value):
    if isinstance(value,dict): return {str(k):clean_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean_json(v) for v in value]
    if isinstance(value,np.ndarray): return clean_json(value.tolist())
    if isinstance(value,(np.integer,)): return int(value)
    if isinstance(value,(np.bool_,)): return bool(value)
    if isinstance(value,(float,np.floating)):
        return float(value) if np.isfinite(value) else ('Infinity' if value>0 else '-Infinity' if value<0 else None)
    return value


def write_json(path,value):
    Path(path).write_text(json.dumps(clean_json(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def cells():
    out=[]
    for regime,lam,alpha in [('main',[1.,2.],2.),('symmetric',[2.,2.],2.),('weak',[1.,2.],10.)]:
        for n in [100,400]:
            for eta in [0.,.3]:
                out.append(dict(regime=regime,lambdas=lam,alpha=alpha,b=1.,n=n,eta=eta,mixing='gamma'))
    for n in [100,400]:
        out.append(dict(regime='main',lambdas=[1.,2.],alpha=2.,b=1.,n=n,eta=0.,mixing='lognormal'))
    for i,cfg in enumerate(out): cfg.update(cell_id=f'cell_{i:02d}',cell_index=i)
    assert len(out)==14
    return out


def statistics(x):
    """Both extended and original diagnostics; x is (replicate,n,2)."""
    d=batch_diagnostic(x)
    mu=x.mean(axis=1)
    u=x-mu[:,None,:]
    cov=np.mean(u[:,:,0]*u[:,:,1],axis=1)
    d['T_plus']=np.sqrt(x.shape[1])*(cov-np.sqrt(np.maximum(d['delta1'],0)*np.maximum(d['delta2'],0)))
    d['T_student']=np.full(len(x),-np.inf)
    valid=d['valid_sandwich']
    d['T_student'][valid]=d['D'][valid]/d['se_sandwich'][valid]
    d['mean1'],d['mean2'],d['covariance']=mu[:,0],mu[:,1],cov
    return d


def bootstrap_samples(rng,n,b,lam,alpha,B):
    if np.isinf(alpha): tau=np.ones((B,n))
    else: tau=rng.gamma(alpha,1/alpha,(B,n))
    y=rng.poisson(tau[:,:,None]*np.asarray(lam)[None,None,:])
    return y+rng.poisson(b,(B,n,2))


def validation():
    v=independent_validation()
    rng=np.random.default_rng(951177)
    x=simulate(rng,400,[1.,2.],2.,'P',baseline=1.,eta=.3)
    d=statistics(x[None,:,:])
    reference=moment_diagnostic(x)['pairs'][0]
    assert reference['valid']
    assert abs(d['T_student'][0]-reference['z'])<1e-12
    assert abs(d['T_plus'][0]-20*reference['D'])<1e-12
    bad=np.array([[[0,0],[1,1],[0,1],[1,0]]])
    bd=statistics(bad)
    assert bd['nonpositive_delta'][0]
    assert np.isneginf(bd['T_student'][0]) and np.isfinite(bd['T_plus'][0])
    # With 399 draws, the plus-one .05 threshold permits at most 19 exceedances.
    assert (1+19)/400<=.05 and (1+20)/400>.05
    v.update(positive_part_agrees_on_interior=True,invalid_studentized_is_negative_infinity=True,
             positive_part_finite_on_invalid_example=True,plus_one_threshold_checked=True)
    return v


def run_cell(cfg,reps,B,seed,outdir):
    started=time.perf_counter()
    outdir=Path(outdir)
    num_names=['D','se_sandwich','se_null','delta1','delta2','T_plus','T_student',
               'mean1','mean2','covariance','p_student','p_plus','fit_seconds','bootstrap_seconds',
               'fit_b','fit_lambda1','fit_lambda2','fit_alpha','fit_loglik','bootstrap_invalid_rate']
    data={k:np.full(reps,np.nan) for k in num_names}
    bool_names=['nonpositive_delta','valid_sandwich','valid_null','fit_failed','bootstrap_failed',
                'selected_optimizer_warning','any_start_warning','python_warning','shape_upper_bound',
                'poisson_boundary','zero_baseline_boundary','near_zero_rate']
    data.update({k:np.zeros(reps,bool) for k in bool_names})
    data['reject']=np.zeros((reps,4),bool)
    data['bootstrap_T_plus']=np.full((reps,B),np.nan)
    data['bootstrap_T_student']=np.full((reps,B),np.nan)
    fit_records=[]
    for r in range(reps):
        obs_rng=np.random.default_rng(np.random.SeedSequence(seed,spawn_key=(cfg['cell_index'],r,0)))
        boot_rng=np.random.default_rng(np.random.SeedSequence(seed,spawn_key=(cfg['cell_index'],r,1)))
        x=simulate(obs_rng,cfg['n'],cfg['lambdas'],cfg['alpha'],'P',baseline=cfg['b'],eta=cfg['eta'],mixing=cfg['mixing'])
        diag=statistics(x[None,:,:])
        for key in num_names+bool_names:
            if key in diag: data[key][r]=diag[key][0]
        data['reject'][r,0]=diag['reject_sandwich'][0]
        data['reject'][r,1]=diag['reject_null'][0]
        data['p_student'][r]=data['p_plus'][r]=1.
        record={'replication':r,'cell_id':cfg['cell_id']}
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                fitted=fit(x,'0')
            record['fit']=fitted
            record['warnings']=[str(w.message) for w in caught]
            data['python_warning'][r]=bool(caught)
            data['fit_seconds'][r]=fitted['seconds']
            rates=np.asarray(fitted['rates'],float)
            alpha=float(fitted['alpha'])
            selected_ok=bool(fitted['success'])
            finite_ok=np.all(np.isfinite(rates)) and np.all(rates>=0) and np.isfinite(fitted['loglik']) and (np.isinf(alpha) or (np.isfinite(alpha) and alpha>0))
            data['selected_optimizer_warning'][r]=not selected_ok
            data['any_start_warning'][r]=any(not s['success'] for s in fitted['starts'])
            data['shape_upper_bound'][r]=bool(fitted.get('shape_upper_bound',False))
            data['poisson_boundary'][r]=bool(np.isinf(alpha))
            data['zero_baseline_boundary'][r]=fitted['branch']=='zero_baseline_boundary'
            data['near_zero_rate'][r]=bool(np.any(rates<1e-6))
            data['fit_b'][r],data['fit_lambda1'][r],data['fit_lambda2'][r]=rates
            data['fit_alpha'][r],data['fit_loglik'][r]=alpha,fitted['loglik']
            if not selected_ok or not finite_ok:
                data['fit_failed'][r]=True
                record['failure']='Selected null fit unsuccessful or nonfinite.'
                fit_records.append(record)
                continue
        except Exception as exc:
            data['fit_failed'][r]=True
            record['failure']=repr(exc)
            fit_records.append(record)
            continue
        try:
            bt=time.perf_counter()
            samples=bootstrap_samples(boot_rng,cfg['n'],rates[0],rates[1:],alpha,B)
            bd=statistics(samples)
            tp,ts=bd['T_plus'],bd['T_student']
            if not np.all(np.isfinite(tp)) or np.any(np.isnan(ts)):
                raise FloatingPointError('Nonfinite extended bootstrap statistic.')
            data['bootstrap_T_plus'][r]=tp
            data['bootstrap_T_student'][r]=ts
            data['bootstrap_invalid_rate'][r]=np.mean(~bd['valid_sandwich'])
            data['p_plus'][r]=(1+np.sum(tp>=diag['T_plus'][0]))/(B+1)
            if diag['valid_sandwich'][0]:
                data['p_student'][r]=(1+np.sum(ts>=diag['T_student'][0]))/(B+1)
            data['reject'][r,2]=data['p_student'][r]<=LEVEL
            data['reject'][r,3]=data['p_plus'][r]<=LEVEL
            data['bootstrap_seconds'][r]=time.perf_counter()-bt
        except Exception as exc:
            data['bootstrap_failed'][r]=True
            data['p_student'][r]=data['p_plus'][r]=1.
            data['reject'][r,2:]=False
            record['bootstrap_failure']=repr(exc)
        fit_records.append(record)
    np.savez_compressed(outdir/f'bootstrap_revision_{cfg["cell_id"]}.npz',**data)
    with (outdir/f'bootstrap_revision_{cfg["cell_id"]}_fits.jsonl').open('w') as f:
        for record in fit_records: f.write(json.dumps(clean_json(record),ensure_ascii=False,allow_nan=False)+'\n')
    return {'cell_id':cfg['cell_id'],'elapsed_seconds':time.perf_counter()-started,
            'fit_failures':int(data['fit_failed'].sum()),'rejections':data['reject'].sum(axis=0).tolist()}


def finite_mean(x):
    z=np.asarray(x);z=z[np.isfinite(z)]
    return float(z.mean()) if len(z) else None


def aggregate(configs,outdir,reps,B):
    outdir=Path(outdir)
    summary,paired,diagnostics=[],[],[]
    for cfg in configs:
        with np.load(outdir/f'bootstrap_revision_{cfg["cell_id"]}.npz',allow_pickle=False) as arch:
            data={k:arch[k] for k in arch.files}
        base={k:v for k,v in cfg.items() if k!='lambdas'}
        base.update(lambda1=cfg['lambdas'][0],lambda2=cfg['lambdas'][1],replications=reps,bootstrap_samples=B)
        for j,method in enumerate(METHODS):
            count=int(data['reject'][:,j].sum());lo,hi=wilson(count,reps)
            summary.append({**base,'method':method,'rejections':count,'rejection_rate':count/reps,
                            'mcse':float(np.sqrt(count/reps*(1-count/reps)/reps)), 'mc_low':lo,'mc_high':hi})
        for j,k in PAIRS:
            diff=data['reject'][:,j].astype(int)-data['reject'][:,k].astype(int)
            avg,se=float(diff.mean()),float(diff.std(ddof=1)/np.sqrt(reps))
            paired.append({**base,'method_A':METHODS[j],'method_B':METHODS[k],
                           'paired_difference':avg,'mcse':se,'mc_low':avg-1.96*se,'mc_high':avg+1.96*se,
                           'A_only':int(np.sum(diff==1)),'B_only':int(np.sum(diff==-1))})
        dr={**base}
        flags=['nonpositive_delta','fit_failed','bootstrap_failed','selected_optimizer_warning','any_start_warning',
               'python_warning','shape_upper_bound','poisson_boundary','zero_baseline_boundary','near_zero_rate']
        for flag in flags:
            count=int(data[flag].sum());lo,hi=wilson(count,reps)
            dr.update({flag+'_count':count,flag+'_rate':count/reps,flag+'_mc_low':lo,flag+'_mc_high':hi})
        for key in ['D','se_sandwich','se_null','T_plus','fit_seconds','bootstrap_seconds','fit_b','fit_lambda1','fit_lambda2','bootstrap_invalid_rate']:
            dr[key+'_mean_finite']=finite_mean(data[key])
        valid=np.isfinite(data['D'])
        dr['D_sd_given_valid']=float(data['D'][valid].std(ddof=1)) if valid.sum()>1 else None
        dr['D_valid_count']=int(valid.sum())
        dr['fit_alpha_mean_finite']=finite_mean(data['fit_alpha'])
        dr['fit_alpha_median_finite']=float(np.median(data['fit_alpha'][np.isfinite(data['fit_alpha'])])) if np.any(np.isfinite(data['fit_alpha'])) else None
        dr['successful_bootstrap_count']=int(np.sum(~data['fit_failed']&~data['bootstrap_failed']))
        # These diagnostic strata are reported with their own denominators,
        # and never replace the unconditional rejection rates above.
        for flag in ['nonpositive_delta','poisson_boundary','shape_upper_bound','zero_baseline_boundary']:
            subset=data[flag]
            dr[flag+'_plus_rejections']=int(data['reject'][subset,3].sum())
        diagnostics.append(dr)
    for suffix,rows in [('summary',summary),('paired',paired),('diagnostics',diagnostics)]:
        with (outdir/f'bootstrap_revision_{suffix}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(outdir/'bootstrap_revision_results.json',{'summary':summary,'paired':paired,'diagnostics':diagnostics})
    return summary,paired,diagnostics


def plot(summary,diagnostics,outpath):
    colors=['#777777','#be7a19','#387eab','#c4354e']
    markers=['o','s','^','D']
    fig,axes=plt.subplots(2,4,figsize=(12.5,6.2),sharey='row')
    for col,(regime,mixing,title) in enumerate([('main','gamma','Gamma: main'),('symmetric','gamma','Gamma: symmetric'),
                                               ('weak','gamma','Gamma: weak dispersion'),('main','lognormal','Lognormal: misspecified null')]):
        for row,eta in enumerate([0.,.3]):
            ax=axes[row,col]
            ax.set_title(title if row==0 else ('Power, $\\eta=0.3$' if mixing=='gamma' else 'Nonpositive excess variances'))
            if row==1 and mixing=='lognormal':
                for mi,(reg,mix,label) in enumerate([('main','gamma','Gamma main'),('symmetric','gamma','Gamma symmetric'),('weak','gamma','Gamma weak'),('main','lognormal','Lognormal main')]):
                    ds=sorted([r for r in diagnostics if r['regime']==reg and r['mixing']==mix and r['eta']==0],key=lambda r:r['n'])
                    ax.plot([0,1],[r['nonpositive_delta_rate'] for r in ds],color=colors[mi],marker=markers[mi],label=label)
                ax.set_ylim(0,1)
                ax.legend(fontsize=7,loc='upper right')
            else:
                for j,method in enumerate(METHODS):
                    rows=sorted([r for r in summary if r['regime']==regime and r['mixing']==mixing and r['eta']==eta and r['method']==method],key=lambda r:r['n'])
                    if not rows: continue
                    y=np.array([r['rejection_rate'] for r in rows]);lo=np.array([r['mc_low'] for r in rows]);hi=np.array([r['mc_high'] for r in rows])
                    xx=np.arange(len(rows))+(j-1.5)*.045
                    ax.errorbar(xx,y,yerr=np.vstack([y-lo,hi-y]),color=colors[j],marker=markers[j],capsize=2,lw=1.1,ms=4,label=LABELS[j])
                if row==0: ax.axhline(.05,color='black',lw=.8,ls='--')
            ax.set_xticks([0,1],['100','400']);ax.set_xlim(-.2,1.2)
            ax.grid(axis='y',alpha=.2)
            if row==1: ax.set_xlabel('Sample size')
    axes[0,0].set_ylabel('Null rejection rate')
    axes[1,0].set_ylabel('Rejection / invalid rate')
    axes[0,0].set_ylim(0,max(.18,max(r['mc_high'] for r in summary if r['eta']==0)*1.06))
    axes[1,0].set_ylim(0,1)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc='lower center',bbox_to_anchor=(.5,.012),frameon=False)
    fig.suptitle('Fitted-Gamma null bootstrap: calibration and detection',fontsize=13,y=.985)
    fig.text(.5,.071,'400 data sets per cell; 399 bootstrap samples per data set; intervals show 95% Monte Carlo uncertainty.',ha='center',fontsize=8)
    fig.subplots_adjust(left=.065,right=.99,top=.90,bottom=.17,wspace=.18,hspace=.34)
    fig.savefig(outpath.with_suffix('.pdf'))
    fig.savefig(outpath.with_suffix('.png'),dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--from-archive',action='store_true')
    args=parser.parse_args()
    if not 1<=args.workers<=2: raise ValueError('The frozen resource limit is two workers.')
    reps,B,seed=(2,19,2026110301) if args.smoke else (REPS,BOOTS,SEED)
    outdir=ROOT/'tmp/bootstrap_revision_smoke' if args.smoke else ROOT/'results'
    outdir.mkdir(parents=True,exist_ok=True)
    figdir=outdir if args.smoke else ROOT/'figures';figdir.mkdir(parents=True,exist_ok=True)
    configs=cells();started=time.perf_counter()
    if not args.from_archive:
        checks=validation();write_json(outdir/'bootstrap_revision_validation.json',checks)
        hashes={'script':digest(__file__),'protocol':digest(PROTOCOL),'count_models':digest(ROOT/'analysis/count_models.py'),
                'power_study':digest(ROOT/'analysis/power_study.py')}
        metadata={'status':'running','started_utc':datetime.now(timezone.utc).isoformat(),'seed':seed,
                  'replications':reps,'bootstrap_samples':B,'workers':args.workers,'smoke':args.smoke,'cells':configs,
                  'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
                              'matplotlib':matplotlib.__version__},'source_sha256':hashes,
                  'thread_environment':{k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']}}
        write_json(outdir/'bootstrap_revision_metadata.json',metadata)
        completions=[]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs={pool.submit(run_cell,cfg,reps,B,seed,str(outdir)):cfg for cfg in configs}
            for future in as_completed(jobs):
                record=future.result();completions.append(record)
                print(json.dumps(record),flush=True)
        metadata.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat(),
                        elapsed_seconds=time.perf_counter()-started,cell_completion=completions)
        assert hashes['count_models']==digest(ROOT/'analysis/count_models.py'),'Model code changed during simulation.'
        assert hashes['power_study']==digest(ROOT/'analysis/power_study.py'),'Imported diagnostic code changed during simulation.'
        assert hashes['protocol']==digest(PROTOCOL),'Frozen protocol changed during simulation.'
        write_json(outdir/'bootstrap_revision_metadata.json',metadata)
    summary,paired,diagnostics=aggregate(configs,outdir,reps,B)
    plot(summary,diagnostics,figdir/'bootstrap_revision')
    print(json.dumps({'complete':True,'smoke':args.smoke,'output':str(outdir),'elapsed_seconds':time.perf_counter()-started}),flush=True)


if __name__=='__main__': main()
