"""Reproducible 2023 Castilla y Leon road-count empirical evaluation.

Run: python3 empirical_dec/empirical_analysis.py --cv --force
Raw snapshots are bundled; rerunning requires no network access.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,csv,hashlib,time,argparse,warnings
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import scipy
from scipy.special import gammaln,digamma,xlogy
from scipy.optimize import minimize,minimize_scalar
from scipy.optimize._numdiff import approx_derivative
from scipy.stats import norm
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'analysis'))
from count_models import Kernel,moment_diagnostic
SEED=20261203


def clean(o):
    if isinstance(o,dict):return {k:clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)):return [clean(x) for x in o]
    if isinstance(o,np.ndarray):return clean(o.tolist())
    if isinstance(o,(np.integer,)):return int(o)
    if isinstance(o,(np.bool_,)):return bool(o)
    if isinstance(o,(float,np.floating)):return float(o) if np.isfinite(o) else ('Infinity' if o>0 else '-Infinity' if o<0 else None)
    return o

def write_json(path,o):Path(path).write_text(json.dumps(clean(o),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def segmented(logterm,start,owner):
    maxima=np.maximum.reduceat(logterm,start)
    w=np.exp(logterm-maxima[owner]); totals=np.add.reduceat(w,start)
    return maxima+np.log(totals),w/totals[owner]


class ConditionalMarginal:
    def __init__(self,x,z):
        self.x=np.asarray(x,int);self.z=np.asarray(z,float);self.n=len(x);self.p=z.shape[1]
        xx=self.x.ravel();self.owners=np.repeat(np.arange(2*self.n),xx+1)
        self.start=np.r_[0,np.cumsum(xx+1)[:-1]]
        self.u=np.concatenate([np.arange(t+1) for t in xx]);self.y=xx[self.owners]-self.u
        self.factor=-gammaln(self.u+1)-gammaln(self.y+1)
    def evaluate(self,b,beta,alpha,gradient=False):
        lam=np.exp(self.z@beta).ravel();l=lam[self.owners]
        terms=-b+xlogy(self.u,b)+self.y*np.log(l)+self.factor
        if np.isinf(alpha):terms-=l
        else:terms+=alpha*np.log(alpha)-gammaln(alpha)+gammaln(alpha+self.y)-(alpha+self.y)*np.log(alpha+l)
        lp,w=segmented(terms,self.start,self.owners)
        if not gradient:return lp.reshape(-1,2)
        ey=np.add.reduceat(w*self.y,self.start)
        gu=np.sum(np.add.reduceat(w*self.u,self.start))-2*self.n*b
        if np.isinf(alpha):gl=ey-lam;ga=0.
        else:
            gl=ey-(alpha+ey)*lam/(alpha+lam)
            ed=np.add.reduceat(w*digamma(alpha+self.y),self.start)
            ga=alpha*np.sum(np.log(alpha)+1-digamma(alpha)+ed-np.log(alpha+lam)-(alpha+ey)/(alpha+lam))
        gbeta=self.z.T@gl.reshape(-1,2)
        return float(lp.sum()),np.r_[gu,gbeta.ravel(),ga]


class ConditionalJoint:
    """Finite latent-count sums; every observation keeps its own loadings."""
    def __init__(self,x,z,sharing=True):
        self.x=np.asarray(x,int);self.z=np.asarray(z,float);self.n=len(x);self.p=z.shape[1]
        cs=[];fs=[];owners=[];starts=[];total=0
        for i,(x1,x2) in enumerate(self.x):
            starts.append(total)
            for r in range(min(x1,x2)+1 if sharing else 1):
                u,v=np.meshgrid(np.arange(x1-r+1),np.arange(x2-r+1),indexing='ij')
                u=u.ravel();v=v.ravel();y1=x1-r-u;y2=x2-r-v
                cs.append(np.column_stack([u+v,np.full(len(u),r),y1,y2]))
                fs.append(-gammaln(u+1)-gammaln(v+1)-gammaln(r+1)-gammaln(y1+1)-gammaln(y2+1))
                owners.append(np.full(len(u),i));total+=len(u)
        self.C=np.concatenate(cs).astype(float);self.factor=np.concatenate(fs)
        self.owner=np.concatenate(owners);self.start=np.asarray(starts);self.t=self.C[:,2:].sum(1)
    def evaluate(self,b,beta,alpha,eta=0.,gradient=False):
        lam=np.exp(self.z@beta);l=lam[self.owner];L=l.sum(1)
        terms=(-2*b+eta+xlogy(self.C[:,0],b-eta)+xlogy(self.C[:,1],eta)
               +(self.C[:,2:]*np.log(l)).sum(1)+self.factor)
        if np.isinf(alpha):terms-=L;et=np.ones(len(terms))
        else:
            terms+=alpha*np.log(alpha)-gammaln(alpha)+gammaln(alpha+self.t)-(alpha+self.t)*np.log(alpha+L)
            et=(alpha+self.t)/(alpha+L)
        lp,w=segmented(terms,self.start,self.owner)
        if not gradient:return lp
        if eta!=0:raise ValueError('Joint nuisance gradient is defined here only for eta=0')
        gu=np.sum(w*self.C[:,0])-2*self.n*b
        ey=np.column_stack([np.add.reduceat(w*self.C[:,j],self.start) for j in (2,3)])
        etrow=np.add.reduceat(w*et,self.start)
        gbeta=self.z.T@(ey-lam*etrow[:,None])
        ga=0. if np.isinf(alpha) else alpha*np.sum(w*(np.log(alpha)+1-digamma(alpha)+digamma(alpha+self.t)-np.log(alpha+L)-et))
        return float(lp.sum()),np.r_[gu,gbeta.ravel(),ga]


def design(train,test,covariates):
    if not covariates:return np.ones((len(train),1)),np.ones((len(test),1)),{'columns':['intercept']}
    raw=np.log(train[['LONG.','IMD']].to_numpy());center=raw.mean(0)
    def transform(d):return np.column_stack([np.ones(len(d)),np.log(d[['LONG.','IMD']].to_numpy())-center,(d['T.RED']=='CP').astype(float),(d['T.RED']=='CL').astype(float)])
    return transform(train),transform(test),{'columns':['intercept','log_length_centered','log_adt_centered','class_CP','class_CL'],'log_covariate_training_center':center}


def nuisance_fit(x,z,joint=False,initial=None):
    kernel=ConditionalJoint(x,z,sharing=False) if joint else ConditionalMarginal(x,z)
    n,p=len(x),z.shape[1];mu=x.mean(0);delta=np.maximum(x.var(0)-mu,.05)
    records=[]
    def run(b,beta,alpha,zero=False,poisson=False):
        q=np.r_[(np.log(b),) if not zero else (),beta.ravel(),(np.log(alpha),) if not poisson else ()]
        bounds=([(-16,np.log(max(50.,5*x.max())))] if not zero else [])+([(-12,12)]*(2*p))+([] if poisson else [(np.log(.03),np.log(1e4))])
        def decode(v):
            off=int(not zero);bb=0. if zero else float(np.exp(v[0]));be=v[off:off+2*p].reshape(p,2)
            aa=np.inf if poisson else float(np.exp(v[-1]));return bb,be,aa
        def objective(v):
            bb,be,aa=decode(v);ll,g=kernel.evaluate(bb,be,aa,gradient=True)
            if zero:g=g[1:]
            if poisson:g=g[:-1]
            return -ll/n,-g/n
        started=time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            ans=minimize(objective,q,method='L-BFGS-B',jac=True,bounds=bounds,options={'maxiter':700,'ftol':2e-12,'gtol':2e-6,'maxls':40})
        bb,be,aa=decode(ans.x)
        records.append({'b':bb,'beta':be.tolist(),'alpha':aa,'loglik':float(kernel.evaluate(bb,be,aa).sum()),'success':bool(ans.success),'message':str(ans.message),'iterations':int(ans.nit),'evaluations':int(ans.nfev),'gradient_inf':float(np.max(np.abs(ans.jac))),'branch':('poisson' if poisson else 'gamma')+('_b_zero' if zero else '_finite_b'),'shape_upper_bound':bool(aa>9990 and np.isfinite(aa)),'seconds':time.perf_counter()-started,'initial':q.tolist(),'warnings':[str(w.message) for w in caught]})
    if initial is not None:
        ib=np.asarray(initial['beta']);ia=initial['alpha'];ia=10. if np.isinf(ia) else ia
        run(max(initial['b'],.05),ib,ia);run(0.,ib,ia,zero=True)
    else:
        beta=np.zeros((p,2));beta[0]=np.log(np.maximum(mu,.01))
        if p>1:
            # Poisson regression initializes slopes using training counts only.
            pm=ConditionalMarginal(x,z)
            def poiss(v):
                ll,g=pm.evaluate(0.,v.reshape(p,2),np.inf,gradient=True)
                return -ll/n,-g[1:-1]/n
            pa=minimize(poiss,beta.ravel(),jac=True,method='L-BFGS-B',bounds=[(-12,12)]*(2*p),options={'ftol':1e-12,'gtol':1e-7,'maxiter':500})
            beta=pa.x.reshape(p,2)
        a0=float(np.clip(np.median(mu**2/delta),.1,20))
        for frac in (.05,.3,.7):
            be=beta.copy();be[0]+=np.log(np.maximum(mu-frac*mu.min(),.01)/np.maximum(mu,.01))
            run(frac*mu.min(),be,a0)
        for factor in (.5,1,2):run(0.,beta,np.clip(a0*factor,.05,100),zero=True)
        run(0.,beta,np.inf,zero=True,poisson=True)
        if p>1:run(.1*mu.min(),beta,np.inf,poisson=True)
    best=max(records,key=lambda r:r['loglik']).copy();best['starts']=records;best['objective']='joint_null' if joint else 'composite_marginal'
    return best


def eta_fit(kernel,theta):
    b=theta['b'];beta=np.array(theta['beta']);a=theta['alpha']
    def loglik(eta):return float(kernel.evaluate(b,beta,a,eta).sum())
    if b==0:return {'eta':0.,'loglik':loglik(0.),'boundary':'b_zero','success':True,'grid_eta':[0.],'grid_loglik':[loglik(0.)],'refinements':[]}
    grid=np.linspace(0,b,33);ll=np.array([loglik(e) for e in grid]);cand=list(zip(grid,ll,[True]*len(grid)));ref=[]
    intervals=[(grid[0],grid[1]),(grid[-2],grid[-1])]+[(grid[i-1],grid[i+1]) for i in range(1,32) if ll[i]>=ll[i-1] and ll[i]>=ll[i+1]]
    for low,hi in intervals:
        ans=minimize_scalar(lambda e:-loglik(e),bounds=(low,hi),method='bounded',options={'xatol':1e-9,'maxiter':300})
        val=loglik(ans.x);cand.append((ans.x,val,ans.success));ref.append({'eta':ans.x,'loglik':val,'success':ans.success})
    e,ll,ok=max(cand,key=lambda t:t[1]);return {'eta':e,'loglik':ll,'boundary':'eta_zero' if e==0 else 'eta_b' if e==b else 'interior','success':ok,'grid_eta':grid,'grid_loglik':[loglik(v) for v in grid],'refinements':ref}


def pzero(b,lam,a,eta):
    L=lam.sum(1)
    return np.exp(-2*b+eta-L) if np.isinf(a) else np.exp(-2*b+eta-a*np.log1p(L/a))


def discrepancy(x):
    x=np.asarray(x);mu=x.mean(axis=-2);u=x-np.expand_dims(mu,-2)
    v=(u*u).mean(axis=-2);c=(u[...,0]*u[...,1]).mean(axis=-1);delta=v-mu
    return np.sqrt(x.shape[-2])*(c-np.sqrt(np.maximum(delta[...,0],0)*np.maximum(delta[...,1],0)))


def boot_check(x,z,theta,B=1999,seed=SEED):
    rng=np.random.default_rng(seed);lam=np.exp(z@np.array(theta['beta']));a=theta['alpha'];b=theta['b'];n=len(x)
    draws=[]
    for first in range(0,B,100):
        k=min(100,B-first);tau=np.ones((k,n)) if np.isinf(a) else rng.gamma(a,1/a,(k,n))
        sim=rng.poisson(tau[:,:,None]*lam[None,:,:])+rng.poisson(b,(k,n,2))
        draws.extend(discrepancy(sim).tolist())
    t=float(discrepancy(x));draws=np.array(draws);p=(1+np.sum(draws>=t))/(B+1)
    return {'B':B,'seed':seed,'T_plus':t,'p_plus_one':p,'exceedances':int(np.sum(draws>=t)),'bootstrap_mean':draws.mean(),'bootstrap_sd':draws.std(ddof=1),'null_parameter_fit':theta,'bootstrap_statistics':draws}


def paired_uncertainty(values,province,seed=SEED):
    values=np.asarray(values);n=len(values);groups=np.unique(province);rng=np.random.default_rng(seed)
    simple={'mean':values.mean(),'road_se':values.std(ddof=1)/np.sqrt(n),'n':n}
    block=[values[np.array(province)==g] for g in groups]
    boots=[]
    for _ in range(4999):
        selected=rng.integers(0,len(block),len(block));boots.append(np.concatenate([block[k] for k in selected]).mean())
    simple.update(province_groups=groups.tolist(),province_bootstrap_95_interval=np.quantile(boots,[.025,.975]),province_bootstrap_replicates=4999)
    return simple


def evaluate_case(train,test,pair,covariates,label,diagnostic=False):
    tic=time.perf_counter();columns=['ASV','ACV'] if pair=='distinct_accidents' else ['ACV','casualties']
    x=train[columns].to_numpy(int);xt=test[columns].to_numpy(int);z,zt,dsgn=design(train,test,covariates)
    theta=nuisance_fit(x,z);training=ConditionalJoint(x,z);efit=eta_fit(training,theta)
    testing=ConditionalJoint(xt,zt);b=theta['b'];be=np.array(theta['beta']);a=theta['alpha'];lam=np.exp(zt@be)
    event=np.all(xt==0,axis=1).astype(float)
    preds=pd.DataFrame({'road':test.NOMBRE.to_numpy(),'province':test.province.to_numpy(),'x1':xt[:,0],'x2':xt[:,1],'observed_joint_zero':event})
    result={'label':label,'pair':pair,'columns':columns,'covariates':covariates,'n_train':len(train),'n_test':len(test),'design':dsgn,'marginal_fit':theta,'sharing_fit':efit,'training_moment_diagnostic':moment_diagnostic(x),'test_joint_zero_rate':event.mean(),'models':{},'paired':{}}
    for model,e in [('M0',0.),('M_eta',efit['eta']),('MI',b)]:
        lp=testing.evaluate(b,be,a,e);q=pzero(b,lam,a,e);loss=(q-event)**2
        assert np.isfinite(lp).all() and np.isfinite(q).all()
        preds[model+'_logp']=lp;preds[model+'_p00']=q;preds[model+'_brier']=loss
        result['models'][model]={'eta':e,'mean_log_score':lp.mean(),'mean_p00':q.mean(),'joint_zero_brier':loss.mean()}
    for comp in ['M0','MI']:
        dif=preds.M_eta_logp-preds[comp+'_logp'];bdif=preds[comp+'_brier']-preds.M_eta_brier
        result['paired'][comp]={'joint_log_gain':paired_uncertainty(dif,test.province),'joint_zero_brier_gain':paired_uncertainty(bdif,test.province)}
    # Dense eta audit with fixed training parameters; no held-out selection.
    dense=np.linspace(0,b,129) if b>0 else [0.]
    dense_ll=max(float(training.evaluate(b,be,a,e).sum()) for e in dense)
    result['numerical_audit']={'terms_train':len(training.C),'terms_test':len(testing.C),'eta_dense_grid_improvement':dense_ll-efit['loglik'],'selected_success':theta['success'],'any_start_warning':any(not r['success'] for r in theta['starts']),'marginal_equality':'All models retain the same b, beta, alpha by construction.'}
    assert dense_ll-efit['loglik']<1e-6
    if diagnostic:
        null=nuisance_fit(x,z,joint=True,initial=theta)
        result['bootstrap_diagnostic']=boot_check(x,z,null,seed=SEED+int(covariates))
    preds.to_csv(HERE/'results'/f'{label}_heldout.csv',index=False)
    result['seconds']=time.perf_counter()-tic;write_json(HERE/'results'/f'{label}.json',result)
    print(label,json.dumps(clean({'b':b,'alpha':a,'eta':efit['eta'],'models':result['models'],'paired':result['paired'],'seconds':result['seconds']})),flush=True)
    return result


def validate():
    x=np.array([[0,0],[1,3],[2,1],[4,5],[3,2]]);z=np.column_stack([np.ones(5),[-1.,0.,.3,.6,1.]])
    beta=np.array([[.2,.5],[.3,-.1]]);b=.7;a=1.9
    errors={}
    for name,obj in [('marginal',ConditionalMarginal(x,z)),('joint_null',ConditionalJoint(x,z,False))]:
        pars=np.r_[np.log(b),beta.ravel(),np.log(a)]
        def f(v):return obj.evaluate(np.exp(v[0]),v[1:-1].reshape(2,2),np.exp(v[-1])).sum()
        numerical=approx_derivative(lambda v:np.array([f(v)]),pars,method='3-point',abs_step=2e-5).ravel()
        _,analytic=obj.evaluate(b,beta,a,gradient=True)
        errors[name+'_gradient_max_error']=np.max(abs(numerical-analytic))
        assert errors[name+'_gradient_max_error']<1e-7
    obj=ConditionalJoint(x,z);err=0
    for e in [0.,.3,b]:
        lp=obj.evaluate(b,beta,a,e)
        for i,xx in enumerate(x):
            direct=Kernel(xx[None,:],'P').evaluate([b-e,e,*np.exp(z[i]@beta)],a)[0]
            err=max(err,abs(lp[i]-direct))
    errors['joint_exact_enumeration_max_error']=err;assert err<1e-11
    # Normalization and marginal equality: the tail beyond 55 is recorded.
    grid=np.array([(u,v) for u in range(56) for v in range(56)])
    from scipy.special import roots_genlaguerre,logsumexp
    sys.path.insert(0,str(ROOT/'predictive_checks'))
    from gamma_kernel import log_probability
    totals=[];marg=[];qe=0.
    for e in [0.,.3,b]:
        probs=np.array([np.exp(log_probability(xx,b,[1.,2.],a,e)) for xx in grid]).reshape(56,56)
        totals.append(probs.sum());marg.append(probs.sum(axis=0))
        qe=max(qe,abs(probs[0,0]-pzero(b,np.array([[1.,2.]]),a,e)[0]))
    errors.update(grid_mass_min=min(totals),grid_mass_max=max(totals),joint_zero_analytic_error=qe,marginal_sum_max_difference=np.max(abs(np.array(marg)-marg[0])))
    assert min(totals)>1-1e-12 and max(totals)<1+1e-12 and errors['marginal_sum_max_difference']<1e-12
    write_json(HERE/'results/numerical_validation.json',errors);return errors


def load_data():
    raw=HERE/'raw/accidentalidad_carretaras.csv';d=pd.read_csv(raw,sep=';')
    a=d[d['AÑO']==2023].copy();a['casualties']=a.MUERTOS+a.HERIDOS
    assert len(a)==498 and not a.NOMBRE.duplicated().any()
    fields=['LONG.','IMD','ASV','ACV','MUERTOS','HERIDOS'];assert not a[fields].isna().any().any()
    assert (a[['LONG.','IMD']]>0).all().all()
    for v in ['ASV','ACV','MUERTOS','HERIDOS']:assert ((a[v]>=0)&(a[v]==np.floor(a[v]))).all()
    exposure=a.IMD*365*a['LONG.'];ip=a.ACV*1e8/exposure;iat=(a.ACV+a.ASV)*1e8/exposure
    ip_error=float(np.max(abs(ip.to_numpy()-a.IP.to_numpy())))
    iat_error=float(np.max(abs(iat.to_numpy()-a.IAT.to_numpy())))
    assert ip_error<1e-9 and iat_error<1e-9
    assert (a.casualties>=a.ACV).all() and ((a.casualties==0)==(a.ACV==0)).all()
    a['hash_order']=a.NOMBRE.map(lambda r:hashlib.sha256(f'{SEED}|2023|{r}'.encode()).hexdigest())
    a=a.sort_values(['hash_order','NOMBRE']).reset_index(drop=True)
    a['split']=np.where(np.arange(len(a))<348,'train','test');a['fold']=np.arange(len(a))%5
    # Province prefix exists for provincial/local roads; regional roads span provinces.
    a['province']=a.NOMBRE.str.extract(r'^([A-Z]+)-')[0]
    a.loc[~a.province.isin(['AV','BU','LE','P','SA','SG','SO','VA','ZA']),'province']='regional_multprovince'
    a.to_csv(HERE/'data_2023_with_split.csv',index=False)
    meta={'raw_csv_sha256':sha(raw),'rows_all_years':len(d),'years':sorted(d['AÑO'].unique().tolist()),'selected_year':2023,'roads':len(a),'dropped_2023_rows':0,'max_IP_identity_error':ip_error,'max_IAT_identity_error':iat_error,'casualty_ge_victim_accident_violations':int((a.casualties<a.ACV).sum()),'training_size':348,'test_size':150,'split_seed':SEED,'source_url':'https://datosabiertos.jcyl.es/web/jcyl/risp/es/transporte/accidentalidad-carreteras/1284967604431.csv','catalogue_url':'https://datosabiertos.jcyl.es/web/jcyl/set/es/transporte/accidentalidad-carreteras/1284967604431','license':'CC BY 4.0','analysis_date_UTC':datetime.now(timezone.utc).isoformat(),'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__,'road_class_counts':a['T.RED'].value_counts().to_dict(),'raw_column_totals':a[['ASV','ACV','MUERTOS','HERIDOS']].sum().to_dict()}
    write_json(HERE/'results/data_validation.json',meta);return a


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cv',action='store_true');parser.add_argument('--validate-only',action='store_true');parser.add_argument('--force',action='store_true',help='Refit every case even when saved results exist');args=parser.parse_args()
    (HERE/'results').mkdir(exist_ok=True);(HERE/'figures').mkdir(exist_ok=True)
    a=load_data();v=validate();print('validation',v,flush=True)
    if args.validate_only:return
    tr=a[a.split=='train'];te=a[a.split=='test'];out=[]
    for pair in ['distinct_accidents','overlapping_victims']:
        for covariates in [False,True]:
            label=pair+('_covariate' if covariates else '_intercept')
            path=HERE/'results'/f'{label}.json'
            if path.exists() and not args.force:r=json.loads(path.read_text())
            else:r=evaluate_case(tr,te,pair,covariates,label,diagnostic=pair=='distinct_accidents')
            out.append(r)
    write_json(HERE/'results/fixed_split_summary.json',out)
    if args.cv:
        folds=[]
        for f in range(5):
            label=f'distinct_accidents_covariate_fold{f}';path=HERE/'results'/f'{label}.json'
            if path.exists() and not args.force:r=json.loads(path.read_text())
            else:r=evaluate_case(a[a.fold!=f],a[a.fold==f],'distinct_accidents',True,label)
            folds.append(r)
        write_json(HERE/'results/five_fold_summary.json',folds)
    write_json(HERE/'results/run_manifest.json',{'analysis_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.md'),'raw_sha256':sha(HERE/'raw/accidentalidad_carretaras.csv')})

if __name__=='__main__':main()
