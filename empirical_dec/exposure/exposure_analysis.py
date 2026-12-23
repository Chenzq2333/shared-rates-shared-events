"""Exposure-scaled fixed-margin road models and frozen predictive checks.

python3 empirical_dec/exposure/exposure_analysis.py --cv --force
All outputs remain in this exposure/ directory. The existing source snapshot,
split and model code are read-only inputs.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,time,argparse,warnings
import numpy as np
import pandas as pd
from scipy.special import gammaln,digamma,xlogy
from scipy.optimize import minimize,minimize_scalar
from scipy.optimize._numdiff import approx_derivative
from scipy.stats import beta as betadist
HERE=Path(__file__).resolve().parent;EMP=HERE.parent;ROOT=EMP.parent
sys.path.insert(0,str(EMP))
from empirical_analysis import ConditionalMarginal,ConditionalJoint,segmented,design,paired_uncertainty,clean,write_json,sha
sys.path.insert(0,str(ROOT/'analysis'));from count_models import Kernel
sys.path.insert(0,str(ROOT/'predictive_checks'));from gamma_kernel import log_probability
SEED=20261203

class ExposureMarginal(ConditionalMarginal):
    def __init__(self,x,z,E):
        super().__init__(x,z);self.E=np.asarray(E,float);assert len(E)==len(x) and np.all(self.E>0)
        self.Eflat=np.repeat(self.E,2)
    def evaluate(self,b,beta,alpha,gradient=False):
        lam=np.exp(self.z@beta).ravel();l=lam[self.owners];bi=b*self.Eflat
        terms=-bi[self.owners]+xlogy(self.u,bi[self.owners])+self.y*np.log(l)+self.factor
        if np.isinf(alpha):terms-=l
        else:terms+=alpha*np.log(alpha)-gammaln(alpha)+gammaln(alpha+self.y)-(alpha+self.y)*np.log(alpha+l)
        lp,w=segmented(terms,self.start,self.owners)
        if not gradient:return lp.reshape(-1,2)
        ey=np.add.reduceat(w*self.y,self.start);gb=np.sum(w*self.u)-2*b*self.E.sum()
        if np.isinf(alpha):gl=ey-lam;ga=0.
        else:
            gl=ey-(alpha+ey)*lam/(alpha+lam)
            ed=np.add.reduceat(w*digamma(alpha+self.y),self.start)
            ga=alpha*np.sum(np.log(alpha)+1-digamma(alpha)+ed-np.log(alpha+lam)-(alpha+ey)/(alpha+lam))
        return float(lp.sum()),np.r_[gb,(self.z.T@gl.reshape(-1,2)).ravel(),ga]

class ExposureJoint(ConditionalJoint):
    def __init__(self,x,z,E,sharing=True):
        super().__init__(x,z,sharing);self.E=np.asarray(E,float);assert len(E)==len(x) and np.all(self.E>0)
    def evaluate(self,b,beta,alpha,rho=0.,gradient=False):
        if not 0<=rho<=1:raise ValueError('rho outside [0,1]')
        lam=np.exp(self.z@beta);l=lam[self.owner];L=l.sum(1);bi=b*self.E[self.owner]
        terms=(-2*bi+rho*bi+xlogy(self.C[:,0],(1-rho)*bi)+xlogy(self.C[:,1],rho*bi)
               +(self.C[:,2:]*np.log(l)).sum(1)+self.factor)
        if np.isinf(alpha):terms-=L;et=np.ones(len(terms))
        else:
            terms+=alpha*np.log(alpha)-gammaln(alpha)+gammaln(alpha+self.t)-(alpha+self.t)*np.log(alpha+L)
            et=(alpha+self.t)/(alpha+L)
        lp,w=segmented(terms,self.start,self.owner)
        if not gradient:return lp
        if rho!=0:raise ValueError('Nuisance gradient used only under M0')
        gb=np.sum(w*self.C[:,0])-2*b*self.E.sum()
        ey=np.column_stack([np.add.reduceat(w*self.C[:,j],self.start) for j in (2,3)])
        etrow=np.add.reduceat(w*et,self.start);gBeta=self.z.T@(ey-lam*etrow[:,None])
        ga=0. if np.isinf(alpha) else alpha*np.sum(w*(np.log(alpha)+1-digamma(alpha)+digamma(alpha+self.t)-np.log(alpha+L)-et))
        return float(lp.sum()),np.r_[gb,gBeta.ravel(),ga]


def fit_nuisance(x,z,E,joint=False,seed=SEED,initial=None):
    kernel=ExposureJoint(x,z,E,sharing=False) if joint else ExposureMarginal(x,z,E)
    n,p=len(x),z.shape[1];mu=x.mean(0);delta=np.maximum(x.var(0)-mu,.05);rng=np.random.default_rng(seed)
    records=[]
    def run(b,be,a,zero=False,poisson=False,tag='standard'):
        q=np.r_[(np.log(b),) if not zero else (),be.ravel(),(np.log(a),) if not poisson else ()]
        bounds=([(-18.,np.log(max(50.,5*x.max())))] if not zero else [])+[(-12,12)]*(2*p)+([] if poisson else [(np.log(.03),np.log(1e4))])
        def decode(v):
            o=int(not zero);bb=0. if zero else float(np.exp(v[0]));beta=v[o:o+2*p].reshape(p,2)
            return bb,beta,np.inf if poisson else float(np.exp(v[-1]))
        def objective(v):
            bb,beta,aa=decode(v);ll,g=kernel.evaluate(bb,beta,aa,gradient=True)
            if zero:g=g[1:]
            if poisson:g=g[:-1]
            return -ll/n,-g/n
        tic=time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            ans=minimize(objective,q,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':1000,'ftol':1e-13,'gtol':3e-7,'maxls':50})
        bb,beta,aa=decode(ans.x)
        records.append({'b':bb,'beta':beta.tolist(),'alpha':aa,'loglik':float(kernel.evaluate(bb,beta,aa).sum()),'success':bool(ans.success),'message':str(ans.message),'iterations':int(ans.nit),'evaluations':int(ans.nfev),'gradient_inf':float(np.max(abs(ans.jac))),'branch':('poisson' if poisson else 'gamma')+('_b_zero' if zero else '_finite_b'),'initial_tag':tag,'initial':q.tolist(),'seconds':time.perf_counter()-tic,'warnings':[str(w.message) for w in caught],'shape_upper_bound':bool(np.isfinite(aa) and aa>9990)})
    be=np.zeros((p,2));be[0]=np.log(np.maximum(mu,.01));m=ExposureMarginal(x,z,E)
    def poiss(v):
        ll,g=m.evaluate(0.,v.reshape(p,2),np.inf,gradient=True)
        return -ll/n,-g[1:-1]/n
    pa=minimize(poiss,be.ravel(),jac=True,method='L-BFGS-B',bounds=[(-12,12)]*(2*p),options={'ftol':1e-13,'gtol':1e-7,'maxiter':500})
    be=pa.x.reshape(p,2);a0=float(np.clip(np.median(mu**2/delta),.1,20))
    for frac in [.03,.2,.6]:
        beta=be.copy();beta[0]+=np.log(np.maximum(mu-frac*mu.min(),.01)/mu)
        run(frac*mu.min(),beta,a0)
    for fac in [.5,1.,2.]:run(0.,be,np.clip(a0*fac,.05,100),zero=True)
    run(0.,be,np.inf,zero=True,poisson=True);run(.1*mu.min(),be,np.inf,poisson=True)
    for k in range(6):
        bb=float(mu.min()*rng.uniform(.02,.9));beta=be+rng.normal(0,.35,be.shape);aa=float(np.exp(rng.uniform(np.log(.1),np.log(10))))
        run(bb,beta,aa,tag=f'perturbed_{k}')
    if initial is not None:
        ia=initial['alpha'];ia=10. if np.isinf(ia) else ia
        run(max(initial['b'],.01),np.array(initial['beta']),ia,tag='marginal_start')
        run(0.,np.array(initial['beta']),ia,zero=True,tag='marginal_zero_start')
    best=max(records,key=lambda d:d['loglik']).copy();best['starts']=records;best['objective']='joint_null' if joint else 'composite_marginal';best['seed']=seed
    best['best_standard_loglik']=max(r['loglik'] for r in records if r['initial_tag']=='standard')
    best['perturbed_start_improvement']=best['loglik']-best['best_standard_loglik']
    assert best['success'] and np.isfinite(best['loglik'])
    return best


def fit_rho(k,theta):
    b=theta['b'];be=np.array(theta['beta']);a=theta['alpha']
    def ll(r):return float(k.evaluate(b,be,a,r).sum())
    if b==0:return {'rho':None,'rho_identified':False,'effective_rho':0.,'train_loglik':ll(0.),'boundary':'b_zero_all_rho_equivalent','success':True,'grid_rho':[0.,1.],'grid_loglik':[ll(0.),ll(1.)],'refinements':[],'dense_grid_improvement':0.}
    grid=np.linspace(0,1,65);values=np.array([ll(r) for r in grid]);cand=list(zip(grid,values,[True]*len(grid)))
    intervals=[(grid[0],grid[1]),(grid[-2],grid[-1])]+[(grid[i-1],grid[i+1]) for i in range(1,64) if values[i]>=values[i-1] and values[i]>=values[i+1]]
    ref=[]
    for lo,hi in intervals:
        ans=minimize_scalar(lambda r:-ll(r),bounds=(lo,hi),method='bounded',options={'xatol':1e-10,'maxiter':500});v=ll(ans.x)
        cand.append((ans.x,v,ans.success));ref.append({'rho':ans.x,'loglik':v,'success':bool(ans.success)})
    r,v,ok=max(cand,key=lambda q:q[1]);improve=max(ll(t) for t in np.linspace(0,1,257))-v
    assert improve<1e-7 and ok
    return {'rho':r,'rho_identified':True,'effective_rho':r,'train_loglik':v,'boundary':'rho_zero' if r==0 else 'rho_one' if r==1 else 'interior','success':bool(ok),'grid_rho':grid,'grid_loglik':values,'refinements':ref,'dense_grid_improvement':improve}


def simulation_statistics(x,mu,var,cov,cutoffs):
    # x has shape (replicate,n,2); model moments are frozen, not re-estimated.
    u=x-mu[None,:,:];prod=u[:,:,0]*u[:,:,1]-cov[None,:]
    return {'residual_product_raw':prod.mean(1),'residual_product_scaled':(prod/np.sqrt(var[:,0]*var[:,1])[None,:]).mean(1),
            'mean_x1':x[:,:,0].mean(1),'mean_x2':x[:,:,1].mean(1),'joint_zero':np.all(x==0,axis=2).mean(1),
            'tail_x1':(x[:,:,0]>=cutoffs[0]).mean(1),'tail_x2':(x[:,:,1]>=cutoffs[1]).mean(1),
            'joint_tail':np.all(x>=cutoffs[None,None,:],axis=2).mean(1),'reverse_order':(x[:,:,1]<x[:,:,0]).mean(1)}


def frozen_check(xt,zt,Et,theta,rho,cutoffs,seed,B=4999):
    b=theta['b'];be=np.asarray(theta['beta']);a=theta['alpha'];lam=np.exp(zt@be);bi=b*Et;eta=rho*bi
    mu=bi[:,None]+lam;var=mu+(0 if np.isinf(a) else lam**2/a);cov=eta+(0 if np.isinf(a) else lam[:,0]*lam[:,1]/a)
    obs=simulation_statistics(xt[None,:,:],mu,var,cov,cutoffs);rng=np.random.default_rng(seed);draws={k:[] for k in obs}
    for first in range(0,B,100):
        k=min(100,B-first);tau=np.ones((k,len(xt))) if np.isinf(a) else rng.gamma(a,1/a,(k,len(xt)))
        x=rng.poisson(tau[:,:,None]*lam[None,:,:])+rng.poisson((bi-eta)[None,:,None],(k,len(xt),2))+rng.poisson(eta,(k,len(xt)))[:,:,None]
        ss=simulation_statistics(x,mu,var,cov,cutoffs)
        for name,v in ss.items():draws[name].extend(v.tolist())
    summary={}
    for name,v in draws.items():
        v=np.asarray(v);o=float(obs[name][0]);hi=int((v>=o).sum());lo=int((v<=o).sum())
        s={'observed':o,'reference_mean':v.mean(),'reference_95_interval':np.quantile(v,[.025,.975]),'upper_tail_plus_one':(1+hi)/(B+1),'lower_tail_plus_one':(1+lo)/(B+1),'upper_exceedances':hi,'lower_exceedances':lo}
        if name.startswith('residual_product'):
            s['two_sided_absolute_zero_plus_one']=(1+np.sum(abs(v)>=abs(o)))/(B+1)
            s['upper_tail_MC_95']=[0 if hi==0 else betadist.ppf(.025,hi,B-hi+1),1 if hi==B else betadist.ppf(.975,hi+1,B-hi)]
        summary[name]=s
    return {'B':B,'seed':seed,'reference':'Independent roads under frozen fitted conditional law; no held-out fitting','rho':rho,'tail_cutoffs':cutoffs,'summary':summary,'simulated_statistics':draws,'frozen_mean':mu,'frozen_variance':var,'frozen_covariance':cov}


def run_case(train,test,pair,label,checks=False,seed=SEED):
    tic=time.perf_counter();cols=['ASV','ACV'] if pair=='distinct_accidents' else ['ACV','casualties']
    x=train[cols].to_numpy(int);xt=test[cols].to_numpy(int);z,zt,dsgn=design(train,test,True)
    reference=float((train['LONG.']*train.IMD).mean());E=(train['LONG.']*train.IMD).to_numpy()/reference;Et=(test['LONG.']*test.IMD).to_numpy()/reference
    assert np.isclose(E.mean(),1.)
    theta=fit_nuisance(x,z,E,seed=seed);ktr=ExposureJoint(x,z,E);sharing=fit_rho(ktr,theta);kte=ExposureJoint(xt,zt,Et)
    b=theta['b'];be=np.array(theta['beta']);a=theta['alpha'];lam=np.exp(zt@be);bi=b*Et;event=np.all(xt==0,1).astype(float)
    df=pd.DataFrame({'road':test.NOMBRE.to_numpy(),'province':test.province.to_numpy(),'E':Et,'x1':xt[:,0],'x2':xt[:,1],'observed_joint_zero':event})
    result={'label':label,'pair':pair,'columns':cols,'n_train':len(train),'n_test':len(test),'design':dsgn,'exposure_reference_training_mean_length_ADT':reference,'training_exposure_mean':E.mean(),'test_exposure_mean':Et.mean(),'marginal_fit':theta,'sharing_fit':sharing,'models':{},'paired':{},'test_joint_zero':event.mean()}
    error=0.;marginal=ExposureMarginal(xt,zt,Et).evaluate(b,be,a)
    for model,rho in [('M0',0.),('M_rho',sharing['effective_rho']),('MI',1.)]:
        lp=kte.evaluate(b,be,a,rho);q=np.exp((-2+rho)*bi-(lam.sum(1) if np.isinf(a) else a*np.log1p(lam.sum(1)/a)));loss=(q-event)**2
        assert np.isfinite(lp).all() and np.isfinite(q).all()
        df[model+'_logp']=lp;df[model+'_p00']=q;df[model+'_brier']=loss
        result['models'][model]={'rho':rho,'mean_eta_test':float((rho*bi).mean()),'mean_log_score':lp.mean(),'mean_p00':q.mean(),'mean_Brier':loss.mean(),'marginal_log_score':marginal.mean(0)}
        chosen=np.unique(np.r_[np.arange(3),np.argsort(xt.sum(1))[-5:]])
        for i in chosen:
            independent=log_probability(xt[i],bi[i],lam[i],a,rho*bi[i]);error=max(error,abs(independent-lp[i]))
    for comp in ['M0','MI']:
        result['paired'][comp]={'log_score_gain':paired_uncertainty(df.M_rho_logp-df[comp+'_logp'],df.province,seed),'Brier_gain':paired_uncertainty(df[comp+'_brier']-df.M_rho_brier,df.province,seed)}
    result['numerical_checks']={'independent_quadrature_max_logp_error':error,'margins_shared_by_construction':True,'selected_optimizer_success':theta['success'],'any_start_warning':any(not s['success'] for s in theta['starts']),'rho_dense_grid_improvement':sharing['dense_grid_improvement']}
    assert error<1e-9
    if checks:
        cutoffs=np.quantile(x,.9,axis=0,method='higher').astype(int)
        assert np.all(cutoffs>0)
        null=fit_nuisance(x,z,E,joint=True,seed=seed+99,initial=theta)
        result['joint_null_fit']=null
        result['heldout_null_check']=frozen_check(xt,zt,Et,null,0.,cutoffs,seed+801)
        result['heldout_sharing_check']=frozen_check(xt,zt,Et,theta,sharing['effective_rho'],cutoffs,seed+802)
    df.to_csv(HERE/'results'/f'{label}_heldout.csv',index=False)
    result['seconds']=time.perf_counter()-tic;write_json(HERE/'results'/f'{label}.json',result)
    print(json.dumps(clean({'label':label,'b':b,'alpha':a,'rho':sharing['rho'],'models':result['models'],'paired':result['paired'],'seconds':result['seconds']})),flush=True)
    return result


def validate():
    x=np.array([[0,0],[1,3],[2,1],[4,5],[8,2]]);z=np.column_stack([np.ones(5),[-1.,0.,.3,.6,1.]]);E=np.array([.1,.4,1.,2.,4.]);b=.7;be=np.array([[.2,.5],[.3,-.1]]);a=1.9;out={}
    for name,k in [('marginal',ExposureMarginal(x,z,E)),('joint_null',ExposureJoint(x,z,E,False))]:
        pars=np.r_[np.log(b),be.ravel(),np.log(a)]
        def f(v):return k.evaluate(np.exp(v[0]),v[1:-1].reshape(2,2),np.exp(v[-1])).sum()
        numerical=approx_derivative(lambda v:np.array([f(v)]),pars,method='3-point',abs_step=2e-5).ravel();_,analytic=k.evaluate(b,be,a,gradient=True)
        out[name+'_gradient_max_error']=float(np.max(abs(analytic-numerical)));assert out[name+'_gradient_max_error']<1e-7
    k=ExposureJoint(x,z,E);error=0.
    for alpha in [a,np.inf]:
        for rho in [0.,.4,1.]:
            lp=k.evaluate(b,be,alpha,rho)
            for i,xx in enumerate(x):
                direct=Kernel(xx[None,:],'P').evaluate([(1-rho)*b*E[i],rho*b*E[i],*np.exp(z[i]@be)],alpha)[0];error=max(error,abs(lp[i]-direct))
    out['existing_exact_kernel_max_error']=error;assert error<1e-11
    out['b_zero_rho_equivalence_max_error']=float(np.max(abs(k.evaluate(0.,be,a,0)-k.evaluate(0.,be,a,1))))
    assert out['b_zero_rho_equivalence_max_error']==0
    # A deterministic identity checks the centering in the frozen diagnostic.
    lam=np.exp(z@be);mu=b*E[:,None]+lam;var=mu+lam**2/a;cov=lam[:,0]*lam[:,1]/a
    raw=((x[:,0]-mu[:,0])*(x[:,1]-mu[:,1])-cov).mean()
    st=simulation_statistics(x[None,:,:],mu,var,cov,np.array([3,3]));assert abs(st['residual_product_raw'][0]-raw)<1e-13
    write_json(HERE/'results/numerical_validation.json',out);return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--cv',action='store_true');p.add_argument('--force',action='store_true');p.add_argument('--validate-only',action='store_true');args=p.parse_args()
    data=pd.read_csv(EMP/'data_2023_with_split.csv');raw=pd.read_csv(EMP/'raw/accidentalidad_carretaras.csv',sep=';').query('`AÑO`==2023').set_index('NOMBRE')
    assert len(data)==498 and data.NOMBRE.nunique()==498
    assert np.array_equal(data[['ASV','ACV','MUERTOS','HERIDOS']].to_numpy(),raw.loc[data.NOMBRE,['ASV','ACV','MUERTOS','HERIDOS']].to_numpy())
    print('validation',validate(),flush=True)
    if args.validate_only:return
    out=[]
    for pi,pair in enumerate(['distinct_accidents','overlapping_victims']):
        label=pair+'_fixed';f=HERE/'results'/f'{label}.json'
        r=json.loads(f.read_text()) if f.exists() and not args.force else run_case(data[data.split=='train'],data[data.split=='test'],pair,label,checks=True,seed=SEED+1000*pi)
        out.append(r)
    write_json(HERE/'results/fixed_split_summary.json',out)
    if args.cv:
        cv=[]
        for pi,pair in enumerate(['distinct_accidents','overlapping_victims']):
            for fold in range(5):
                label=f'{pair}_fold{fold}';f=HERE/'results'/f'{label}.json'
                r=json.loads(f.read_text()) if f.exists() and not args.force else run_case(data[data.fold!=fold],data[data.fold==fold],pair,label,seed=SEED+1000*pi+10+fold)
                cv.append(r)
        write_json(HERE/'results/five_fold_summary.json',cv)
    write_json(HERE/'results/manifest.json',{'analysis_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.md'),'input_split_sha256':sha(EMP/'data_2023_with_split.csv'),'raw_sha256':sha(EMP/'raw/accidentalidad_carretaras.csv'),'utility_module_sha256':sha(EMP/'empirical_analysis.py'),'kernel_module_sha256':sha(ROOT/'analysis/count_models.py'),'quadrature_module_sha256':sha(ROOT/'predictive_checks/gamma_kernel.py')})

if __name__=='__main__':main()
