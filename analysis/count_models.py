"""Exact finite latent-count likelihoods for shared-rate/count comparisons.

All Gamma distributions use shape=rate=alpha. Parameters are fixed, not
Bayesian global draws. Finite sums enumerate latent Poisson counts; no count
truncation or quadrature approximation is used for likelihood evaluation.
"""
from dataclasses import dataclass
from collections import Counter
import time
import numpy as np
from scipy.special import gammaln, digamma, xlogy, logsumexp
from scipy.optimize import minimize


def specification(model, d):
    eye = np.eye(d, dtype=int)
    if model == 'S':
        return np.zeros((d, 0), int), [], [], 0
    if model in ('I', 'G'):
        return np.ones((d, 1), int), [0], [model == 'G'], 1
    if model == '0':
        return eye, [0]*d, [False]*d, 1
    if model == 'P':
        # P denotes partial sharing: private rate kappa, common rate eta.
        return np.column_stack([np.ones(d, int), eye]), [1]+[0]*d, [False]*(d+1), 2
    if model == 'Tglobal':
        return np.column_stack([np.ones(d, int), eye]), [0]*(d+1), [False]*(d+1), 1
    if model == 'Tpair':
        if d != 3:
            raise ValueError('The topology example is specifically trivariate.')
        return np.array([[1,1,0],[1,0,1],[0,1,1]]), [0]*3, [False]*3, 1
    raise ValueError(model)


class Kernel:
    def __init__(self, x, model, max_terms=5_000_000):
        x = np.asarray(x)
        if x.ndim != 2 or np.any(x < 0) or np.any(x != np.floor(x)):
            raise ValueError('Expected a nonnegative integer count matrix.')
        self.x, self.inverse, self.frequency = np.unique(x.astype(int), axis=0,
                                                       return_inverse=True, return_counts=True)
        self.n, self.d, self.model = len(x), x.shape[1], model
        self.A, self.group, self.scaled, self.g = specification(model, self.d)
        p = self.g + self.d
        self.qu = np.zeros(p)
        self.qs = np.r_[np.zeros(self.g), np.ones(self.d)]
        for k, g in enumerate(self.group):
            (self.qs if self.scaled[k] else self.qu)[g] += 1
        counts, powers, factors, starts, owners = [], [], [], [], []
        for owner, xx in enumerate(self.x):
            starts.append(len(counts))
            def visit(k, remaining, r):
                if k == self.A.shape[1]:
                    c = np.zeros(p)
                    c[self.g:] = remaining
                    power = float(remaining.sum())
                    for kk, rr in enumerate(r):
                        c[self.group[kk]] += rr
                        if self.scaled[kk]: power += rr
                    counts.append(c)
                    powers.append(power)
                    factors.append(-gammaln(np.asarray(r)+1).sum()-gammaln(remaining+1).sum())
                    owners.append(owner)
                    if len(counts) > max_terms:
                        raise MemoryError('Exact enumeration exceeded the declared limit; no truncation was applied.')
                    return
                col = self.A[:, k]
                limit = int(remaining[col.astype(bool)].min())
                for rr in range(limit+1):
                    visit(k+1, remaining-rr*col, r+[rr])
            visit(0, xx.copy(), [])
        self.C = np.asarray(counts)
        self.t = np.asarray(powers)
        self.factor = np.asarray(factors)
        self.start = np.asarray(starts)
        self.owner = np.asarray(owners)
        self.term_frequency = self.frequency[self.owner]

    def evaluate(self, rates, alpha, gradient=False, local=False):
        rates = np.asarray(rates, float)
        if len(rates) != self.C.shape[1] or np.any(rates < 0):
            raise ValueError('Invalid rates')
        logterm = xlogy(self.C, rates).sum(axis=1)+self.factor-self.qu@rates
        if np.isinf(alpha):
            logterm -= self.qs@rates
            et = np.ones(len(self.t))
            elt = np.zeros(len(self.t))
        else:
            B = alpha+self.qs@rates
            shape = alpha+self.t
            logterm += alpha*np.log(alpha)-gammaln(alpha)+gammaln(shape)-shape*np.log(B)
            et = shape/B
            elt = digamma(shape)-np.log(B)
        maxlog = np.maximum.reduceat(logterm, self.start)
        supported = np.isfinite(maxlog)
        shifted = np.full_like(logterm, -np.inf)
        ok = supported[self.owner]
        shifted[ok] = logterm[ok]-maxlog[self.owner[ok]]
        w = np.exp(shifted)
        total = np.add.reduceat(w, self.start)
        lp = np.full_like(maxlog, -np.inf)
        lp[supported] = maxlog[supported]+np.log(total[supported])
        if not gradient and not local:
            return lp[self.inverse]
        if not np.all(supported):
            raise FloatingPointError('Posterior/score is undefined for an observation of zero probability.')
        w /= total[self.owner]
        wf = w*self.term_frequency
        ec = wf@self.C
        mean_t = wf@et
        grad = ec-rates*(self.n*self.qu+mean_t*self.qs)
        if not np.isinf(alpha):
            grad = np.r_[grad, alpha*(self.n*(np.log(alpha)+1-digamma(alpha))
                                     +wf@elt-mean_t)]
        result = {'row_logp': lp[self.inverse], 'loglik':float(self.frequency@lp),
                  'gradient_log_parameters':grad}
        if local:
            result.update(weights=w, E_counts=np.column_stack([
                np.add.reduceat(w*self.C[:,k],self.start) for k in range(self.C.shape[1])]),
                E_tau=np.add.reduceat(w*et,self.start),
                E_log_tau=np.add.reduceat(w*elt,self.start))
        return result


def moment_diagnostic(x):
    x = np.asarray(x, float)
    n,d = x.shape
    mu = x.mean(axis=0)
    centered = x-mu
    covariance = centered.T@centered/n
    delta = np.diag(covariance)-mu
    result = {'n':n,'means':mu.tolist(),'excess_variances':delta.tolist(),
              'valid':bool(np.all(delta>0))}
    pairs = []
    for j in range(d):
        for k in range(j+1,d):
            if delta[j] <= 0 or delta[k] <= 0:
                pairs.append({'j':j,'k':k,'valid':False})
                continue
            D = covariance[j,k]-np.sqrt(delta[j]*delta[k])
            psi_c = centered[:,j]*centered[:,k]-covariance[j,k]
            psi_j = centered[:,j]**2-covariance[j,j]-centered[:,j]
            psi_k = centered[:,k]**2-covariance[k,k]-centered[:,k]
            psi = psi_c-.5*np.sqrt(delta[k]/delta[j])*psi_j-.5*np.sqrt(delta[j]/delta[k])*psi_k
            sigma2 = float(np.mean((psi-psi.mean())**2))
            se = np.sqrt(sigma2/n)
            pairs.append({'j':j,'k':k,'valid':bool(se>0),'D':float(D),
                          'se':float(se),'z':float(D/se) if se>0 else None})
    result['pairs']=pairs
    return result


def simulate(rng,n,lambdas,alpha,model,baseline=1.,eta=None,mixing='gamma'):
    lam=np.asarray(lambdas,float); d=len(lam)
    if np.isinf(alpha): tau=np.ones(n)
    elif mixing=='gamma': tau=rng.gamma(alpha,1/alpha,n)
    elif mixing=='lognormal':
        varlog=np.log1p(1/alpha)
        tau=np.exp(rng.normal(-.5*varlog,np.sqrt(varlog),n))
    else: raise ValueError(mixing)
    x=rng.poisson(tau[:,None]*lam)
    if model=='S': return x
    if model=='0': x+=rng.poisson(baseline,(n,d))
    elif model=='I': x+=rng.poisson(baseline,n)[:,None]
    elif model=='G': x+=rng.poisson(baseline*tau)[:,None]
    elif model=='P':
        if eta is None or not 0<=eta<=baseline:raise ValueError('eta must lie in [0,baseline]')
        x+=rng.poisson(eta,n)[:,None]+rng.poisson(baseline-eta,(n,d))
    elif model=='Tglobal':
        x+=rng.poisson(baseline,n)[:,None]+rng.poisson(baseline,(n,d))
    elif model=='Tpair':
        if d!=3: raise ValueError(d)
        pair=rng.poisson(baseline,(n,3))
        x+=pair@np.array([[1,1,0],[1,0,1],[0,1,1]])
    else: raise ValueError(model)
    return x


def pgf(z,rates,alpha,model):
    z=np.asarray(z,float);d=z.shape[-1]
    A,group,scaled,g=specification(model,d)
    rates=np.asarray(rates,float)
    fixed=np.zeros(z.shape[:-1]); mixed=np.sum((1-z)*rates[g:],axis=-1)
    for k,gk in enumerate(group):
        a=rates[gk]*(np.prod(z**A[:,k],axis=-1)-1)
        if scaled[k]:mixed-=a
        else:fixed+=a
    return np.exp(fixed-mixed) if np.isinf(alpha) else np.exp(fixed-alpha*np.log1p(mixed/alpha))


def _fit_kernel(kernel,starts,finite=True,maxiter=600):
    bounds=[(-16.,np.log(max(50.,5*kernel.x.max()+20)))]*kernel.C.shape[1]
    if finite:bounds+=[(np.log(.03),np.log(10000.))]
    records=[]
    def objective(logp):
        rates=np.exp(logp[:-1] if finite else logp)
        alpha=np.exp(logp[-1]) if finite else np.inf
        r=kernel.evaluate(rates,alpha,gradient=True)
        return -r['loglik']/kernel.n,-r['gradient_log_parameters']/kernel.n
    for rates,alpha in starts:
        x0=np.log(np.r_[np.maximum(rates,1e-5),alpha] if finite else np.maximum(rates,1e-5))
        r=minimize(objective,x0,jac=True,method='L-BFGS-B',bounds=bounds,
                   options={'maxiter':maxiter,'ftol':2e-12,'gtol':2e-6,'maxls':30})
        # Actual parameter-space objective is evaluated again, not taken from cache.
        rates=np.exp(r.x[:-1] if finite else r.x)
        alpha=float(np.exp(r.x[-1])) if finite else np.inf
        ll=float(kernel.evaluate(rates,alpha).sum())
        records.append({'rates':rates.tolist(),'alpha':alpha,'loglik':ll,
                        'success':bool(r.success),'message':str(r.message),'nit':int(r.nit),
                        'nfev':int(r.nfev),'grad_inf':float(np.max(np.abs(r.jac))),
                        'shape_upper_bound':bool(finite and alpha>9990),
                        'branch':'finite_gamma' if finite else 'poisson_boundary'})
    return max(records,key=lambda r:r['loglik']),records


def fit(x,model,shared_fit=None,endpoint_fits=None,n_starts=3):
    """Multi-start marginal MLE with explicit zero-shock/zero-frailty closures.

    The boundary candidates are evaluated in the requested model, and the
    best actual likelihood is retained. No chi-square boundary LRT is used.
    """
    tic=time.perf_counter();x=np.asarray(x); d=x.shape[1]
    kernel=Kernel(x,model)
    raw_mu=x.mean(axis=0)
    mu=np.maximum(raw_mu,.05)
    delta=np.maximum(x.var(axis=0)-mu,.05)
    starts=[]
    for frac in [.1,.4,.7][:n_starts]:
        if model=='S':rates=mu.copy()
        elif model=='P':
            b=frac*mu.min();rates=np.r_[b/2,b/2,np.maximum(mu-b,.02)]
        else:
            b=frac*mu.min();rates=np.r_[b,np.maximum(mu-b,.02)]
        alpha=float(np.clip(np.median(rates[-d:]**2/delta),.1,100))
        starts.append((rates,alpha))
    best,records=_fit_kernel(kernel,starts,finite=True)
    candidates=[best]
    if model in ('S','0'):
        rates=raw_mu if model=='S' else np.r_[0.,raw_mu]
        candidates.append({'rates':rates.tolist(),'alpha':np.inf,
                           'loglik':float(kernel.evaluate(rates,np.inf).sum()),
                           'success':True,'branch':'independent_poisson_boundary',
                           'nit':0,'nfev':1,'grad_inf':0.,'shape_upper_bound':False})
    if model in ('I','G'):
        boundary,brecords=_fit_kernel(kernel,starts,finite=False)
        candidates.append(boundary);records.extend(brecords)
    if model in ('0','I','G'):
        if shared_fit is None:shared_fit=fit(x,'S',n_starts=n_starts)
        rates=np.r_[0.,shared_fit['rates']]
        c={**shared_fit,'rates':rates.tolist(),'loglik':float(kernel.evaluate(rates,shared_fit['alpha']).sum()),
           'branch':'zero_baseline_boundary'}
        c.pop('starts',None);candidates.append(c)
    if model=='P':
        if endpoint_fits is None:
            sf=shared_fit if shared_fit is not None else fit(x,'S',n_starts=n_starts)
            endpoint_fits={m:fit(x,m,shared_fit=sf,n_starts=n_starts) for m in ('0','I')}
        for m,f in endpoint_fits.items():
            rates=np.r_[f['rates'][0] if m=='0' else 0.,f['rates'][0] if m=='I' else 0.,f['rates'][1:]]
            c={**f,'rates':rates.tolist(),'loglik':float(kernel.evaluate(rates,f['alpha']).sum()),
               'branch':f'{m}_endpoint'}
            c.pop('starts',None);candidates.append(c)
    best=max(candidates,key=lambda r:r['loglik']).copy()
    best.update(model=model,n=len(x),d=d,seconds=time.perf_counter()-tic,
                enumeration_terms=len(kernel.t),unique_rows=len(kernel.x),
                starts=records,likelihood_range=[min(r['loglik'] for r in records),max(r['loglik'] for r in records)])
    return best
