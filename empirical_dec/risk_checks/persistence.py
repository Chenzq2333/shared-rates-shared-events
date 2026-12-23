"""Does sharing only part of the road factor improve the same forecasts?

Run after joint_forward.py. This diagnostic was designed after seeing Figure 6.
The common Gamma rate preserves the original single-year count distribution.
The four persistence estimates use pre-origin crash histories only. In 2019
there was only one past year, so the main comparison excludes this origin.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, logsumexp, roots_genlaguerre
from scipy.stats import nbinom, poisson

from forward import auc, design, paired, panel

HERE = Path(__file__).resolve().parent


class Histories:
    """Exact integrated likelihood for a list of road histories.

    Conditional on persistent Gamma draw u, write each annual count likelihood
    as exp(-lambda*u) times a polynomial in u. Its jth coefficient equals
    lambda**j / j! times the mass of c-j from the baseline and annual factor.
    Multiply the polynomials within each road, then integrate each monomial.
    """
    def __init__(self, records, fit):
        self.a = fit['alpha']
        z = design(records, fit['design']['log_covariate_training_center'])
        self.lam = np.exp(z @ np.asarray(fit['beta'])[:, 0])
        self.b = fit['b'] * (records.km * records.traffic).to_numpy() / fit['exposure_reference']
        self.c = records.C.to_numpy(int)
        self.names, self.group = np.unique(records.road.to_numpy(), return_inverse=True)
        self.parts = [np.flatnonzero(self.group == i) for i in range(len(self.names))]
        self.d = self.a + np.bincount(self.group, weights=self.lam)
        self.degree = int(np.bincount(self.group, weights=self.c).max())
        self.k = np.arange(self.degree+1)
        j = np.arange(self.c.max()+1)[:, None]
        self.scale = np.exp(j*np.log(self.lam) - gammaln(j+1))
        self.t = self.lam / (self.a + self.lam)

    def coefficients(self, h):
        # Recursion from the pgf of Poisson(b) plus NB(shape,1-t).
        shape = (1-h)*self.a
        mass = np.empty_like(self.scale)
        mass[0] = np.exp(-self.b + shape*np.log1p(-self.t))
        carry = np.zeros_like(self.b)
        for k in range(1, len(mass)):
            carry = self.t * (carry + mass[k-1])
            mass[k] = (self.b*mass[k-1] + shape*carry)/k
        return mass

    def loglik(self, h):
        assert 0 <= h <= 1
        shape = h*self.a
        mass = self.coefficients(h)
        if h == 0:
            return np.bincount(self.group, weights=np.log(mass[self.c, np.arange(len(self.c))]))
        polys = np.zeros((len(self.names), self.degree+1))
        for i, idx in enumerate(self.parts):
            p = np.ones(1)
            for r in idx:
                c = self.c[r]
                p = np.convolve(p, self.scale[:c+1,r]*mass[c::-1,r])
            polys[i,:len(p)] = p
        with np.errstate(divide='ignore'):
            log_terms = (np.log(polys) + gammaln(shape+self.k)-gammaln(shape)
                         - self.k*np.log(self.d[:, None]))
        result = shape*np.log(self.a/self.d) + logsumexp(log_terms, axis=1)
        assert np.isfinite(result).all()
        return result

    def quadrature(self, h):
        # Independent check: explicit Poisson/NB convolution and quadrature
        # of the common factor on a road-specific rate scale.
        assert 0 < h < 1 and self.degree < 192
        shape = h*self.a
        u, w = roots_genlaguerre(96, shape-1)
        assert (w > 0).all()
        x = np.arange(self.c.max()+1)[:, None]
        bp = poisson.pmf(x, self.b)
        tp = nbinom.pmf(x, (1-h)*self.a, 1-self.t)
        ans = np.empty(len(self.names))
        for i, idx in enumerate(self.parts):
            val = np.log(w)
            for r in idx:
                c = self.c[r]
                annual = np.convolve(bp[:c+1,r], tp[:c+1,r])[:c+1]
                coef = annual[::-1] * self.scale[:c+1,r]
                val = val + np.log(np.polynomial.polynomial.polyval(u/self.d[i], coef))
            ans[i] = shape*np.log(self.a/self.d[i]) + logsumexp(val)-gammaln(shape)
        return ans


def choose(train, year):
    # Fit by the past C panel likelihood, holding the original marginal fit fixed.
    grid = np.linspace(0, 1, 21)
    ll = np.array([train.loglik(h).sum() for h in grid])
    if year == 2019:
        assert np.ptp(ll) < 1e-9
        return None, ll
    j = int(ll.argmax())
    bounds = grid[max(j-1,0)], grid[min(j+1,len(grid)-1)]
    fit = minimize_scalar(lambda h: -train.loglik(h).sum(), bounds=bounds,
                          method='bounded', options={'xatol':1e-8})
    assert fit.success
    h = fit.x if -fit.fun > ll[j] else grid[j]
    assert train.loglik(h).sum() >= ll.max()-1e-8
    return float(h), ll


def predict(data, fit, archived):
    year = fit['year']
    past = data[data.year < year].copy()
    last = past[past.year == year-1].sort_values('road').copy()
    assert len(past) == fit['training_rows'] and past.year.max() == year-1
    train = Histories(past, fit)
    h, ll = choose(train, year)
    # Only now look up and score the held-out counts. The covariates are lagged.
    out = archived[archived.year == year].set_index('road').loc[train.names].copy()
    assert list(last.road) == list(train.names) and len(last) == len(out)
    out['previous'] = last.C.to_numpy()
    last['year'] = year
    last['C'] = data[data.year == year].set_index('road').loc[train.names,'C'].to_numpy()
    np.testing.assert_array_equal(last.C, out.c)
    observed = Histories(pd.concat([past, last]), fit)
    zero = Histories(pd.concat([past, last.assign(C=0)]), fit)
    for obj in (observed, zero):
        np.testing.assert_array_equal(obj.names, train.names)

    def score(fraction):
        den = train.loglik(fraction)
        lp = observed.loglik(fraction)-den
        risk = -np.expm1(zero.loglik(fraction)-den)
        assert np.isfinite(lp).all() and ((risk > 0)&(risk <= 1)).all()
        return lp, risk

    errors = []
    for endpoint, label in [(0.,'reset'), (1.,'history')]:
        lp, p = score(endpoint)
        errors.extend([np.max(np.abs(lp-out[label+'_logp'])), np.max(np.abs(p-out[label+'_risk']))])
    h_check = h if h is not None and 0 < h < 1 else 0.5
    error = max(np.max(np.abs(x.loglik(h_check)-x.quadrature(h_check)))
                for x in (train, observed, zero))
    assert max(errors) < 1e-9 and error < 1e-9
    out['h'] = h if h is not None else np.nan
    if h is not None:
        out['partial_logp'], out['partial_risk'] = score(h)
    # A fixed half-share is defined even at the first origin.
    out['half_logp'], out['half_risk'] = score(0.5)
    details = dict(year=year, training_rows=len(past), fraction=h,
                   grid_loglik=ll.tolist(), max_endpoint_error=max(errors),
                   quadrature_fraction=h_check, max_quadrature_error=error)
    return out, details


def contrast(df, new, old):
    event = df.c > 0
    p, q = df[new+'_risk'], df[old+'_risk']
    # The same fitted conditional V|C cancels in the joint log difference.
    lp = df[new+'_logp']-df[old+'_logp']
    br = (q-event.astype(int))**2-(p-event.astype(int))**2
    out = dict(log_gain=paired(lp), brier_reduction=paired(br))
    for label, prob in [(new,p),(old,q)]:
        out[label+'_brier'] = float(((prob-event.astype(int))**2).mean())
        out[label+'_risk'] = float(prob.mean())
        # A mean of annual AUCs is undefined when a year lacks either outcome.
        groups = [g for _, g in df.groupby('year')]
        out[label+'_annual_auc'] = (float(np.mean([
            auc(g.c.to_numpy()>0, g[label+'_risk'].to_numpy()) for g in groups]))
            if all((g.c>0).nunique() == 2 for g in groups) else None)
    return out


def summary(df):
    low = df[(df.reset_risk < .2) & (df.previous > 0)]
    stats = dict(n=len(df), roads=df.index.nunique(), low_n=len(low), low_roads=low.index.nunique(),
                 low_events=int((low.c>0).sum()), low_crashes=int(low.c.sum()),
                 low_prior_one=int((low.previous==1).sum()),
                 low_observed=float((low.c>0).mean()),
                 low_fresh=float(low.reset_risk.mean()), low_full=float(low.history_risk.mean()),
                 low_history=contrast(low,'history','reset'),
                 band_history=contrast(df[df.reset_risk<.2],'history','reset'),
                 half_vs_full=contrast(df,'half','history'))
    if df.h.notna().all():
        stats.update(partial_vs_full=contrast(df,'partial','history'),
                     low_partial=contrast(low,'partial','history'))
    return stats


def main():
    data = panel()
    archive = pd.read_csv(HERE/'joint_scores.csv')
    fits = json.loads((HERE/'bridge_results.json').read_text())['fits']
    runs = [predict(data, fit, archive) for fit in fits]
    df = pd.concat([out for out, _ in runs])
    assert len(df)==2477 and len(df.dropna(subset=['h']))==1983
    eligible = df[df.h.notna()]
    assert set(eligible.year) == {2020,2021,2022,2023}
    results = dict(grid=list(np.linspace(0,1,21)), fits=[f for _,f in runs],
                   all=summary(df), eligible=summary(eligible),
                   annual={str(year):summary(g) for year,g in df.groupby('year')})
    fields = ['year','c','previous','h','reset_risk','history_risk','partial_risk',
              'reset_logp','history_logp','partial_logp','half_risk','half_logp']
    df[fields].to_csv(HERE/'persistence_scores.csv', float_format='%.16g')
    (HERE/'persistence.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print('Estimated fractions:', [f['fraction'] for _,f in runs])
    print('Eligible forecasts:', results['eligible']['partial_vs_full'])


if __name__ == '__main__':
    main()

