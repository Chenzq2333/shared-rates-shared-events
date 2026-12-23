"""Exploratory prefix pooling for the same five forecast origins as forward.py.

Run python3 -B empirical_dec/risk_checks/prefix_pool.py after forward.py.
On CL and CP roads the intensity is exp(z beta + sigma U_g) times a persistent
Gamma road factor. Each of nine prefixes has an independent N(0,1) effect U_g.
Other identifiers in all training panels are class B, with zero log offset.
This is a grouping by identifier. Coordinates and adjacency are unavailable.
"""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize, brentq
from scipy.special import digamma, expit, gammaln, logsumexp, roots_hermitenorm
from scipy.stats import nbinom

from forward import panel, design, estimate, paired, PREFIXES, TARGETS

HERE = Path(__file__).resolve().parent


class PrefixPanel:
    def __init__(self, train, center):
        assert (train.prefix.eq('other') == train.kind.eq('B')).all()
        self.z = design(train, center)
        self.c = train.C.values
        roads, self.idx = np.unique(train.road, return_inverse=True)
        self.idx = self.idx.ravel()
        self.roads = pd.Index(roads, name='road')
        self.total = np.bincount(self.idx, weights=self.c)
        self.const = gammaln(self.c+1).sum()
        last = train.loc[train.year == train.year.max()].sort_values('road')
        self.last = train.index.get_indexer(last.index)
        self.recent = self.roads.get_indexer(last.road)
        assert np.array_equal(self.idx[self.last], self.recent)
        prefixes = train.groupby('road').prefix.first().reindex(self.roads).values
        self.groups = [np.where(prefixes == p)[0] for p in PREFIXES]
        assert all(len(j) for j in self.groups)
        self.nodes = {n: roots_hermitenorm(n) for n in (21, 43)}

    def integrate(self, pars, order):
        """Gamma factors integrate analytically. Adapt one normal rule per prefix."""
        beta = pars[:-2]
        a, sigma = np.exp(pars[-2]), pars[-1]
        lin = self.z @ beta
        lam = np.exp(lin)
        intensity = np.bincount(self.idx, weights=lam)
        ell = np.log(intensity) - np.log(a)
        post = self.total + a
        # Conditional likelihood at all offsets zero.
        ll = lin @ self.c - self.const + np.sum(gammaln(post)-gammaln(a)
                       + a*np.log(a)-post*np.log(a+intensity))
        x, w = self.nodes[order]
        lw = np.log(w) - .5*np.log(2*np.pi)
        offset = np.zeros((len(post), order))
        logw = np.broadcast_to(lw, offset.shape).copy()
        dsigma = 0.
        for ids in self.groups:
            y, shape, base = self.total[ids].sum(), post[ids], ell[ids]
            def slope(u):
                return sigma*(y - shape @ expit(base+sigma*u))-u
            # Strict log concavity, bracket from the derivative at zero.
            hi = abs(slope(0.)) + 1.
            mode = brentq(slope, -hi, hi)
            p = expit(base+sigma*mode)
            sd = (1+sigma**2*(shape @ (p*(1-p))))**(-.5)
            u = mode + sd*x
            offset[ids] = sigma*u
            lograte = np.logaddexp(0., base[:, None]+sigma*u)
            relative = y*sigma*u - shape @ (lograte-np.logaddexp(0., base)[:, None])
            raw = lw + relative + np.log(sd) + .5*(x*x-u*u)
            correction = logsumexp(raw)
            ll += correction
            logw[ids] = raw-correction
            # Posterior average of the conditional likelihood score.
            gradient = y - shape @ expit(base[:, None]+sigma*u)
            dsigma += np.exp(raw-correction) @ (gradient*u)

        weights = np.exp(logw)
        lp = ell[:, None]+offset
        expected = np.sum(weights*expit(lp), axis=1)
        logratio = np.sum(weights*np.logaddexp(0., lp), axis=1)
        db = self.z.T @ (self.c - lam*(post*expected/intensity)[self.idx])
        da = a*np.sum(digamma(post)-digamma(a)-logratio+1-post*(1-expected)/a)
        return -ll, -np.r_[db, da, dsigma], (a, post, lam, intensity, offset, logw)

    def issue(self, pars, order):
        a, post, lam, intensity, offset, logw = self.integrate(pars, order)[-1]
        s = self.recent
        # Divide both Gamma posterior rate and forecast loading by exp(offset).
        rate = a*np.exp(-offset[s])+intensity[s, None]
        p = rate/(rate+lam[self.last, None])
        shape = post[s, None]
        prob = -np.expm1(logsumexp(logw[s]+shape*np.log(p), axis=1))
        assert np.all((prob >= 0) & (prob <= 1))
        return self.roads[s], prob, (logw[s], p, shape)


def fit(train, base):
    obj = PrefixPanel(train, base['center'])
    null = np.r_[base['beta'], np.log(base['alpha']), 0.]
    assert abs(obj.integrate(null, 21)[0]+base['loglik']) < 1e-8
    starts = []
    for scale in (.02, .15, .5):
        init = null.copy()
        init[-1] = scale
        opt = minimize(lambda v: obj.integrate(v, 21)[:2], init, jac=True,
                       method='L-BFGS-B', bounds=[(-12.,12.)]*5+[(-6.,8.),(0.,2.)],
                       options=dict(gtol=5e-8, ftol=1e-14, maxiter=400, maxls=40))
        assert opt.success
        starts.append(opt)
    best = min(starts, key=lambda o: o.fun)
    fitted = best.x if best.fun < -base['loglik']-1e-8 else null
    assert np.max(abs(fitted[:-1])) < 6. and fitted[-1] < 2.
    val, grad, _ = obj.integrate(fitted, 43)
    discrepancy = abs(val-obj.integrate(fitted, 21)[0])
    assert discrepancy < 1e-6 and np.max(abs(grad)) < .003
    assert sum(abs(opt.fun-val)<1e-6 for opt in starts) >= 2
    direction = np.cos(np.arange(len(fitted)))
    point = fitted + .05*direction
    step = 1e-5*direction
    fd = (obj.integrate(point+step,43)[0]-obj.integrate(point-step,43)[0])/2e-5
    err = abs(fd-obj.integrate(point,43)[1]@direction)
    assert err < 1e-4
    info = dict(alpha=float(np.exp(fitted[-2])), beta=fitted[:-2].tolist(),
                sigma=float(fitted[-1]), training_loglik_gain=float(-val-base['loglik']),
                loglik_by_start=[float(-o.fun) for o in starts],
                max_gradient=float(max(abs(grad))), directional_error=float(err),
                quadrature_loglik_error=float(discrepancy))
    return obj, fitted, info


def score(pred, actual):
    roads, positive, (lw, p, shape) = pred
    c = actual.loc[roads, 'C'].to_numpy()
    lp = logsumexp(lw+nbinom.logpmf(c[:,None], shape, p), axis=1)
    return pd.DataFrame(dict(logp=lp, brier=(positive-(c > 0))**2,
                             positive=positive), index=roads)


def main():
    start = time.perf_counter()
    data = panel()
    archive = pd.read_csv(HERE/'forward_scores.csv').set_index(['year','road'])
    annual, results = {}, []
    for t in TARGETS:
        train = data.loc[data.year < t]
        base = estimate(train)
        obj, fitted, info = fit(train,base)
        forecasts = [obj.issue(fitted, n) for n in (21,43)]
        reset = obj.issue(np.r_[base['beta'], np.log(base['alpha']), 0.], 43)
        actual = data.loc[data.year == t].set_index('road')
        low, full = [score(f, actual) for f in forecasts]
        error = np.max(abs((low-full).values))
        assert error < 1e-7
        info['quadrature_max_prediction_error'] = float(error)
        baseline = score(reset, actual)
        target = archive.loc[t].loc[baseline.index]
        np.testing.assert_allclose(baseline.values, target[['history_logp','history_brier',
                                                          'history_positive']].values, atol=1e-9, rtol=0)
        diff = pd.DataFrame(dict(gain=full.logp-baseline.logp, reduction=baseline.brier-full.brier,
                                 over_fixed=full.logp-target.prefix_logp,
                                 fixed_reduction=target.prefix_brier-full.brier))
        info.update(n=len(full), log_gain=paired(diff.gain), brier_reduction=paired(diff.reduction))
        annual[t] = info
        results.append(diff)
        print(t, info['sigma'], info['training_loglik_gain'], info['log_gain']['mean'],
              info['brier_reduction']['mean'], flush=True)
    all_rows = pd.concat(results, keys=TARGETS, names=['year','road'])
    assert len(all_rows)==2477
    later = all_rows.loc[2020:]
    out = dict(contrast='Random prefix offsets vs persistent road risk alone. Positive favors pooling.',
               quadrature_orders=[21,43], annual=annual, log_gain=paired(all_rows.gain),
               brier_reduction=paired(all_rows.reduction),
               excluding_first_origin=dict(log_gain=paired(later.gain),
                                            brier_reduction=paired(later.reduction)),
               versus_fixed_prefix=dict(log_gain=paired(all_rows.over_fixed),
                                        brier_reduction=paired(all_rows.fixed_reduction)))
    (HERE/'prefix_pool_results.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
    print(out['log_gain'], out['brier_reduction'], 'seconds',round(time.perf_counter()-start,2))


if __name__ == '__main__':
    main()
