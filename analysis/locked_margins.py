"""Additional prediction control with shared composite-marginal estimates."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse, csv, hashlib, json, time, sys
import numpy as np
import scipy
from scipy.special import xlogy, gammaln
from scipy.optimize import minimize, minimize_scalar
from scipy.optimize._numdiff import approx_derivative
from count_models import Kernel, simulate, pgf
from fitting_study import SCENARIOS, NS, NTEST, GRID

ROOT = Path(__file__).resolve().parents[1]
REPS = 80


class MarginalLikelihood:
    def __init__(self, x):
        self.n = len(x)
        self.kernels = [Kernel(x[:, j:j+1], '0') for j in range(2)]

    def evaluate(self, rates, alpha, gradient=False):
        score = np.zeros(4); ll = 0.
        for j, kernel in enumerate(self.kernels):
            if gradient:
                ans = kernel.evaluate([rates[0], rates[j+1]], alpha, gradient=True)
                ll += ans['loglik']; g = ans['gradient_log_parameters']
                score[0] += g[0]; score[j+1] += g[1]
                if np.isfinite(alpha): score[3] += g[2]
            else: ll += kernel.evaluate([rates[0], rates[j+1]], alpha).sum()
        return (ll, score) if gradient else float(ll)


def marginal_fit(x):
    kernel = MarginalLikelihood(x)
    mu = np.maximum(x.mean(axis=0), .05)
    delta = np.maximum(x.var(axis=0)-mu, .05)
    upper = np.log(max(50., 5*x.max()+20))
    records = []
    def run(start, zero):
        bounds = [(-16., upper)]*(2 if zero else 3)+[(np.log(.03), np.log(10000.))]
        def objective(z):
            rates = np.r_[0., np.exp(z[:-1])] if zero else np.exp(z[:-1])
            ll, g = kernel.evaluate(rates, np.exp(z[-1]), gradient=True)
            if zero: g = g[1:]
            return -ll/len(x), -g/len(x)
        ans = minimize(objective, np.log(start), method='L-BFGS-B', jac=True,
                       bounds=bounds, options=dict(maxiter=600, ftol=2e-12, gtol=2e-6, maxls=30))
        rates = np.r_[0., np.exp(ans.x[:-1])] if zero else np.exp(ans.x[:-1])
        alpha = float(np.exp(ans.x[-1]))
        records.append(dict(rates=rates.tolist(), alpha=alpha,
                            loglik=kernel.evaluate(rates, alpha), success=bool(ans.success),
                            message=str(ans.message), nit=int(ans.nit), nfev=int(ans.nfev),
                            grad_inf=float(np.max(np.abs(ans.jac))),
                            branch='zero_baseline' if zero else 'finite_gamma',
                            shape_upper_bound=bool(alpha>9990),
                            initial_parameters=np.asarray(start).tolist()))
    for frac in [.1, .4, .7]:
        b = frac*mu.min(); lam = np.maximum(mu-b, .02)
        a = float(np.clip(np.median(lam**2/delta), .1, 100))
        run(np.r_[b, lam, a], False)
    a0 = np.median(mu**2/delta)
    for factor in [.5, 1., 2.]:
        run(np.r_[mu, np.clip(factor*a0, .1, 100)], True)
    rates = np.r_[0., x.mean(axis=0)]
    records.append(dict(rates=rates.tolist(), alpha=np.inf,
                        loglik=kernel.evaluate(rates, np.inf), success=True,
                        branch='poisson_closure_b_zero', shape_upper_bound=False,
                        message='Exact marginal Poisson MLE; parsimonious b=0 representative',
                        nit=0, nfev=1, grad_inf=0.))
    best = max(records, key=lambda r: r['loglik']).copy()
    best['starts'] = records
    return best


class EtaLikelihood:
    """Exact cached finite expansion, holding b, lambda, alpha constant."""
    def __init__(self, x, theta):
        self.kernel = k = Kernel(x, 'P')
        self.b = float(theta['rates'][0]); lam = np.asarray(theta['rates'][1:])
        self.alpha = alpha = theta['alpha']
        self.base = xlogy(k.C[:, 2:], lam).sum(axis=1)+k.factor-2*self.b
        if np.isinf(alpha): self.base -= lam.sum()
        else:
            shape = alpha+k.t
            self.base += alpha*np.log(alpha)-gammaln(alpha)+gammaln(shape)-shape*np.log(alpha+lam.sum())

    def rows(self, eta):
        k = self.kernel
        terms = self.base+xlogy(k.C[:, 0], self.b-eta)+xlogy(k.C[:, 1], eta)+eta
        maxima = np.maximum.reduceat(terms, k.start)
        ok = np.isfinite(maxima); shifted = np.full_like(terms, -np.inf)
        supported = ok[k.owner]
        shifted[supported] = terms[supported]-maxima[k.owner[supported]]
        sums = np.add.reduceat(np.exp(shifted), k.start)
        lp = np.full_like(maxima, -np.inf); lp[ok] = maxima[ok]+np.log(sums[ok])
        return lp[k.inverse]

    def loglik(self, eta):
        return float(self.rows(float(eta)).sum())


def sharing_fit(likelihood):
    b = likelihood.b
    if b == 0:
        return dict(eta=0., train_loglik=likelihood.loglik(0.), boundary='collapsed_b_zero',
                    success=True, grid_eta=[0.], grid_loglik=[likelihood.loglik(0.)], refinements=[])
    grid = np.linspace(0., b, 33)
    ll = np.array([likelihood.loglik(eta) for eta in grid])
    intervals = [(grid[0], grid[1]), (grid[-2], grid[-1])]
    intervals += [(grid[i-1], grid[i+1]) for i in range(1, 32)
                  if ll[i]>=ll[i-1] and ll[i]>=ll[i+1]]
    candidates = [(float(eta), float(value), True) for eta, value in zip(grid, ll)]
    refinements = []
    for lo, hi in intervals:
        ans = minimize_scalar(lambda eta: -likelihood.loglik(eta), bounds=(lo, hi),
                              method='bounded', options=dict(xatol=1e-8*max(1., b), maxiter=500))
        value = likelihood.loglik(ans.x)
        refinements.append(dict(lower=float(lo), upper=float(hi), eta=float(ans.x),
                                loglik=value, success=bool(ans.success), nfev=int(ans.nfev),
                                message=str(ans.message)))
        candidates.append((float(ans.x), value, bool(ans.success)))
    eta, value, success = max(candidates, key=lambda r: r[1])
    assert value >= max(ll[0], ll[-1])-1e-8
    boundary = 'eta_zero' if eta == 0 else ('eta_b' if eta == b else 'interior')
    return dict(eta=eta, train_loglik=value, boundary=boundary, success=success,
                grid_eta=grid.tolist(), grid_loglik=ll.tolist(), refinements=refinements)


def run_one(job):
    si, ni, rep, reference = job
    name, true, lam, alpha, eta, mix = SCENARIOS[si]; n = NS[ni]
    tic = time.perf_counter()
    out = dict(scenario=name, n=n, rep=rep, seed=[20261028, si, ni, rep], failure=None)
    try:
        rng = np.random.default_rng(np.random.SeedSequence(out['seed']))
        train = simulate(rng, n, lam, alpha, true, baseline=1., eta=eta, mixing=mix)
        test = simulate(rng, NTEST, lam, alpha, true, baseline=1., eta=eta, mixing=mix)
        empirical = np.prod(GRID[:, None, :]**test[None, :, :], axis=-1).mean(axis=1)
        mean_error = float(np.max(np.abs(train.mean(axis=0)-reference['means'])))
        pgf_error = float(np.max(np.abs(empirical-reference['test_pgf'])))
        assert mean_error == pgf_error == 0
        out['replay'] = dict(training_mean_error=mean_error, test_pgf_error=pgf_error)
        theta = marginal_fit(train); out['marginal_fit'] = theta
        b = theta['rates'][0]; a = theta['alpha']; residual = theta['rates'][1:]
        training = EtaLikelihood(train, theta); sharing = sharing_fit(training)
        out['sharing_fit'] = sharing
        testlik = EtaLikelihood(test, theta)
        fit_etas = {'0':0., 'I':b, 'P':sharing['eta']}
        out['predictions'] = {}
        max_row_error = max_sum_error = max_pgf_error = 0.
        marginal_reference = [Kernel(test[:, j:j+1], '0').evaluate([b, residual[j]], a) for j in range(2)]
        marginal_kernels = [Kernel(test[:, j:j+1], 'P') for j in range(2)]
        for model, fitted_eta in fit_etas.items():
            score = testlik.rows(fitted_eta)
            marginals = [marginal_kernels[j].evaluate([b-fitted_eta, fitted_eta, residual[j]], a) for j in range(2)]
            for j in range(2):
                max_row_error = max(max_row_error, float(np.max(np.abs(marginals[j]-marginal_reference[j]))))
                max_sum_error = max(max_sum_error, float(abs(marginals[j].sum()-marginal_reference[j].sum())))
                z = np.linspace(0, 1, 11)[:, None]
                pred = pgf(z, [b-fitted_eta, fitted_eta, residual[j]], a, 'P')
                direct = pgf(z, [b, residual[j]], a, '0')
                max_pgf_error = max(max_pgf_error, float(np.max(np.abs(pred-direct))))
            out['predictions'][model] = dict(eta=fitted_eta, test_mean_joint_logp=float(score.mean()),
                                            finite_joint_score=bool(np.all(np.isfinite(score))),
                                            test_marginal_logp_sums=[float(v.sum()) for v in marginals])
        out['marginal_equality'] = dict(max_row_logp_error=max_row_error,
                                       max_coordinate_total_logp_error=max_sum_error, max_pgf_error=max_pgf_error)
        assert max_sum_error < 1e-10 and max_pgf_error < 1e-13
        out['joint_gain'] = {m:out['predictions']['P']['test_mean_joint_logp']-out['predictions'][m]['test_mean_joint_logp'] for m in ('0', 'I')}
        if rep == 0:
            cache_error = max(float(np.max(np.abs(training.rows(e)-training.kernel.evaluate([b-e,e,*residual],a))))
                              for e in (0., .37*b, b))
            fine = np.linspace(0, b, 513) if b > 0 else np.array([0.])
            fine_ll = np.array([training.loglik(e) for e in fine])
            improvement = float(fine_ll.max()-sharing['train_loglik'])
            out['fixed_case_optimization_audit'] = dict(fine_grid_points=len(fine),
                fine_grid_max_improvement=improvement, exceeds_1e_7=bool(improvement>1e-7),
                cached_kernel_max_abs_error=cache_error)
            assert cache_error < 1e-10
    except Exception as error:
        out['failure'] = repr(error)
    out['seconds'] = time.perf_counter()-tic
    return out


def validate_gradient():
    x = np.array([[0,0],[1,3],[2,1],[4,5],[1,3]])
    m = MarginalLikelihood(x); pars = np.array([.7,.8,1.4,1.9])
    numerical = approx_derivative(lambda z: np.array([m.evaluate(np.exp(z[:3]),np.exp(z[3]))]),
                                   np.log(pars), method='3-point', abs_step=2e-5).ravel()
    _, analytic = m.evaluate(pars[:3],pars[3],gradient=True)
    error = float(np.max(np.abs(analytic-numerical)))
    assert error < 1e-7
    return dict(composite_log_parameter_score_max_abs_error=error)


def summarize(records):
    rows = []
    for name, *_ in SCENARIOS:
        for n in NS:
            block = [r for r in records if r['scenario']==name and r['n']==n]
            good = [r for r in block if r['failure'] is None]
            for m in ('0','I'):
                finite = [r for r in good if np.isfinite(r['joint_gain'][m])]
                diffs = np.array([r['joint_gain'][m] for r in finite])
                etas = np.array([r['sharing_fit']['eta'] for r in good])
                rows.append(dict(scenario=name,n=n,comparator=m,declared_repetitions=80,
                    recorded_repetitions=len(block),computation_failures=len(block)-len(good),
                    finite_pair_count=len(finite),nonfinite_pair_count=len(good)-len(finite),
                    mean_joint_gain=float(diffs.mean()) if len(diffs) else None,
                    mcse_joint_gain=float(diffs.std(ddof=1)/np.sqrt(len(diffs))) if len(diffs)>1 else None,
                    mean_eta=float(etas.mean()) if len(etas) else None,
                    sd_eta=float(etas.std(ddof=1)) if len(etas)>1 else None,
                    marginal_selected_warning=sum(not r['marginal_fit']['success'] for r in good),
                    marginal_any_start_warning=sum(any(not s['success'] for s in r['marginal_fit']['starts']) for r in good),
                    eta_selected_warning=sum(not r['sharing_fit']['success'] for r in good),
                    eta_any_refinement_warning=sum(any(not s['success'] for s in r['sharing_fit']['refinements']) for r in good),
                    poisson_closure_count=sum(r['marginal_fit']['branch']=='poisson_closure_b_zero' for r in good),
                    zero_baseline_count=sum(r['marginal_fit']['rates'][0]==0 for r in good),
                    alpha_upper_bound_count=sum(r['marginal_fit']['shape_upper_bound'] for r in good),
                    eta_zero_count=sum(r['sharing_fit']['eta']==0 for r in good),
                    eta_b_count=sum(r['sharing_fit']['eta']==r['marginal_fit']['rates'][0] for r in good),
                    max_marginal_total_logp_error=max((r['marginal_equality']['max_coordinate_total_logp_error'] for r in good),default=None)))
    (ROOT/'results/locked_margins_summary.json').write_text(json.dumps(rows,indent=2)+'\n')
    with (ROOT/'results/locked_margins_summary.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    labels = ['Affine null (Gamma)','Partial sharing (Gamma)','Full sharing (Gamma)',
              'All-scaled truth','Partial sharing (lognormal)','Equal-loadings partial']
    table = [r'\begin{tabular}{@{}llrrr@{}}\toprule',
             r'Generating law & Endpoint & $n=100$ & $n=400$ & $n=1600$\\\midrule']
    for (name,*_), label in zip(SCENARIOS, labels):
        for model in ('0','I'):
            values = [next(r for r in rows if r['scenario']==name and r['n']==n and r['comparator']==model) for n in NS]
            cells = [f"{1000*r['mean_joint_gain']:+.2f} ({1000*r['mcse_joint_gain']:.2f})" for r in values]
            table.append((label if model=='0' else '')+' & $M_'+model+'$ & '+' & '.join(cells)+r' \\')
        if name != SCENARIOS[-1][0]: table.append(r'\addlinespace')
    table.append(r'\bottomrule\end{tabular}')
    (ROOT/'results/locked_margins_table.tex').write_text('\n'.join(table)+'\n')
    return rows


def draw(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    titles = ['Affine null (Gamma)','Partial sharing (Gamma)','Full sharing (Gamma)',
              'All-scaled truth','Partial sharing (lognormal)','Partial sharing (equal means)']
    # Both pre-specified comparisons are retained. Separate figures prevent
    # the large small-sample full-endpoint losses from hiding the M0 gains.
    for m,color,stem in [('0','#2166ac','locked_margins'),('I','#b35806','locked_margins_full_endpoint')]:
        fig,axes = plt.subplots(2,3,figsize=(10,6.1),layout='constrained')
        for ax,(name,*_),title in zip(axes.flat,SCENARIOS,titles):
            selected = [r for r in rows if r['scenario']==name and r['comparator']==m]
            ax.errorbar(NS,[1000*r['mean_joint_gain'] for r in selected],
                        yerr=[1960*r['mcse_joint_gain'] for r in selected],color=color,marker='o',
                        capsize=3)
            ax.axhline(0,color='.4',lw=.8,ls='--');ax.set_xscale('log');ax.set_xticks(NS,[str(v) for v in NS])
            ax.set_title(title,fontsize=10);ax.set_xlabel('Training sample size');ax.grid(axis='y',alpha=.15)
        for ax in axes[:,0]:ax.set_ylabel('1000 × paired joint log-score gain')
        comparator = r'$M_0$ (zero common baseline)' if m=='0' else r'$M_I$ (fully shared baseline)'
        fig.suptitle('Free sharing vs '+comparator+'\nIdentical fitted margins; 80 paired repetitions per cell',fontsize=12)
        fig.supxlabel('Error bars: ±1.96 Monte Carlo SE; vertical scales vary by panel',fontsize=9)
        for ext in ('pdf','png'):fig.savefig(ROOT/f'figures/{stem}.{ext}',dpi=200)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--from-results',action='store_true');parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();tic=time.perf_counter()
    original=ROOT/'results/fitting_runs.jsonl';original_bytes=original.read_bytes()
    old=[json.loads(line) for line in original_bytes.splitlines()]
    ref={(r['scenario'],r['n'],r['rep']):dict(means=np.array(r['D']['means']),test_pgf=np.array(r['test_pgf'])) for r in old}
    jobs=[(si,ni,rep,ref[(SCENARIOS[si][0],NS[ni],rep)]) for si in range(6) for ni in range(3) for rep in range(REPS)]
    gradient=validate_gradient()
    if args.smoke:
        chosen=[j for j in jobs if j[2]==0 and (j[1]==2 or j[:2]==(0,0))]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:records=list(pool.map(run_one,chosen))
        out=dict(protocol_sha256=hashlib.sha256((ROOT/'analysis/SIMULATIONS.md').read_bytes()).hexdigest(),
                 seconds=time.perf_counter()-tic,gradient_check=gradient,records=records,
                 failure_count=sum(r['failure'] is not None for r in records))
        (ROOT/'results/locked_margins_smoke.json').write_text(json.dumps(out,indent=2)+'\n')
        print(json.dumps(dict(seconds=out['seconds'],failures=out['failure_count'],case_seconds=[r['seconds'] for r in records]),indent=2));return
    path=ROOT/'results/locked_margins_runs.jsonl'
    records=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done={(r['scenario'],r['n'],r['rep']) for r in records}
    remaining=[j for j in jobs if (SCENARIOS[j[0]][0],NS[j[1]],j[2]) not in done]
    if not args.from_results:
        with path.open('a',buffering=1) as f,ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(run_one,j) for j in remaining]
            for future in as_completed(futures):
                r=future.result();records.append(r);f.write(json.dumps(r)+'\n')
                if len(records)%80==0:print(f'{len(records)}/1440 complete; {time.perf_counter()-tic:.1f}s',flush=True)
    assert len(records)==1440
    rows=summarize(records)
    good=[r for r in records if r['failure'] is None]
    audits=[r['fixed_case_optimization_audit'] for r in good if 'fixed_case_optimization_audit' in r]
    meta=dict(completed=len(records),failing_datasets=len(records)-len(good),seconds_this_run=time.perf_counter()-tic,
        run_mode='summary_regeneration' if args.from_results else 'fit_or_resume',
        gradient_check=gradient,fine_grid_audit_cases=len(audits),
        maximum_fine_grid_improvement=max((a['fine_grid_max_improvement'] for a in audits),default=None),
        fine_grid_flags=sum(a['exceeds_1e_7'] for a in audits),
        max_marginal_total_logp_error=max((r['marginal_equality']['max_coordinate_total_logp_error'] for r in good),default=None),
        selected_marginal_warnings=sum(not r['marginal_fit']['success'] for r in good),
        poisson_closure_count=sum(r['marginal_fit']['branch']=='poisson_closure_b_zero' for r in good),
        zero_baseline_count=sum(r['marginal_fit']['rates'][0]==0 for r in good),
        original_results_sha256=hashlib.sha256(original_bytes).hexdigest(),
        protocol_sha256=hashlib.sha256((ROOT/'analysis/SIMULATIONS.md').read_bytes()).hexdigest(),
        source_sha256={s:hashlib.sha256((ROOT/'analysis'/s).read_bytes()).hexdigest() for s in ('locked_margins.py','count_models.py','fitting_study.py')},
        python=sys.version,numpy=np.__version__,scipy=scipy.__version__,workers=args.workers)
    assert original.read_bytes()==original_bytes
    (ROOT/'results/locked_margins_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    if len(good)==1440:draw(rows)
    print(json.dumps(meta,indent=2))


if __name__=='__main__':main()
