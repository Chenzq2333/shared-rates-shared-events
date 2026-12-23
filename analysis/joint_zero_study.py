"""Evaluate joint-zero predictions from archived common-margin fits.

No model is refitted. The independent test-set zero frequency is read from the
original fitting archive. For probability q and true event probability p,
expected Brier score is p(1-p)+(q-p)**2; hence squared probability error is
exactly the excess Brier risk above the oracle, conditional on the fitted q.
"""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math
import numpy as np
from scipy.integrate import quad
from scipy.special import roots_hermitenorm
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from count_models import Kernel, pgf
from fitting_study import SCENARIOS, NS

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('0', 'P', 'I')
TITLES = {
    'null_gamma': 'Shared-rate null',
    'partial_gamma': 'Partial sharing: Gamma',
    'full_gamma': 'Full sharing: Gamma',
    'scaled_gamma': 'All-scaled common count',
    'partial_lognormal': 'Partial sharing: lognormal',
    'symmetric_partial': 'Partial sharing: equal means',
}


def gamma_laplace(s, alpha):
    return math.exp(-s) if math.isinf(alpha) else math.exp(-alpha*math.log1p(s/alpha))


def true_probability(scenario):
    name, model, lam, alpha, eta, mixing = scenario
    baseline = 1.
    s = sum(lam) + (baseline if model == 'G' else 0.)
    audit = {'mixing': mixing}
    if mixing == 'gamma':
        laplace = gamma_laplace(s, alpha)
        audit['evaluation'] = 'analytic Gamma Laplace transform'
    else:
        sigma = math.sqrt(math.log1p(1/alpha))
        mu = -sigma*sigma/2
        def integrand(z):
            return math.exp(-s*math.exp(mu+sigma*z))*math.exp(-z*z/2)/math.sqrt(2*math.pi)
        laplace, err = quad(integrand, -12., 12., epsabs=1e-13, epsrel=1e-13, limit=200)
        nodes, weights = roots_hermitenorm(120)
        independent = float(np.dot(weights, np.exp(-s*np.exp(mu+sigma*nodes)))/math.sqrt(2*math.pi))
        assert abs(laplace-independent) < 1e-12
        audit.update(evaluation='normal-coordinate adaptive quadrature',
                     quadrature_error_estimate=err,
                     omitted_normal_tail_bound=float(2*norm.cdf(-12)),
                     independent_120_node_hermite_error=abs(laplace-independent))
    if model == 'G':
        answer = laplace
    else:
        sharing = 0. if model == '0' else (baseline if model == 'I' else eta)
        answer = math.exp(-2*baseline+sharing)*laplace
    return float(answer), audit


def mcse(values):
    return float(np.std(values, ddof=1)/math.sqrt(len(values)))


def save_csv(name, rows):
    with (ROOT/'results'/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    fit_path = ROOT/'results/locked_margins_runs.jsonl'
    original_path = ROOT/'results/fitting_runs.jsonl'
    records = [json.loads(line) for line in fit_path.read_text().splitlines()]
    original = [json.loads(line) for line in original_path.read_text().splitlines()]
    key = lambda r: (r['scenario'], r['n'], r['rep'])
    original = {key(r): r for r in original}
    counts = Counter((r['scenario'], r['n']) for r in records)
    assert len(records) == len({key(r) for r in records}) == 1440
    assert len(counts) == 18 and set(counts.values()) == {80}
    truths = {s[0]: true_probability(s) for s in SCENARIOS}
    rows, runs = [], []
    errors = {'finite_sum_p00_max_error': 0., 'pgf_p00_max_error': 0.,
              'shared_rate_ratio_max_error': 0., 'brier_identity_max_error': 0.}
    kernel = Kernel(np.array([[0, 0]]), 'P')
    for r in records:
        assert r['failure'] is None
        reference = original[key(r)]
        p = truths[r['scenario']][0]
        empirical = float(reference['test_pgf'][0])
        assert abs(empirical*2000-round(empirical*2000)) < 1e-9
        b, *lam = r['marginal_fit']['rates']
        alpha = r['marginal_fit']['alpha']
        predicted, excess, test_brier = {}, {}, {}
        for model in MODELS:
            eta = r['predictions'][model]['eta']
            q = math.exp(-2*b+eta)*gamma_laplace(sum(lam), alpha)
            assert 0 <= q <= 1
            predicted[model] = q
            excess[model] = (q-p)**2
            test_brier[model] = empirical*(1-q)**2+(1-empirical)*q*q
            independent = math.exp(float(kernel.evaluate([b-eta, eta, *lam], alpha)[0]))
            pgf_value = float(pgf(np.zeros((1, 2)), [b-eta, eta, *lam], alpha, 'P')[0])
            errors['finite_sum_p00_max_error'] = max(errors['finite_sum_p00_max_error'], abs(q-independent))
            errors['pgf_p00_max_error'] = max(errors['pgf_p00_max_error'], abs(q-pgf_value))
            brier_risk = p*(1-q)**2+(1-p)*q*q
            errors['brier_identity_max_error'] = max(errors['brier_identity_max_error'], abs(brier_risk-p*(1-p)-excess[model]))
        errors['shared_rate_ratio_max_error'] = max(errors['shared_rate_ratio_max_error'],
            abs(predicted['P']-math.exp(r['sharing_fit']['eta'])*predicted['0']))
        runs.append(dict(scenario=r['scenario'], n=r['n'], rep=r['rep'],
                         true_p00=p, test_p00=empirical, predicted_p00=predicted,
                         oracle_brier_excess=excess, test_brier=test_brier,
                         oracle_gain={m:excess[m]-excess['P'] for m in ('0','I')},
                         test_gain={m:test_brier[m]-test_brier['P'] for m in ('0','I')}))
    assert max(errors.values()) < 1e-12
    for scenario, *_ in SCENARIOS:
        for n in NS:
            block = [r for r in runs if (r['scenario'],r['n']) == (scenario,n)]
            for model in MODELS:
                pred = [r['predicted_p00'][model] for r in block]
                excess = [r['oracle_brier_excess'][model] for r in block]
                brier = [r['test_brier'][model] for r in block]
                rows.append(dict(scenario=scenario,n=n,model=model,repetitions=len(block),
                    true_p00=truths[scenario][0],mean_predicted_p00=float(np.mean(pred)),
                    mcse_predicted_p00=mcse(pred), mean_oracle_brier_excess=float(np.mean(excess)),
                    mcse_oracle_brier_excess=mcse(excess),mean_test_brier=float(np.mean(brier)),
                    mcse_test_brier=mcse(brier)))
    paired = []
    for scenario, *_ in SCENARIOS:
        for n in NS:
            block = [r for r in runs if (r['scenario'],r['n']) == (scenario,n)]
            for model in ('0','I'):
                oracle = [r['oracle_gain'][model] for r in block]
                empirical = [r['test_gain'][model] for r in block]
                paired.append(dict(scenario=scenario,n=n,comparator=model,repetitions=len(block),
                    mean_oracle_brier_improvement=float(np.mean(oracle)),mcse_oracle_brier_improvement=mcse(oracle),
                    mean_test_brier_improvement=float(np.mean(empirical)),mcse_test_brier_improvement=mcse(empirical)))
    save_csv('joint_zero_summary.csv', rows)
    save_csv('joint_zero_paired.csv', paired)
    (ROOT/'results/joint_zero_runs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in runs))
    (ROOT/'results/joint_zero_summary.json').write_text(json.dumps(rows,indent=2)+'\n')
    (ROOT/'results/joint_zero_paired.json').write_text(json.dumps(paired,indent=2)+'\n')
    table = [r'\begin{tabular}{@{}lrrrrrr@{}}\toprule',
             r'Generating law & $n$ & True & $\eta=0$ & Fitted $\eta$ & $\eta=\widehat b$ & Gain (MCSE)\\\midrule']
    for scenario, *_ in SCENARIOS:
        for n in NS:
            selected = {r['model']:r for r in rows if r['scenario']==scenario and r['n']==n}
            gain = next(r for r in paired if r['scenario']==scenario and r['n']==n and r['comparator']=='0')
            values = [100*selected['0']['true_p00']]+[100*selected[m]['mean_predicted_p00'] for m in MODELS]
            title = TITLES[scenario] if n == NS[0] else ''
            table.append(title+' & '+str(n)+' & '+' & '.join(f'{v:.3f}' for v in values)
                         +f" & {1e4*gain['mean_oracle_brier_improvement']:.3f} ({1e4*gain['mcse_oracle_brier_improvement']:.3f})"
                         +r' \\')
        table.append(r'\addlinespace')
    table.append(r'\bottomrule\end{tabular}')
    (ROOT/'results/joint_zero_table.tex').write_text('\n'.join(table)+'\n')
    metadata = dict(training_fits=1440,cells=18,repetitions_per_cell=80,
        no_refitting=True,no_added_data=True,observed_test_size=2000,
        test_event_frequency_source='fitting_runs.jsonl: test_pgf[0], corresponding to z=(0,0)',
        oracle_metric='(predicted p00 - true p00)^2 = expected Brier score - oracle Brier score',
        improvement_direction='comparator loss minus fitted-sharing loss; positive favors fitted sharing',
        uncertainty='Monte Carlo standard errors across all 80 independently fitted training sets per cell',
        true_probabilities={name:dict(p00=p,**audit) for name,(p,audit) in truths.items()},
        checks=errors,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (fit_path,original_path)})
    (ROOT/'results/joint_zero_validation.json').write_text(json.dumps(metadata,indent=2)+'\n')
    plot(rows)
    print(json.dumps({'validation':metadata,'n1600_rows':[r for r in rows if r['n']==1600],
                     'n1600_paired':[r for r in paired if r['n']==1600]},indent=2))


def plot(rows):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                        'axes.spines.right':False,'pdf.fonttype':42})
    colors = {'0':'#3A7899','P':'#2D7D52','I':'#C17B37'}
    labels = {'0':r'No event sharing ($\eta=0$)', 'P':r'Fitted sharing ($\widehat\eta$)',
              'I':r'Full sharing ($\eta=\widehat b$)'}
    fig, axes = plt.subplots(2,3,figsize=(11.8,7.0))
    for ax,(scenario,title) in zip(axes.flat,TITLES.items()):
        for k,model in enumerate(MODELS):
            subset = [r for r in rows if r['scenario']==scenario and r['model']==model]
            x = np.array([r['n'] for r in subset])*(1+.045*(k-1))
            y = np.array([r['mean_predicted_p00'] for r in subset])*100
            err = np.array([r['mcse_predicted_p00'] for r in subset])*196
            ax.errorbar(x,y,yerr=err,color=colors[model],marker='o',ms=4.5,lw=1.5,capsize=3,label=labels[model])
        ax.axhline(subset[0]['true_p00']*100,color='#303030',ls='--',lw=1.2,label='True probability')
        ax.set_title(title,fontsize=11.5)
        ax.set_xscale('log');ax.set_xticks(NS,[str(n) for n in NS]);ax.set_xlabel('Training sample size')
        ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.16)
    for ax in axes[:,0]: ax.set_ylabel('Predicted joint-zero probability (%)')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.005))
    fig.tight_layout(rect=(0,0,1,.91),h_pad=1.7,w_pad=1.5)
    for ext in ('pdf','png'):
        fig.savefig(ROOT/f'figures/joint_zero_prediction.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    run()
