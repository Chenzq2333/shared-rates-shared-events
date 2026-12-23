"""Read saved exposure fits, audit predictions, summarize and plot checks."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.stats import beta as betadist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
HERE=Path(__file__).resolve().parent;EMP=HERE.parent
sys.path.insert(0,str(EMP));from empirical_analysis import write_json,clean,paired_uncertainty,sha


def main():
    fixed=json.loads((HERE/'results/fixed_split_summary.json').read_text());source=pd.read_csv(EMP/'data_2023_with_split.csv').set_index('NOMBRE')
    summary={'fixed_split':[],'folds':[],'audit':{'row_alignment_exact':True}}
    comparison=[];diagnostics=[]
    for r in fixed:
        df=pd.read_csv(HERE/'results'/f"{r['label']}_heldout.csv");assert np.array_equal(df[['x1','x2']].to_numpy(),source.loc[df.road,r['columns']].to_numpy())
        old=pd.read_csv(EMP/'results'/f"{r['pair']}_covariate_heldout.csv");assert df.road.equals(old.road)
        s={'pair':r['pair'],'b':r['marginal_fit']['b'],'alpha':r['marginal_fit']['alpha'],'rho':r['sharing_fit']['rho'],'models':r['models'],'paired':r['paired'],'constant_baseline_comparison':{'log_score_gain':paired_uncertainty(df.M_rho_logp-old.M_eta_logp,df.province),'Brier_gain':paired_uncertainty(old.M_eta_brier-df.M_rho_brier,df.province)},'diagnostic':{}}
        for reference in ['heldout_null_check','heldout_sharing_check']:
            ck=r[reference];ss={}
            for name,v in ck['summary'].items():
                v=dict(v);k=v['upper_exceedances'];B=ck['B'];v['upper_tail_MC_95']=[0 if k==0 else float(betadist.ppf(.025,k,B-k+1)),1 if k==B else float(betadist.ppf(.975,k+1,B-k))]
                arr=np.array(ck['simulated_statistics'][name]);v['MC_se_reference_mean']=float(arr.std(ddof=1)/np.sqrt(B));ss[name]=v
                diagnostics.append({'pair':r['pair'],'reference':reference,'statistic':name,'observed':v['observed'],'reference_mean':v['reference_mean'],'predictive_low':v['reference_95_interval'][0],'predictive_high':v['reference_95_interval'][1],'upper_tail':v['upper_tail_plus_one'],'lower_tail':v['lower_tail_plus_one'],'upper_MC_low':v['upper_tail_MC_95'][0],'upper_MC_high':v['upper_tail_MC_95'][1]})
            s['diagnostic'][reference]=ss
        summary['fixed_split'].append(s)
        for model,m in r['models'].items():comparison.append({'pair':r['pair'],'model':model,'b':s['b'],'alpha':s['alpha'],'rho':m['rho'],'mean_eta_test':m['mean_eta_test'],'log_score':m['mean_log_score'],'mean_p00':m['mean_p00'],'Brier':m['mean_Brier'],'observed_p00':r['test_joint_zero']})
    cvfile=HERE/'results/five_fold_summary.json'
    if cvfile.exists():
        cv=json.loads(cvfile.read_text())
        for pair in ['distinct_accidents','overlapping_victims']:
            rr=[r for r in cv if r['pair']==pair];frames=[]
            for r in rr:
                df=pd.read_csv(HERE/'results'/f"{r['label']}_heldout.csv");assert np.array_equal(df[['x1','x2']].to_numpy(),source.loc[df.road,r['columns']].to_numpy());frames.append(df)
            df=pd.concat(frames);assert len(df)==498 and df.road.nunique()==498
            df.to_csv(HERE/'results'/f'{pair}_out_of_fold_predictions.csv',index=False)
            summary['folds'].append({'pair':pair,'fold_bs':[r['marginal_fit']['b'] for r in rr],'fold_rhos':[r['sharing_fit']['rho'] for r in rr],'fold_log_gain':[r['paired']['M0']['log_score_gain']['mean'] for r in rr],'fold_Brier_gain':[r['paired']['M0']['Brier_gain']['mean'] for r in rr],'OOF_log_gain':float((df.M_rho_logp-df.M0_logp).mean()),'OOF_Brier_gain':float((df.M0_brier-df.M_rho_brier).mean()),'OOF_mean_log_score':df.M_rho_logp.mean(),'OOF_Brier':df.M_rho_brier.mean(),'OOF_mean_p00':df.M_rho_p00.mean(),'observed_p00':df.observed_joint_zero.mean()})
        summary['audit']['any_selected_optimizer_warning']=any(not r['marginal_fit']['success'] for r in cv+fixed)
        summary['audit']['total_nuisance_start_warnings']=sum(not s['success'] for r in cv+fixed for s in r['marginal_fit']['starts'])
        summary['audit']['maximum_perturbed_start_improvement']=max(r['marginal_fit']['perturbed_start_improvement'] for r in cv+fixed)
    summary['audit']['max_fixed_quadrature_error']=max(r['numerical_checks']['independent_quadrature_max_logp_error'] for r in fixed)
    write_json(HERE/'results/report_summary.json',summary)
    pd.DataFrame(comparison).to_csv(HERE/'results/model_comparison.csv',index=False);pd.DataFrame(diagnostics).to_csv(HERE/'results/predictive_checks.csv',index=False)
    plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':8.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(6.4,5.7));blue='#287c8e';red='#ad3f35';black='#22262c'
    titles=['Distinct crash categories','Casualty crashes and casualties']
    for j,r in enumerate(fixed):
        ax=axes[0,j];ck=r['heldout_null_check'];v=ck['summary']['residual_product_scaled'];vals=np.array(ck['simulated_statistics']['residual_product_scaled'])
        # All draws are retained in the histogram, including long tails.
        ax.hist(vals,bins=45,density=True,color=blue,alpha=.7);ax.axvline(0,color='.5',lw=.8,ls=':');ax.axvline(v['observed'],color=red,lw=1.8)
        ax.set_title(f'({chr(97+j)}) {titles[j]}');ax.set_xlabel('Scaled residual-product discrepancy');ax.set_ylabel('Predictive density')
        ax.text(.97,.95,f"Observed {v['observed']:+.3f}\nUpper tail {v['upper_tail_plus_one']:.4f}",transform=ax.transAxes,ha='right',va='top',fontsize=8)
        bx=axes[1,j];ck=r['heldout_sharing_check'];keys=['joint_zero','joint_tail'] if j==0 else ['joint_zero','joint_tail','reverse_order'];labels=['Joint zero','Joint tail'] if j==0 else ['Joint zero','Joint tail','Casualties <\ncasualty crashes']
        mean=np.array([ck['summary'][k]['reference_mean'] for k in keys]);obs=np.array([ck['summary'][k]['observed'] for k in keys]);lo=np.array([ck['summary'][k]['reference_95_interval'][0] for k in keys]);hi=np.array([ck['summary'][k]['reference_95_interval'][1] for k in keys]);x=np.arange(len(keys))
        bx.errorbar(x-.055,mean,yerr=np.vstack([mean-lo,hi-mean]),fmt='o',color=blue,capsize=4,ms=4,label='Frozen prediction')
        bx.scatter(x+.055,obs,marker='D',color=black,s=24,zorder=4,label='Observed')
        bx.set_xticks(x,labels);bx.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));bx.set_ylim(-.015,.20 if j==0 else .56);bx.set_xlim(-.5,len(keys)-.5);bx.set_ylabel('Fraction of held-out roads');bx.set_title(f'({chr(99+j)}) Selected sharing model')
        bx.grid(axis='y',alpha=.15)
    fig.subplots_adjust(left=.11,right=.985,bottom=.20,top=.94,wspace=.39,hspace=.52)
    handles=[Line2D([0],[0],color=blue,marker='o',lw=1,label='Frozen prediction and 95% predictive interval'),Line2D([0],[0],color=black,marker='D',lw=0,label='Observed frequency'),Line2D([0],[0],color=red,lw=1.8,label='Observed discrepancy')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.045),frameon=False,fontsize=8,ncol=1)
    fig.text(.5,.012,'150 test roads. Intervals use 4,999 simulations at the fitted parameters.',ha='center',fontsize=8)
    for ext in ['pdf','png']:fig.savefig(HERE/f'figures/exposure_predictive_checks.{ext}',dpi=200)
    plt.close(fig)
    write_json(HERE/'results/report_manifest.json',{'script_sha256':sha(__file__),'summary_sha256':sha(HERE/'results/report_summary.json'),'source_sha256':sha(HERE/'exposure_analysis.py')})
    print(json.dumps(clean({'fixed':[{k:v for k,v in s.items() if k!='diagnostic'} for s in summary['fixed_split']],'folds':summary['folds'],'audit':summary['audit']}),indent=2))

if __name__=='__main__':main()
