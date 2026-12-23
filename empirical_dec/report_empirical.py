"""Summarize and plot saved held-out predictions, including numerical readback."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.stats import beta as betadist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from empirical_analysis import paired_uncertainty,write_json,design,pzero,sha,clean
sys.path.insert(0,str(HERE.parent/'predictive_checks'))
from gamma_kernel import log_probability


def wilson(k,n):
    z=1.959963984540054;p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-half,center+half


def main():
    data=pd.read_csv(HERE/'data_2023_with_split.csv');all_years=pd.read_csv(HERE/'raw/accidentalidad_carretaras.csv',sep=';')
    year_audit=[]
    for year,aa in all_years.groupby('AÑO'):
        ex=aa.IMD*365*aa['LONG.'];ip_acv=aa.ACV*1e8/ex;ip_asv=aa.ASV*1e8/ex
        year_audit.append({'year':int(year),'rows':len(aa),'IP_matches_ACV':int(np.isclose(ip_acv,aa.IP,rtol=1e-7,atol=1e-7).sum()),'IP_matches_ASV':int(np.isclose(ip_asv,aa.IP,rtol=1e-7,atol=1e-7).sum()),'ACV_exceeds_victims':int((aa.ACV>aa.MUERTOS+aa.HERIDOS).sum()),'ASV_exceeds_victims':int((aa.ASV>aa.MUERTOS+aa.HERIDOS).sum())})
    write_json(HERE/'results/source_year_audit.json',year_audit)
    raw=all_years.query('`AÑO`==2023').set_index('NOMBRE')
    raw['casualties']=raw.MUERTOS+raw.HERIDOS
    ints=pd.read_csv(HERE/'results/distinct_accidents_intercept_heldout.csv');cov=pd.read_csv(HERE/'results/distinct_accidents_covariate_heldout.csv')
    assert ints.road.equals(cov.road)
    r={'covariates_vs_intercept_log_score_gain':paired_uncertainty(cov.M_eta_logp-ints.M_eta_logp,cov.province),'covariates_vs_intercept_brier_gain':paired_uncertainty(ints.M_eta_brier-cov.M_eta_brier,cov.province),'bootstrap_tail_MC_Clopper_Pearson_95':[float(betadist.ppf(.025,1999,1)),1.0]}
    cv=pd.concat([pd.read_csv(HERE/f'results/distinct_accidents_covariate_fold{f}_heldout.csv').assign(fold=f) for f in range(5)])
    assert len(cv)==498 and cv.road.nunique()==498
    cv.to_csv(HERE/'results/five_fold_out_of_fold_predictions.csv',index=False)
    r['five_fold']={'roads':498,'observed_joint_zero_rate':cv.observed_joint_zero.mean(),'mean_prediction_p00':cv.M_eta_p00.mean(),'mean_log_score':cv.M_eta_logp.mean(),'mean_brier':cv.M_eta_brier.mean(),'all_folds_selected_b_zero':all(json.loads((HERE/f'results/distinct_accidents_covariate_fold{f}.json').read_text())['marginal_fit']['b']==0 for f in range(5))}
    audit={'row_alignment_exact':True,'maximum_independent_quadrature_logp_error':0.,'maximum_analytic_p00_error':0.,'bootstrap_counts_verified':True}
    summaries=json.loads((HERE/'results/fixed_split_summary.json').read_text())
    for s in summaries:
        df=pd.read_csv(HERE/'results'/f"{s['label']}_heldout.csv")
        assert np.array_equal(df[['x1','x2']].to_numpy(),raw.loc[df.road,s['columns']].to_numpy())
        tr=data[data.split=='train'];te=data.set_index('NOMBRE').loc[df.road].reset_index();z,zt,_=design(tr,te,s['covariates'])
        theta=s['marginal_fit'];b=theta['b'];a=theta['alpha'];be=np.array(theta['beta']);lam=np.exp(zt@be)
        assert a!='Infinity'
        chosen=np.unique(np.r_[np.arange(5),np.argsort(df.x1+df.x2)[-10:]])
        for model,e in [('M0',0.),('M_eta',s['sharing_fit']['eta']),('MI',b)]:
            err=np.max(abs(pzero(b,lam,a,e)-df[model+'_p00'].to_numpy()))
            audit['maximum_analytic_p00_error']=max(audit['maximum_analytic_p00_error'],float(err))
            for i in chosen:
                lp=log_probability(df.loc[i,['x1','x2']].to_numpy(float),b,lam[i],a,e)
                err=abs(lp-df.loc[i,model+'_logp']);audit['maximum_independent_quadrature_logp_error']=max(audit['maximum_independent_quadrature_logp_error'],float(err))
        if 'bootstrap_diagnostic'in s:
            bt=s['bootstrap_diagnostic'];stat=np.array(bt['bootstrap_statistics']);n=int((stat>=bt['T_plus']).sum());assert n==bt['exceedances']==1999
    assert audit['maximum_independent_quadrature_logp_error']<1e-10 and audit['maximum_analytic_p00_error']<1e-14
    r['audit']=audit
    write_json(HERE/'results/report_summary.json',r)
    # Equal-size bins use predictions only; outcomes are used only for display.
    sorted_cov=cov.sort_values('M_eta_p00').reset_index(drop=True)
    cal=[]
    for k,idx in enumerate(np.array_split(np.arange(len(cov)),5)):
        c=sorted_cov.iloc[idx];obs=c.observed_joint_zero.mean();lo,hi=wilson(c.observed_joint_zero.sum(),len(c))
        cal.append({'bin':k+1,'n':len(c),'events':int(c.observed_joint_zero.sum()),'mean_predicted':c.M_eta_p00.mean(),'observed':obs,'wilson_low':lo,'wilson_high':hi})
    pd.DataFrame(cal).to_csv(HERE/'results/heldout_calibration_bins.csv',index=False)
    draw_joint_zero(ints, cov, cal)
    # Compact full-precision table supports manuscript values.
    table=[]
    for s in summaries:
        for m,v in s['models'].items():table.append({'pair':s['pair'],'covariates':s['covariates'],'model':m,'b':s['marginal_fit']['b'],'alpha':s['marginal_fit']['alpha'],'eta':v['eta'],'joint_log_score':v['mean_log_score'],'joint_zero_probability':v['mean_p00'],'Brier':v['joint_zero_brier'],'observed_joint_zero':s['test_joint_zero_rate']})
    pd.DataFrame(table).to_csv(HERE/'results/model_comparison.csv',index=False)
    write_json(HERE/'results/report_manifest.json',{'report_script_sha256':sha(__file__),'analysis_script_sha256':sha(HERE/'empirical_analysis.py'),'data_validation_sha256':sha(HERE/'results/data_validation.json'),'raw_csv_sha256':sha(HERE/'raw/accidentalidad_carretaras.csv'),'source_protocol_sha256':sha(HERE/'PROTOCOL.md')})
    print(json.dumps(clean(r),indent=2))

def draw_joint_zero(ints, cov, cal):
    """Render the saved predictions and calibration bins without changing results."""
    plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(6.4,3.9))
    colors=['#6b7280','#287c8e','#20252d'];vals=[ints.M_eta_p00.mean(),cov.M_eta_p00.mean(),cov.observed_joint_zero.mean()]
    ax.bar([0,1],vals[:2],color=colors[:2],width=.57)
    lo,hi=wilson(cov.observed_joint_zero.sum(),len(cov))
    ax.errorbar([2],[vals[2]],yerr=[[vals[2]-lo],[hi-vals[2]]],fmt='D',color=colors[2],capsize=4,ms=5)
    ax.set_xticks([0,1,2],['Intercept\nmodel','Covariate\nmodel','Observed'])
    ax.set_ylim(0,.25);ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.set_ylabel('Joint-zero probability')
    ax.set_title('(a) Mean predictions',fontsize=10)
    for x,v in enumerate(vals):ax.annotate(f'{100*v:.1f}%',(x,v if x<2 else hi),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8.5)
    xx=np.array([v['mean_predicted']for v in cal]);yy=np.array([v['observed']for v in cal]);lo=np.array([v['wilson_low']for v in cal]);hi=np.array([v['wilson_high']for v in cal])
    bx.plot([0,.65],[0,.65],ls='--',color='.55',lw=1)
    bx.errorbar(xx,yy,yerr=np.vstack([yy-lo,hi-yy]),fmt='o',color=colors[1],capsize=3,ms=4)
    bx.set_xlim(-.01,.65);bx.set_ylim(-.01,.72);bx.xaxis.set_major_formatter(PercentFormatter(1,decimals=0));bx.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    bx.set_xlabel('Predicted probability');bx.set_ylabel('Observed frequency');bx.set_title('(b) Joint-zero calibration',fontsize=9.5)
    for axis in (ax,bx):axis.grid(axis='y',alpha=.15);axis.set_axisbelow(True)
    fig.subplots_adjust(left=.105,right=.98,bottom=.30,top=.87,wspace=.53)
    fig.text(.53,.105,'Counts: crashes with casualties and crashes without casualties, 2023.\nBars: fitted probabilities; points: observed frequencies.\nIntervals: 95% Wilson intervals; 30 held-out roads per calibration group.',ha='center',va='center',fontsize=8.5,linespacing=1.45)
    for ext in ['pdf','png']:fig.savefig(HERE/f'figures/road_joint_zero_prediction.{ext}',dpi=200)
    plt.close(fig)

if __name__=='__main__':main()
