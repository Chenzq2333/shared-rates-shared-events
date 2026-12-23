"""Draw the training count tables and predictive checks for the road paper."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mc
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'empirical_dec'
F = ROOT / 'figures'
ink, teal, rust, gray = '#172E43', '#006F70', '#AA461E', '#516477'
plt.rcParams.update({'pdf.fonttype':42, 'font.family':'DejaVu Sans',
    'text.color':ink, 'axes.labelcolor':ink, 'xtick.color':ink, 'ytick.color':ink,
    'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,
    'axes.edgecolor':'#A1B1BB','font.size':10.4,'axes.titleweight':'bold'})
def save(fig, name):
    fig.savefig(F / (name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

def training():
    d = pd.read_csv(E/'data_2023_with_split.csv').query("split=='train'")
    a,c,v = [d[x].to_numpy(int) for x in ['ASV','ACV','casualties']]
    assert len(d)==348 and (c==0).sum()==185 and ((c==0)&(a>0)).sum()==133
    assert ((c==0)==(v==0)).all() and (v>=c).all()
    assert tuple(d.loc[d.NOMBRE=='SO-920',['ASV','ACV','HERIDOS','MUERTOS']].iloc[0])==(52,1,6,0)
    assert (c.sum(),v.sum())==(485,701)
    redge=[0,1,2,3,4,5,np.inf]
    aedge=[0,1,3,6,11,21,np.inf]
    tab=[np.histogram2d(c,b,bins=(redge,edge))[0].astype(int)
         for b,edge in [(a,aedge),(v,redge)]]
    cols=[['0','1–2','3–5','6–10','11–20','21+'],['0','1','2','3','4','5+']]
    fig,axs=plt.subplots(1,2,figsize=(7.65,3.68))
    fig.subplots_adjust(left=.094,right=.993,bottom=.193,top=.845,wspace=.18)
    cmap=mc.LinearSegmentedColormap.from_list('teal',['#F0F6F5','#9AD7CD','#287C7B','#10384D'])
    for k,ax in enumerate(axs):
        ax.set_title(['A   Two crash categories','B   Crashes and people'][k],fontsize=12,loc='left',pad=12)
        ax.spines['bottom'].set_visible(False)
        ax.set_xlim(-.5,5.5);ax.set_ylim(-.5,5.5)
        ax.set_xticks(range(6),cols[k]);ax.set_yticks(range(6),cols[1])
        ax.tick_params(axis='both',length=0,pad=4,labelsize=10)
        ax.set_xlabel(['Crashes without casualties','People injured or killed'][k],labelpad=7)
        if not k: ax.set_ylabel('Crashes with casualties',labelpad=7)
        for (i,j),n in np.ndenumerate(tab[k]):
            blocked=k==1 and (i>j or i==0 and j>0)
            if blocked: assert not n
            color=cmap(np.log1p(n)/np.log(186)) if not blocked else '#F9EEE8'
            ax.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor=color,edgecolor='white',lw=1.5))
            ax.text(j,i,'×' if blocked else str(n),ha='center',va='center',
                    color=rust if blocked else ('white' if n>=16 else ink if n else '#69818D'),
                    fontsize=11.8 if n>=10 else 10.8,fontweight='bold' if n>=10 else 'normal')
        assert tab[k].sum()==348
        ax.add_patch(Rectangle((-.487,-.47),5.974,.94,fill=False,edgecolor=ink,lw=1.4))
    save(fig,'training_roads')

def prediction():
    d=pd.read_csv(E/'robust_recording/predictions.csv').query('year==2023').set_index('road').sort_index()
    base=pd.read_csv(E/'poisson_baseline/heldout.csv').query("pair=='overlapping_victims'").set_index('road').sort_index()
    raw=pd.read_csv(E/'score_decomposition/roads.csv').query("pair=='overlapping_victims'")
    ref=raw[raw.model=='jointly_fitted_zero'].set_index('road').sort_index()
    anchor=raw[raw.model=='anchored_zero'].set_index('road').sort_index()
    full=raw[raw.model=='anchored_full'].set_index('road').sort_index()
    constant=pd.read_csv(E/'results/overlapping_victims_covariate_heldout.csv').set_index('road').sort_index()
    split=pd.read_csv(E/'data_2023_with_split.csv')
    assert len(split)==498 and ((split.ASV==0)&(split.ACV==0)).sum()==71
    test=split.loc[split.split=='test'].set_index('NOMBRE').sort_index()
    obs=int(d.observed_zero.sum())
    assert obs==74 and (d.crashes==0).sum()==obs and (d.casualties==0).sum()==obs
    for table in [base,ref,anchor,full,constant,test]:
        assert d.index.equals(table.index) and len(d)==150
        if 'x1' in table:
            np.testing.assert_array_equal(d[['crashes','casualties']],table[['x1','x2']])
    # Reconstruct constant-baseline marginal probabilities at the archived training fit.
    fixed=json.loads((E/'results/overlapping_victims_covariate.json').read_text())
    m=fixed['marginal_fit']
    assert m['b']==0
    center=fixed['design']['log_covariate_training_center']
    z=np.column_stack([np.ones(len(test)), np.log(test[['LONG.','IMD']].values)-center,
                       test['T.RED']=='CP', test['T.RED']=='CL'])
    lam=np.exp(z @ np.array(m['beta']))
    def zero(rate):
        return np.exp(-m['alpha']*np.log1p(rate/m['alpha']))
    np.testing.assert_allclose(constant.M0_p00,zero(lam.sum(axis=1)),rtol=0,atol=1e-11)
    np.testing.assert_allclose(anchor[['p1_zero','p2_zero']],full[['p1_zero','p2_zero']])
    np.testing.assert_allclose(d.marked_p00,full.p1_zero)
    np.testing.assert_allclose(full.p1_zero-d.full_p00,d.full_zero_crashes_positive_casualties,atol=1e-10)
    fits=[('Independent Poisson',base.independent_p00,base.independent_logp,
           np.exp(-base.independent_mu1),np.exp(-base.independent_mu2)),
          ('Constant baseline',constant.M0_p00,constant.M0_logp,zero(lam[:,0]),zero(lam[:,1])),
          ('Anchored null',d.zero_p00,d.zero_logp,anchor.p1_zero,anchor.p2_zero),
          ('Full sharing',d.full_p00,d.full_logp,full.p1_zero,full.p2_zero),
          ('Refitted null',ref.p_joint_zero,ref.joint,ref.p1_zero,ref.p2_zero),
          ('Conditioned',d.conditioned_p00,d.conditioned_logp,d.conditioned_p00,d.conditioned_p00),
          ('Per crash',d.marked_p00,d.marked_logp,d.marked_p00,d.marked_p00)]
    rows=[]
    for name,p,ll,pc,pv in fits:
        mass=np.array([1.])
        for v in p: mass=np.convolve(mass,[1-v,v])
        lo,hi=np.searchsorted(np.cumsum(mass),[.025,.975])
        rows.append((name,p.sum(),lo,hi,ll.mean(),mass[obs:].sum(),pc.sum(),pv.sum()))
    summary=pd.DataFrame(rows,columns=['model','expected_zeros','lo','hi','log_score','upper_tail','expected_c_zero','expected_v_zero'])
    print(summary.to_string(index=False))
    summary.to_csv(E/'poisson_baseline'/'checks.csv',index=False,float_format='%.12g')
    s=pd.read_csv(E/'score_decomposition/double_zero_check.csv')
    np.testing.assert_allclose(summary.iloc[[4,3,5,6]][['expected_zeros','lo','hi']],s[['expected_zeros','q025','q975']],atol=1e-8)
    fig=plt.figure(figsize=(7.68,7.72))
    fig.text(.012,.963,'A   How many roads have zeros in both columns?',size=12,weight='bold')
    ax=fig.add_axes([.247,.525,.355,.35])
    ax.set_xlim(24,91);ax.set_ylim(-.52,6.54)
    ax.set_xticks([30,40,50,60,70,80,90])
    row_labels = {'Per crash':'Strict per crash', 'Conditioned':r'Full sharing given $\mathcal{S}$'}
    ax.set_yticks(range(7),[row_labels.get(r[0],r[0]) for r in rows][::-1])
    ax.tick_params(axis='y',length=0,pad=8,labelsize=10.1)
    ax.tick_params(axis='x',length=3,pad=5,labelsize=9.4)
    ax.set_xlabel('Double zeros out of 150 roads',labelpad=6,fontsize=10)
    ax.grid(axis='x',color='#DCE5E9',lw=.75)
    ax.axvline(obs,color=rust,lw=1.5,ls='--')
    ax.text(obs,6.87,'74 observed',color=rust,weight='bold',fontsize=9.8,ha='center')
    xpos=[101,118,135,154]
    for x,lab in zip(xpos,['Both 0','C = 0','V = 0','Log score']):
        ax.text(x,6.87,lab,color=gray,weight='bold',ha='center',fontsize=9.4,clip_on=False)
    for j,(name,mean,lo,hi,score,_,c0,v0) in enumerate(rows):
        y=6-j
        col=[gray,gray,ink,ink,gray,teal,teal][j]
        ax.plot([lo,hi],[y,y],lw=2.2,color=col,solid_capstyle='round')
        ax.plot([lo,hi],[y,y],marker='|',ms=8,color=col,ls='None')
        ax.scatter([mean],[y],s=67,color=col,zorder=5,edgecolor='white',lw=1.1)
        for x,val in zip(xpos,[mean,c0,v0,score]):
            label=f'{val:.2f}' if x!=xpos[-1] else f'{val:.3f}'.replace('-','−')
            ax.text(x,y,label,ha='center',va='center',clip_on=False,color=col,
                    fontsize=10.1,weight='bold' if x==xpos[0] else 'normal')
    for y in [4.5,2.5,1.5]:
        ax.axhline(y,xmin=-.655,xmax=2.08,lw=.6,color='#D6E1E4',clip_on=False)
    fig.text(.012,.405,'B   Where does full sharing put the probability?',size=12,weight='bold')
    ax=fig.add_axes([.018,.083,.964,.273]);ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
    values=np.array([d.full_p00.mean(),1-d.full_p00.mean()-d.full_impossible.mean(),
                     d.full_zero_crashes_positive_casualties.mean(),d.full_reversal.mean()])
    assert abs(values.sum()-1)<1e-10 and round(100*values[2:].sum(),2)==24.38
    colors=['#155569',teal,'#E8A97E','#AB4A25']
    labels=['Both zero','At least one casualty per crash', 'Casualties without a casualty crash','Fewer casualties than casualty crashes']
    math=['C = V = 0','1 ≤ C ≤ V','C = 0 < V','V < C']
    for j,(left,value,clr) in enumerate(zip(np.r_[0.,np.cumsum(values)[:-1]],values,colors)):
        ax.add_patch(Rectangle((left,.677),value,.28,facecolor=clr,edgecolor='white'))
        ax.text(left+value/2,.817,f'{value:.2%}',ha='center',va='center',weight='bold',
                color=ink if j==2 else 'white',size=9.4 if j>=2 else 10.7)
        x=[.001,.001,.455,.455][j];y=.476-.227*(j%2)
        ax.add_patch(Rectangle((x,y-.037),.017,.074,fc=clr))
        ax.text(x+.03,y,labels[j],va='center',fontsize=9.9)
        ax.text(x+.03,y-.096,math[j],va='center',color=gray,fontsize=9.6)
    save(fig,'road_predictions')
if __name__=='__main__':
    training()
    prediction()
