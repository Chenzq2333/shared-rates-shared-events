"""Split each frozen road's joint log score into marginal and pairing terms."""
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EMP = HERE.parent
sys.path.insert(0, str(EMP / 'exposure'))
from exposure_analysis import ExposureJoint, ExposureMarginal, design
from count_models import Kernel

MODELS = {'anchored_zero': ('marginal_fit', 'M0'), 'anchored_full': ('marginal_fit', 'MI'),
          'anchored_selected': ('marginal_fit','M_rho'), 'jointly_fitted_zero': ('joint_null_fit', None)}
CONTRASTS = [('anchored_full','anchored_zero'), ('anchored_selected','anchored_zero'),
             ('jointly_fitted_zero','anchored_zero'), ('anchored_selected','jointly_fitted_zero'),
             ('anchored_full','jointly_fitted_zero')]
MEASURES = ('margin_1','margin_2','marginal_sum','pairing','joint')


def main():
    split=pd.read_csv(EMP/'data_2023_with_split.csv')
    train,test=split.loc[split.split=='train'],split.loc[split.split=='test']
    assert train.NOMBRE.is_unique and test.NOMBRE.is_unique and (len(train),len(test))==(348,150)
    assert not set(train.NOMBRE).intersection(test.NOMBRE)
    root=EMP/'exposure/results'
    _,z,d=design(train,test,True)
    e_ref=(train['LONG.']*train.IMD).mean()
    e=(test['LONG.']*test.IMD).to_numpy()/e_ref
    frames,contrasts=[],[]
    for pair in ('distinct_accidents','overlapping_victims'):
        fit=json.loads((root/(pair+'_fixed.json')).read_text())
        x=test[fit['columns']].to_numpy(int)
        joint0=ExposureJoint(x,z,e,sharing=False)
        joint=ExposureJoint(x,z,e)
        marginal=ExposureMarginal(x,z,e)
        archive=pd.read_csv(root/(pair+'_fixed_heldout.csv')).set_index('road')
        assert archive.index.is_unique and set(archive.index)==set(test.NOMBRE)
        archive=archive.loc[test.NOMBRE]
        np.testing.assert_allclose(archive.E,e,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(archive[['x1','x2']],x)
        np.testing.assert_allclose(e_ref,fit['exposure_reference_training_mean_length_ADT'])
        np.testing.assert_allclose(d['log_covariate_training_center'],fit['design']['log_covariate_training_center'])
        models={}
        for name,(key,old) in MODELS.items():
            p=fit[key]
            b,alpha,beta=p['b'],p['alpha'],np.asarray(p['beta'])
            rho=fit['models'][old]['rho'] if old else 0.0
            m=marginal.evaluate(b,beta,alpha)
            j=(joint if rho>0 else joint0).evaluate(b,beta,alpha,rho)
            lam=np.exp(z@beta)
            marginal_zero=np.exp(-b*e[:,None]-alpha*np.log1p(lam/alpha))
            joint_zero=np.exp(-(2-rho)*b*e-alpha*np.log1p(lam.sum(axis=1)/alpha))
            if old:
                np.testing.assert_allclose(j,archive[old+'_logp'],atol=1e-10,rtol=0)
                np.testing.assert_allclose(joint_zero,archive[old+'_p00'],atol=1e-12,rtol=0)
                np.testing.assert_allclose(m.mean(axis=0),fit['models'][old]['marginal_log_score'],atol=1e-10,rtol=0)
            else:
                np.testing.assert_allclose(j,joint.evaluate(b,beta,alpha,0),atol=1e-10,rtol=0)
            for i in range(len(x)):
                # The selected profiles for these data landed exactly on an
                # endpoint. An independent latent allocation kernel checks the
                # entire joint mass under both the anchor and the joint fit.
                assert rho in (0, 1)
                exact=Kernel(x[i:i+1], 'I' if rho==1 else '0').evaluate(
                    [b*e[i], *lam[i]], alpha)[0]
                np.testing.assert_allclose(exact,j[i],atol=1e-9,rtol=0)
                for k in range(2):
                    alt=Kernel(np.array([[x[i,k]]]),'I').evaluate([b*e[i],lam[i,k]],alpha)[0]
                    np.testing.assert_allclose(alt,m[i,k],atol=1e-9,rtol=0)
            frame=pd.DataFrame(dict(road=test.NOMBRE.to_numpy(),pair=pair,model=name,
                                    x1=x[:,0],x2=x[:,1],exposure=e,baseline=b*e,rho=rho,
                                    margin_1=m[:,0],margin_2=m[:,1],marginal_sum=m.sum(axis=1),
                                    pairing=j-m.sum(axis=1),joint=j,p1_zero=marginal_zero[:,0],
                                    p2_zero=marginal_zero[:,1],p_joint_zero=joint_zero))
            observed_zero=(x==0).all(axis=1)
            frame['joint_zero_brier']=(joint_zero-observed_zero)**2
            frame['joint_zero_logscore']=np.where(observed_zero,np.log(joint_zero),np.log1p(-joint_zero))
            np.testing.assert_allclose(frame.joint,frame.marginal_sum+frame.pairing,atol=1e-13,rtol=0)
            frames.append(frame)
            models[name]=frame.set_index('road')
        for left,right in CONTRASTS:
            diff=models[left][list(MEASURES)]-models[right][list(MEASURES)]
            assert len(diff)==150 and np.isfinite(diff.to_numpy()).all()
            np.testing.assert_allclose(diff.joint,diff.marginal_sum+diff.pairing,atol=1e-13,rtol=0)
            summary=dict(pair=pair,left=left,right=right,n=len(diff))
            for key in MEASURES:
                summary[key+'_gain']=diff[key].mean()
                summary[key+'_se']=diff[key].sem()
            contrasts.append(summary)
    all_rows=pd.concat(frames,ignore_index=True)
    assert len(all_rows)==1200 and not all_rows.duplicated(['road','pair','model']).any()
    all_rows.to_csv(HERE/'roads.csv',index=False)
    terms=all_rows.groupby(['pair','model'],as_index=False)[list(MEASURES)+['p1_zero','p2_zero','p_joint_zero','joint_zero_brier','joint_zero_logscore']].mean()
    terms.to_csv(HERE/'model_means.csv',index=False)
    pd.DataFrame(contrasts).to_csv(HERE/'contrasts.csv',index=False)
    print(pd.DataFrame(contrasts)[['pair','left','right','marginal_sum_gain','marginal_sum_se',
                              'pairing_gain','pairing_se','joint_gain','joint_se']].to_string(index=False))


if __name__=='__main__':
    main()
