"""Score the frozen 2023 training fits on all available 2019 test road IDs."""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import nbinom

HERE = Path(__file__).resolve().parent
EMP = HERE.parent
sys.path.insert(0, str(EMP.parent))
from empirical_dec.nb_joint.fit import Likelihood, compile_kernel, design
from empirical_dec.exposure.exposure_analysis import ExposureJoint, ExposureMarginal
from empirical_dec.robust_recording.predict_roads import predict_roads
from empirical_dec.recording_rule.evaluate import score as frozen_score
from empirical_dec.mark_sensitivity.evaluate import geometric_logp, mixture

DRAWS_HASH = '1d025d424f0747824af350b011f56c815b42dfd397bcc9a5805dc298c2203f3b'
MODEL_HASH = '3ff1a84cbc4e28dec6dd4d618a8d1e1f7226e3afc6859d8999407926878eadbf'
MODELS = ('full', 'poisson', 'geometric', 'joint_nb')
COMPARISONS = (('poisson','full'), ('geometric','full'), ('joint_nb','full'),
               ('joint_nb','poisson'), ('joint_nb','geometric'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired(values):
    return {'mean': float(np.mean(values)), 'road_se': float(np.std(values, ddof=1)/np.sqrt(len(values)))}


def sample_panel():
    path = EMP / 'raw/accidentalidad_carretaras.csv'
    split = pd.read_csv(EMP / 'data_2023_with_split.csv')
    raw = pd.read_csv(path, sep=';')
    train_ids = split.loc[split.split.eq('train'), 'NOMBRE']
    test_ids = split.loc[split.split.eq('test'), 'NOMBRE']
    assert len(train_ids) == 348 and len(test_ids) == 150 and split.NOMBRE.is_unique
    train = raw.loc[raw['AÑO'].eq(2023)&raw.NOMBRE.isin(train_ids)].copy()
    by_id = raw.loc[raw['AÑO'].eq(2019)].set_index('NOMBRE', verify_integrity=True)
    selected = test_ids[test_ids.isin(by_id.index)]
    roads = by_id.loc[selected].reset_index()
    assert len(train) == 348 and not set(train_ids)&set(roads.NOMBRE)
    assert roads.NOMBRE.tolist() == selected.tolist()
    assert roads['T.RED'].isin(['B', 'CP', 'CL']).all()
    assert np.isfinite(roads[['LONG.', 'IMD']]).all().all() and (roads[['LONG.','IMD']]>0).all().all()
    counts = roads[['ASV','ACV','HERIDOS','MUERTOS']].to_numpy()
    assert np.isfinite(counts).all() and (counts >= 0).all() and (counts == np.floor(counts)).all()
    return train, roads, sorted(set(test_ids) - set(roads.NOMBRE))


def direct_nb(observations, covariates, exposure, q):
    """An independent SciPy calculation of the joint mass for one posterior draw."""
    b, alpha, theta, size = np.exp(q[10:14])
    beta = q[:10].reshape(2,5).T
    full = ExposureJoint(observations, covariates, exposure).evaluate(b,beta,alpha,rho=1)
    crash = ExposureMarginal(observations, covariates, exposure).evaluate(b,beta,alpha)[:,0]
    c,v = observations.T
    mark = np.full(len(c), -np.inf)
    mark[(c == 0) & (v == 0)] = 0.
    valid = (c > 0) & (v >= c)
    mark[valid] = nbinom.logpmf(v[valid]-c[valid], c[valid]*size, size/(size+theta))
    weight = expit(q[-1])
    return np.logaddexp(np.log1p(-weight) + crash + mark, np.log(weight) + full)


def posterior_predictions(train, roads, x, samples):
    _, z, info = design(train, roads, True)
    ref = (train['LONG.']*train.IMD).mean()
    frozen = json.loads((EMP/'nb_joint/sampler.json').read_text())['design']
    np.testing.assert_allclose(ref, frozen['exposure_reference'], rtol=1e-13)
    np.testing.assert_allclose(info['log_covariate_training_center'],frozen['centers'],atol=1e-13)
    exposure = (roads['LONG.']*roads.IMD).to_numpy()/ref
    m, draws, _ = samples.shape
    chain_mass = np.zeros((m, len(x)))
    max_error = 0.
    with tempfile.TemporaryDirectory() as tmp:
        kernel = Likelihood(compile_kernel(tmp), z, exposure, x)
        buf = np.empty((len(x), 4))
        for ci,chain in enumerate(samples):
            for di,q in enumerate(chain):
                kernel.calc(q, 'nb_mixture', buf)
                if di in (0,draws//2,draws-1):
                    reference = direct_nb(x,z,exposure,q)
                    max_error = max(max_error,float(np.max(np.abs(buf[:,2]-reference))))
                chain_mass[ci] += np.exp(buf[:,2])
    assert max_error < 1e-9 and (chain_mass > 0).all()
    chain_mass /= draws
    logp = np.log(chain_mass.mean(axis=0))
    chain_scores = np.log(chain_mass).mean(axis=1)
    mcse = float(chain_scores.std(ddof=1)/np.sqrt(m))
    return logp, chain_scores, mcse, max_error


def main():
    draws_path = EMP/'nb_joint/draws.npz'
    assert digest(draws_path) == DRAWS_HASH
    assert digest(EMP/'nb_joint/PROTOCOL.md') == MODEL_HASH
    sampler_path = EMP/'nb_joint/sampler.json'
    data_hash = digest(EMP/'raw/accidentalidad_carretaras.csv')
    assert data_hash == json.loads(sampler_path.read_text())['source_sha256']
    train,roads,missing = sample_panel()
    x = np.column_stack([roads.ACV,roads.HERIDOS+roads.MUERTOS]).astype(int)
    valid = ((x[:,0] == 0)&(x[:,1] == 0))|((x[:,0]>0)&(x[:,1] >= x[:,0]))
    results = pd.DataFrame(dict(road=roads.NOMBRE, year=2019, crashes=x[:,0], casualties=x[:,1], compatible=valid))
    fit = json.loads((EMP/'exposure/results/overlapping_victims_fixed.json').read_text())
    marks = json.loads((EMP/'mark_sensitivity/summary.json').read_text())
    fixed = frozen_score(train,roads,fit,marks['mean_extra'])
    assert fixed.road.tolist() == results.road.tolist()
    np.testing.assert_array_equal(fixed[['crashes','casualties']].to_numpy(),x)
    np.testing.assert_array_equal(fixed.valid_record,valid)
    results['full_logp'] = fixed.full_logp
    query = pd.DataFrame(dict(road=roads.NOMBRE,length_km=roads['LONG.'],adt=roads.IMD,
                              road_class=roads['T.RED'],crashes=x[:,0],casualties=x[:,1]))
    benchmark_errors = {}
    for name,core in [('poisson', fixed.marked_logp),('geometric', geometric_logp(fixed,marks['mean_extra']))]:
        weight = marks['training'][name]['posterior_mean']
        results[name+'_logp'],_ = mixture(core,fixed.full_logp,weight)
        independent = predict_roads(query,name)
        assert independent.road.tolist() == results.road.tolist()
        error = abs(independent.query_log_probability-results[name+'_logp']).max()
        assert error < 1e-9
        benchmark_errors[name] = float(error)
    with np.load(draws_path) as archive:
        samples = archive['nb_mixture']
    assert samples.shape == (4,6000,15)
    nb,chains,mcse,kernel_error = posterior_predictions(train,roads,x,samples)
    results['joint_nb_logp'] = nb
    assert np.isfinite(results[[m+'_logp' for m in MODELS]]).all().all()
    scores = {name:float(results[name+'_logp'].mean()) for name in MODELS}
    gains = {}
    for left,right in COMPARISONS:
        diff = results[left+'_logp']-results[right+'_logp']
        results[left+'_minus_'+right] = diff
        gains[left+'_minus_'+right] = paired(diff)
    rate = 1e8/(365*roads['LONG.']*roads.IMD)
    mismatch = (abs(roads.IP-rate*roads.ACV)>1e-9)|(abs(roads.IAT-rate*(roads.ACV+roads.ASV))>1e-9)
    result = dict(year=2019,training_roads=len(train),matched_roads=len(roads),missing_test_ids=missing,
                  observed_violations=int((~valid).sum()),index_discrepancy_road_ids=roads.NOMBRE[mismatch].tolist(),
                  mean_logp=scores,paired=gains,joint_nb_score_mcse=mcse,joint_nb_chain_scores=chains.tolist(),
                  posterior_draws_sha256=DRAWS_HASH,raw_sha256=data_hash,
                  split_sha256=digest(EMP/'data_2023_with_split.csv'),
                  model_record_sha256=digest(EMP/'nb_joint/PROTOCOL.md'),
                  independent_joint_logp_max_error=kernel_error, independent_benchmark_max_error=benchmark_errors)
    results.to_csv(HERE/'road_scores.csv',index=False,float_format='%.12g')
    (HERE/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
