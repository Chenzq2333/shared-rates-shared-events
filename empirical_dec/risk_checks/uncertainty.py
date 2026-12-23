"""Retrospective predictive check for the number of roads with C > 0.

Run from the project root with python3 -B empirical_dec/risk_checks/uncertainty.py.
The archived joint NB mixture has a common C margin in both components.
At each global draw we integrate local risk exactly and convolve the resulting
Bernoulli laws. Only integration over the global posterior uses MCMC.
No parameters are updated with the evaluation outcomes.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
EMP = HERE.parent


def read_json(path):
    return json.loads((EMP / path).read_text())


def load():
    raw = EMP / "raw/accidentalidad_carretaras.csv"
    split = EMP / "data_2023_with_split.csv"
    draws = EMP / "nb_joint/draws.npz"
    metadata = read_json("transfer_2019/summary.json")
    for path, key in [(raw, "raw"), (split, "split"), (draws, "posterior_draws")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata[key + "_sha256"]
    with np.load(draws, allow_pickle=False) as archive:
        states = archive["nb_mixture"]
    assert states.shape == (4, 6000, 15) and np.isfinite(states).all()
    table = pd.read_csv(raw, sep=";")
    ids = pd.read_csv(split)
    train_ids = set(ids.loc[ids.split == "train", "NOMBRE"])
    test_ids = set(ids.loc[ids.split == "test", "NOMBRE"])
    assert len(train_ids) == 348 and len(test_ids) == 150 and not train_ids & test_ids
    train = table[(table["AÑO"] == 2023) & table.NOMBRE.isin(train_ids)]
    assert train.NOMBRE.nunique() == len(train) == 348
    design = read_json("nb_joint/sampler.json")["design"]
    assert design["columns"] == ["intercept", "log_length_centered", "log_adt_centered",
                                 "class_CP", "class_CL"]
    centers = np.log(train[["LONG.", "IMD"]].to_numpy()).mean(axis=0)
    exposure = (train["LONG."] * train.IMD).mean()
    np.testing.assert_allclose(centers, design["centers"], atol=1e-13, rtol=0.)
    np.testing.assert_allclose(exposure, design["exposure_reference"], rtol=1e-14)
    panels = {}
    for year in (2018, 2019, 2023):
        rows = table[(table["AÑO"] == year) & table.NOMBRE.isin(test_ids)]
        assert test_ids - set(rows.NOMBRE) == (set() if year == 2023 else {"AV-927"})
        assert len(rows) == rows.NOMBRE.nunique() == (150 if year == 2023 else 149)
        assert rows["T.RED"].isin(["CP", "CL", "B"]).all()
        x = rows[["LONG.", "IMD"]].to_numpy()
        assert (x > 0).all()
        z = np.column_stack([np.ones(len(rows)), np.log(x) - design["centers"],
                             rows["T.RED"] == "CP", rows["T.RED"] == "CL"])
        panels[year] = (rows, z, x.prod(axis=1) / design["exposure_reference"])
    return states, panels, metadata["posterior_draws_sha256"]


def risk(states, z, exposure):
    # Parameter order and scales match nb_joint/road_kernel.cpp.
    base = np.exp(states[:, 10:11]) * exposure
    alpha = np.exp(states[:, 11:12])
    crash = np.exp(states[:, :5] @ z.T)
    return -np.expm1(-base - alpha * np.log1p(crash / alpha))


def verify_transformation(flat, panel):
    """Reconstruct all archived 2019 (0,0) pair probabilities, including fallback."""
    rows, z, exposure = panel
    reference = pd.read_csv(EMP / "transfer_2019/road_scores.csv").set_index("road")
    zero = (rows.ACV == 0) & (rows.HERIDOS + rows.MUERTOS == 0)
    z, exposure = z[zero], exposure[zero]
    w = expit(flat[:, 14:15])
    crash_zero = 1. - risk(flat, z, exposure)
    base = np.exp(flat[:, 10:11]) * exposure
    shape = np.exp(flat[:, 11:12])
    loadings = np.exp(flat[:, :5] @ z.T) + np.exp(flat[:, 5:10] @ z.T)
    full_zero = np.exp(-base - shape * np.log1p(loadings / shape))
    mixture = np.log(((1. - w) * crash_zero + w * full_zero).mean(axis=0))
    target = reference.loc[rows.loc[zero, "NOMBRE"], "joint_nb_logp"].to_numpy()
    error = np.max(np.abs(mixture - target))
    assert len(target) > 0 and error < 1e-9
    return {"double_zeros_2019": len(target), "max_abs_log_error": float(error)}


def poisson_binomial(prob):
    """One conditional count law per row, batched to bound memory use."""
    n = prob.shape[1]
    assert np.isfinite(prob).all() and ((0 <= prob) & (prob <= 1)).all()
    out = np.zeros((len(prob), n + 1))
    # Each column indexes a count. Each vector operation runs across draws.
    for start in range(0, len(prob), 256):
        rows = prob[start:start + 256]
        mass = np.zeros((n + 1, len(rows)))
        mass[0] = 1.
        for i, p in enumerate(rows.T):
            shifted = mass[:i + 1] * p
            mass[:i + 1] *= 1. - p
            mass[1:i + 2] += shifted
        out[start:start + len(rows)] = mass.T
    np.testing.assert_allclose(out.sum(axis=1), 1., atol=1e-13, rtol=0.)
    expected = prob.sum(axis=1)
    np.testing.assert_allclose(out @ np.arange(n+1), expected, atol=1e-12, rtol=1e-13)
    return out


def summarize(pmf, observed):
    x = np.arange(len(pmf))
    mean = pmf @ x
    lo, hi = np.searchsorted(pmf.cumsum(), [0.025, 0.975])
    return dict(mean=float(mean), variance=float(pmf @ (x - mean)**2),
                q025=int(lo), q975=int(hi), upper_inclusive=float(pmf[observed:].sum()))


def evaluate(year, panel, states):
    rows, z, exposure = panel
    observed = int((rows.ACV > 0).sum())
    flat = states.reshape(-1, states.shape[-1])
    probs = risk(flat, z, exposure)
    pmfs = poisson_binomial(probs)
    shared = summarize(pmfs.mean(axis=0), observed)
    independent = summarize(poisson_binomial(probs.mean(axis=0, keepdims=True))[0], observed)
    # The independent comparison matches every posterior mean road probability.
    # It therefore removes cross-road covariance without changing the mean.
    within = float((probs * (1 - probs)).sum(axis=1).mean())
    between = float(probs.sum(axis=1).var())
    np.testing.assert_allclose(shared["mean"], independent["mean"], atol=1e-11, rtol=0.)
    np.testing.assert_allclose(shared["variance"], within + between, atol=1e-11, rtol=0.)
    covariance_term = between - probs.var(axis=0).sum()
    np.testing.assert_allclose(shared["variance"] - independent["variance"],
                               covariance_term, atol=1e-11, rtol=0.)
    # A second control fixes the crash coefficients, b and alpha at posterior
    # means on their original scales. Nonlinearity can also shift the forecast.
    center = flat.mean(axis=0, keepdims=True)
    center[0, 10:12] = np.log(np.exp(flat[:, 10:12]).mean(axis=0))
    plugin = summarize(poisson_binomial(risk(center, z, exposure))[0], observed)
    by_chain = [summarize(p, observed) for p in
                pmfs.reshape(states.shape[0], states.shape[1], -1).mean(axis=1)]
    mcse = {k: float(np.std([a[k] for a in by_chain], ddof=1)/np.sqrt(len(by_chain)))
            for k in ["mean", "upper_inclusive", "variance"]}
    fit = read_json("exposure/results/overlapping_victims_fixed.json")["marginal_fit"]
    alpha = fit["alpha"]
    loading = np.exp(z @ np.asarray(fit["beta"])[:, 0])
    fixed = -np.expm1(-fit["b"] * exposure - alpha * np.log1p(loading / alpha))
    reference = summarize(poisson_binomial(fixed[None, :])[0], observed)
    archived = read_json("revision_checks/historical_summary.json")[f"positive_{year}"]["per_crash_check"]
    assert observed == archived["observed"]
    assert all(reference[k] == archived[k] for k in ("q025", "q975"))
    np.testing.assert_allclose([reference["mean"], reference["upper_inclusive"]],
                               [archived["expected_count"], archived["upper_tail_inclusive"]],
                               atol=1e-12, rtol=0.)
    return dict(roads=len(rows), observed=observed, original_fixed=reference,
                nb_posterior_mean_parameters=plugin, nb_independent_mean_risk=independent,
                nb_shared_draw=shared,
                variance_decomposition=dict(expected_conditional_variance=within,
                                            variance_conditional_mean=between,
                                            twice_sum_pair_covariances=float(covariance_term)),
                chain_summaries=by_chain, chain_mcse=mcse,
                nb_shared_draw_pmf_by_count=pmfs.mean(axis=0).tolist())


def main():
    states, panels, digest = load()
    check = verify_transformation(states.reshape(-1, 15), panels[2019])
    result = dict(target="Count of roads with one or more casualty crashes (C > 0).",
                  scope="Retrospective on the same network, conditional on year-specific covariates. "
                        "The model does not identify year effects or spatial dependence.",
                  comparisons="The joint Bayesian NB fit changes the training objective and priors. "
                              "The independent probability comparison isolates the covariance induced "
                              "by sharing one posterior state across roads.",
                  chains=len(states), draws_per_chain=states.shape[1], draws_sha256=digest,
                  validation=check, years={str(y): evaluate(y, panels[y], states) for y in (2018, 2023)})
    (HERE / "uncertainty_results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
