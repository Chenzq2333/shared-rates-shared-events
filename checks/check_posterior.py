"""Check the posterior draws and the predicted number of affected roads in 2018."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

SEED = 20261223
N_STEPS = 96000


def panel(emp):
    """Center the 2018 covariates at the 2023 training means."""
    ids = pd.read_csv(emp / "data_2023_with_split.csv")
    test = ids.loc[ids.split.eq("test"), "NOMBRE"]
    table = pd.read_csv(emp / "raw" / "accidentalidad_carretaras.csv", sep=";")
    rows = table.loc[table["AÑO"].eq(2018) & table.NOMBRE.isin(test)]
    assert len(test) == 150 and len(rows) == rows.NOMBRE.nunique() == 149
    assert (rows.ACV > 0).sum() == 84
    design = json.loads((emp / "nb_joint" / "sampler.json").read_text())["design"]
    x = rows[["LONG.", "IMD"]].to_numpy()
    z = np.column_stack([np.ones(len(rows)), np.log(x) - design["centers"],
                         rows["T.RED"] == "CP", rows["T.RED"] == "CL"])
    return z, x.prod(axis=1) / design["exposure_reference"]


def network(chain, z, exposure):
    # Each draw gives one risk per road after integrating out the local factor.
    b = np.exp(chain[:, 10:11]) * exposure
    alpha = np.exp(chain[:, 11:12])
    loadings = np.exp(chain[:, :5] @ z.T)
    p = -np.expm1(-b - alpha * np.log1p(loadings / alpha))
    means = p.sum(axis=1)
    within = (p * (1 - p)).sum(axis=1).mean()
    between = means.var()
    independent = (p.mean(axis=0) * (1 - p.mean(axis=0))).sum()
    cov = np.cov(p.T, ddof=0)
    pairs = cov[np.triu_indices(len(z), 1)]
    np.testing.assert_allclose(2 * pairs.sum(), within + between - independent, atol=1e-10)
    return dict(mean=means.mean(), independent=independent, shared=within + between,
                conditional_variance=within, variance_of_means=between,
                sum_road_variances=np.trace(cov), net_covariance=2 * pairs.sum(),
                negative_pair_estimates=int((pairs < 0).sum()))


def predictive_totals(samples, z, exposure):
    """Integrate Bernoulli count probabilities with and without a shared draw."""

    def distribution(probs):
        n, m = probs.shape
        out = np.zeros((n, m + 1))
        out[:, 0] = 1.0
        for j in range(m):
            r = probs[:, j:j + 1]
            out[:, 1:j + 2] = out[:, 1:j + 2] * (1 - r) + out[:, :j + 1] * r
            out[:, :1] *= 1 - r
        return out.sum(axis=0)

    samples = samples.reshape(-1, 15)
    total = np.zeros(len(z) + 1)
    risk = np.zeros(len(z))
    for i in range(0, len(samples), 1024):
        u = samples[i:i + 1024]
        alpha = np.exp(u[:, 11:12])
        b = np.exp(u[:, 10:11]) * exposure
        rates = np.exp(u[:, :5] @ z.T)
        p = -np.expm1(-b - alpha * np.log1p(rates / alpha))
        total += distribution(p)
        risk += p.sum(axis=0)
    for label, pmf in (("average first", distribution(risk[None, :] / len(samples))),
                       ("shared", total / len(samples))):
        np.testing.assert_allclose(pmf.sum(), 1.0, atol=1e-10)
        print(label, "interval", np.searchsorted(pmf.cumsum(), [0.025, 0.975]),
              "P(L>=84)", pmf[84:].sum())


def examine(name, samples, z, e, evaluate):
    print(name, samples.shape)
    predictive_totals(samples, z, e)
    diagnostics = evaluate.diagnostics(samples)
    print("Parameter", *next(iter(diagnostics.values())))
    for param, values in diagnostics.items():
        print(param, *(f"{v:.6f}" for v in values.values()))
    print("log b quantiles (5%, 50%, 95%)", np.quantile(samples[:, :, 10], [.05, .50, .95]))
    by_chain = [network(x, z, e) for x in samples]
    combined = network(samples.reshape(-1, samples.shape[-1]), z, e)
    for key, value in combined.items():
        print(key, float(value))
    for key in ("mean", "shared", "net_covariance"):
        estimates = np.array([a[key] for a in by_chain])
        print(key, "by chain", estimates, "MCSE", estimates.std(ddof=1) / np.sqrt(len(estimates)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Project root")
    parser.add_argument("--long", action="store_true", help="Run four longer chains after the roads workflow")
    args = parser.parse_args()
    emp = args.project.resolve() / "empirical_dec"
    sys.path.insert(0, str(emp / "nb_joint"))
    import fit
    import evaluate
    z, e = panel(emp)
    with np.load(emp / "nb_joint" / "draws.npz", allow_pickle=False) as stored:
        samples = stored["nb_mixture"]
    assert samples.shape == (4, 6000, 15)
    examine("archived", samples, z, e, evaluate)
    if args.long:
        _, design, exposure, counts, details = fit.load_roads()
        assert details["training_count"] == 348
        with tempfile.TemporaryDirectory() as temp:
            kernel = fit.Likelihood(fit.compile_kernel(temp), design[:348], exposure[:348], counts[:348])
            longer, metadata = fit.fit_model(kernel, "nb_mixture", SEED, n=N_STEPS, nwarm=4000, thin=4)
        print("Acceptance rates (random walk, independent t)", metadata["production_acceptance_RW_and_t"])
        examine("longer", longer, z, e, evaluate)


if __name__ == "__main__":
    main()
