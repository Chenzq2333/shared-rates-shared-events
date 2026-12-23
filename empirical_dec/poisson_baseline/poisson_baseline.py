"""Fit independent Poisson regressions and compare the refitted shared-rate model.

Run from the project root with
    python3 empirical_dec/poisson_baseline/poisson_baseline.py

Inputs are the 2023 split and the saved, road-level joint predictions. This
retrospective comparison does not change any of the original train/test fits.
The broader shared-rate model changes the marginal laws as well as dependence.
Its full gain over the regressions therefore includes both terms.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import root
from scipy.stats import poisson

OUTCOMES = ["ASV", "ACV", "casualties"]
PREDICTORS = ["intercept", "log_length_centered", "log_adt_centered", "class_CP", "class_CL"]
PAIRS = {"distinct_accidents": [0, 1], "overlapping_victims": [1, 2]}


def fit_poisson(x, y):
    """Solve the canonical score equations, using the analytic information."""
    start = np.r_[np.log(y.mean()), np.zeros(x.shape[1] - 1)]
    result = root(lambda b: x.T @ (np.exp(x @ b) - y), start,
                  jac=lambda b: (x.T * np.exp(x @ b)) @ x, tol=1e-12)
    # Full column rank and positive fitted means imply strict concavity.
    if not result.success or np.max(np.abs(result.fun)) > 1e-7:
        raise ArithmeticError("Poisson score equations did not converge.")
    return result.x


def predictive_interval(p):
    """Exact Poisson-binomial quantiles for fixed forecasts on independent roads."""
    mass = np.array([1.0])
    for prob in p:
        mass = np.convolve(mass, [1 - prob, prob])
    counts = np.arange(len(mass))
    np.testing.assert_allclose([mass.sum(), mass @ counts], [1, p.sum()], rtol=1e-12)
    return np.searchsorted(mass.cumsum(), [0.025, 0.975])


def analyze(empirical, output):
    data = pd.read_csv(empirical / "data_2023_with_split.csv")
    train = (data.split == "train").to_numpy()
    test = (data.split == "test").to_numpy()
    assert (len(data), train.sum(), test.sum()) == (498, 348, 150)
    assert data.NOMBRE.is_unique and (data["AÑO"] == 2023).all()
    assert set(data["T.RED"]) == {"B", "CL", "CP"}
    np.testing.assert_array_equal(data.casualties, data.MUERTOS + data.HERIDOS)
    y = data[OUTCOMES].to_numpy(float)
    assert (y >= 0).all() and (y == np.floor(y)).all()

    # Same training centering and road-class coding as empirical_analysis.design.
    raw = np.log(data[["LONG.", "IMD"]].to_numpy())
    center = raw[train].mean(axis=0)
    x = np.column_stack([np.ones(len(data)), raw - center,
                         data["T.RED"] == "CP", data["T.RED"] == "CL"])
    assert np.linalg.matrix_rank(x[train]) == x.shape[1]
    coef = np.column_stack([fit_poisson(x[train], col) for col in y[train].T])
    mu = np.exp(x @ coef)
    np.testing.assert_allclose(mu[train].sum(0), y[train].sum(0), rtol=1e-10)
    residuals = (y[train] - mu[train]) / np.sqrt(mu[train])
    df = int(train.sum() - x.shape[1])
    marginal = pd.DataFrame(coef.T, columns=PREDICTORS)
    marginal.insert(0, "outcome", OUTCOMES)
    marginal["train_n"] = train.sum()
    marginal["df"] = df
    marginal["train_mean_log_length"], marginal["train_mean_log_adt"] = center
    marginal["train_total"] = y[train].sum(0)
    marginal["ratio_double_length"] = 2 ** coef[1]
    marginal["ratio_double_adt"] = 2 ** coef[2]
    marginal["pearson_dispersion"] = (residuals ** 2).sum(0) / df

    # The refitted null maximizes joint likelihood at zero sharing.
    # The archived "anchored_zero" fit answers a different question.
    archived = pd.read_csv(empirical / "score_decomposition" / "roads.csv")
    ids = data.loc[test, "NOMBRE"]
    summary, detail = [], []
    for pair, columns in PAIRS.items():
        fits = archived[(archived.pair == pair) &
                        (archived.model == "jointly_fitted_zero")].set_index("road")
        assert fits.index.is_unique and set(fits.index) == set(ids)
        fits = fits.loc[ids]
        obs, pred = y[test][:, columns], mu[test][:, columns]
        np.testing.assert_array_equal(fits[["x1", "x2"]], obs)
        logp = poisson.logpmf(obs, pred).sum(axis=1)
        p00 = np.exp(-pred.sum(axis=1))
        lower, upper = predictive_interval(p00)
        gain = fits.joint.to_numpy() - logp
        margin_gain = fits.marginal_sum.to_numpy() - logp
        pairing = fits.pairing.to_numpy()
        np.testing.assert_allclose(gain, margin_gain + pairing, atol=1e-10, rtol=0)
        n = int(test.sum())
        summary.append(dict(
            pair=pair, train_n=train.sum(), test_n=n,
            train_pearson_residual_correlation=np.corrcoef(residuals[:, columns].T)[0, 1],
            observed_double_zeros=np.all(obs == 0, axis=1).sum(),
            independent_double_zeros=p00.sum(), independent_q025=lower, independent_q975=upper,
            refitted_M0_double_zeros=fits.p_joint_zero.sum(),
            independent_log_score=logp.mean(), refitted_M0_log_score=fits.joint.mean(),
            M0_minus_independent=gain.mean(), paired_se=gain.std(ddof=1) / np.sqrt(n),
            margin_gain=margin_gain.mean(), pairing_gain=pairing.mean(),
            pairing_se=pairing.std(ddof=1) / np.sqrt(n)))
        detail.append(pd.DataFrame(dict(
            road=ids.to_numpy(), pair=pair, x1=obs[:, 0], x2=obs[:, 1],
            independent_mu1=pred[:, 0], independent_mu2=pred[:, 1],
            independent_p00=p00, independent_logp=logp, refitted_M0_logp=fits.joint.to_numpy(),
            M0_minus_independent=gain, margin_gain=margin_gain, pairing_gain=pairing)))

    output.mkdir(parents=True, exist_ok=True)
    pairs = pd.DataFrame(summary)
    for name, table in [("marginals", marginal), ("pairs", pairs),
                        ("heldout", pd.concat(detail, ignore_index=True))]:
        table.to_csv(output / (name + ".csv"), index=False, float_format="%.12g")
    print(marginal[["outcome", "ratio_double_adt", "pearson_dispersion"]].to_string(index=False))
    print(pairs.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empirical", type=Path, default=Path("empirical_dec"))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    analyze(args.empirical, args.output)
