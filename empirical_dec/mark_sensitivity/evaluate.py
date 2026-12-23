"""Compare geometric and Poisson extra casualties per casualty crash."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad, quad_vec
from scipy.optimize import brentq
from scipy.stats import nbinom, poisson


HERE = Path(__file__).resolve().parent
RECORDING = HERE.parent / "robust_recording"


def geometric_logp(rows, theta):
    """Use the archived crash marginal and change only the conditional marks."""
    crashes = rows.crashes.to_numpy(dtype=int)
    extra = rows.casualties.to_numpy(dtype=int) - crashes
    valid = (extra >= 0) & ((crashes > 0) | (extra == 0))
    poisson_joint = rows.marked_logp.to_numpy()
    np.testing.assert_array_equal(valid, np.isfinite(poisson_joint))
    geometric_joint = poisson_joint.copy()
    nonzero = valid & (crashes > 0)
    c, e = crashes[nonzero], extra[nonzero]
    geometric_joint[nonzero] += (
        nbinom.logpmf(e, c, 1 / (1 + theta)) - poisson.logpmf(e, c * theta)
    )
    return geometric_joint


def fit_weight(valid_lp, fallback_lp):
    """Fit the constrained MLE and integrate the Beta(1,99) posterior."""
    ratios = np.exp(fallback_lp - valid_lp)
    increments = ratios - 1

    def derivative(weight):
        return (increments / ((1 - weight) + weight * ratios)).sum()

    if derivative(0) <= 0:
        mle = 0.0
    elif derivative(1) >= 0:
        mle = 1.0
    else:
        mle = brentq(derivative, 0, 1, xtol=1e-14)

    def density(weight):
        log_likelihood_ratio = np.log1p(weight * increments).sum()
        return np.exp(log_likelihood_ratio + 98 * np.log1p(-weight))

    normalizer = quad(density, 0, 1, epsabs=1e-13, epsrel=1e-11)[0]
    mean = quad(lambda w: w * density(w), 0, 1, epsabs=1e-13, epsrel=1e-11)[0] / normalizer
    assert np.isfinite(mean) and 0 < mean < 1
    def allocation_integrand(weight):
        return density(weight) * (weight * ratios) / ((1 - weight) + weight * ratios)

    allocations = quad_vec(allocation_integrand, 0, 1, epsabs=1e-13, epsrel=1e-11)[0] / normalizer
    # E[w|Z,D]=(1+sum Z)/(n+100) for the primary Beta(1,99) prior.
    np.testing.assert_allclose((1 + allocations.sum()) / (len(ratios) + 100), mean, atol=1e-12)
    fit = dict(slope_at_zero=float(derivative(0)), mle=float(mle), posterior_mean=float(mean))
    return fit, allocations


def mixture(structural_lp, fallback_lp, weight):
    joint = np.logaddexp(np.log1p(-weight) + structural_lp, np.log(weight) + fallback_lp)
    return joint, np.exp(np.log(weight) + fallback_lp - joint)


def average(x):
    return float(x.mean()) if np.isfinite(x).all() else "-Infinity"


def paired(x):
    return dict(mean=float(x.mean()), road_se=float(x.std(ddof=1) / np.sqrt(len(x))))


def main():
    train = pd.read_csv(RECORDING / "training.csv")
    test = pd.read_csv(RECORDING / "predictions.csv")
    assert len(train) == train.road.nunique() == 348
    assert not set(train.road).intersection(test.road)
    assert set(test.year) == {2023, 2022, 2021, 2020}
    assert not test.duplicated(["year", "road"]).any()
    n_crashes = int(train.crashes.sum())
    n_extra = int((train.casualties - train.crashes).sum())
    theta = n_extra / n_crashes
    assert (n_extra, n_crashes) == (216, 485)
    train["geometric_logp"] = geometric_logp(train, theta)
    test["geometric_logp"] = geometric_logp(test, theta)

    output = dict(extra_casualties=n_extra, crashes=n_crashes, mean_extra=theta,
                  conditional_mark_variance=dict(poisson=theta, geometric=theta * (1 + theta)),
                  training={}, years={})
    for mark, column in [("poisson", "marked_logp"), ("geometric", "geometric_logp")]:
        fit, allocations = fit_weight(train[column].to_numpy(), train.full_logp.to_numpy())
        w = fit["posterior_mean"]
        selected = train.road.eq("SO-920")
        assert selected.sum() == 1
        so = train.loc[selected].iloc[0]
        fit["SO-920"] = dict(crashes=int(so.crashes), casualties=int(so.casualties),
                             structural_logp=float(so[column]), full_logp=float(so.full_logp),
                             full_to_structural_ratio=float(np.exp(so.full_logp - so[column])),
                             posterior_allocation=float(allocations[selected][0]))
        fit["training_allocation_above_half"] = train.loc[allocations > .5, "road"].tolist()
        output["training"][mark] = fit
        test[mark + "_mixture"], test[mark + "_responsibility"] = mixture(test[column], test.full_logp, w)
    if "robust_logp" in test:
        np.testing.assert_allclose(test.poisson_mixture, test.robust_logp, atol=1e-9, rtol=0)

    for year, g in test.groupby("year", sort=False):
        valid = g.valid_record
        subset = g.loc[valid]
        means = {column: average(g[column]) for column in (
            "full_logp", "marked_logp", "geometric_logp", "poisson_mixture", "geometric_mixture")}
        entry = dict(n=len(g), invalid=int((~valid).sum()), mean_logp=means,
                     geometric_minus_poisson_mixture=paired(g.geometric_mixture - g.poisson_mixture),
                     geometric_mixture_minus_full=paired(g.geometric_mixture - g.full_logp),
                     geometric_minus_poisson_hard_valid_pairs=paired(subset.geometric_logp - subset.marked_logp),
                     valid_responsibility_above_half=g.loc[valid & (g.geometric_responsibility > .5), "road"].tolist())
        invalid = g.loc[~valid]
        np.testing.assert_allclose(invalid.geometric_responsibility, 1)
        output["years"][int(year)] = entry
    (HERE / "summary.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
