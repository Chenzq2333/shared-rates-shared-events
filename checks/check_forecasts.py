"""Compare rolling forecasts and measure the influence of SO-920 on the fallback weight."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, roots_legendre
from scipy.stats import nbinom


def paired(delta):
    """Paired mean and descriptive SE clustered by recurring road ID."""
    by_road = (delta - delta.mean()).groupby(level="road").sum()
    g = len(by_road)
    se = np.sqrt(g / (g - 1) * (by_road ** 2).sum()) / len(delta)
    return float(delta.mean()), float(se)


def forecast_checks(project):
    base = project / "empirical_dec" / "risk_checks"

    def scores(name):
        return (pd.read_csv(base / (name + "_scores.csv"))
                .set_index(["road", "year"], verify_integrity=True).sort_index())

    joint, simple, one = map(scores, ["joint", "forward", "single_crash"])
    assert len(joint) == 2477 and joint.index.equals(simple.index) and joint.index.equals(one.index)
    assert joint.index.get_level_values("road").nunique() == 497
    np.testing.assert_array_equal(joint.c, simple.C)
    np.testing.assert_array_equal(joint.c, one.c)
    np.testing.assert_array_equal(joint.v, one.v)
    np.testing.assert_allclose(nbinom.logpmf(simple.C, simple.history_shape, simple.history_prob),
                               simple.history_logp, atol=1e-9, rtol=1e-9)

    # Both forecasts use the same conditional law for V given C.
    diff = simple.history_logp - joint.history_logp
    print("Joint gain over full sharing (nats, SE)", paired(joint.geometric_history - joint.full))
    print("Panel minus additive crash margin (nats, SE)", paired(diff))
    print("Hybrid joint gain over full sharing (nats, SE)",
          paired(joint.geometric_history + diff - joint.full))

    event = ((one.c == 1) & (one.v >= 2)).astype(int)
    np.testing.assert_array_equal(event, one.event)
    probability = one.p_one * one.p_multi_given_one
    np.testing.assert_allclose(probability, one.geometric_history, atol=1e-9)
    print("One casualty crash, predicted and observed", one.p_one.sum(), int((one.c == 1).sum()))
    print("Multiple casualties in one crash, joint, conditional, and observed",
          probability.sum(), one.loc[one.c == 1, "p_multi_given_one"].sum(), event.sum())
    first = (one.full - event) ** 2
    last = (probability - event) ** 2
    print("Brier scores and paired reduction (gain, SE)", first.mean(), last.mean(), paired(first - last))
    print("Annual reductions", (first - last).groupby(level="year").mean().to_dict())
    panel_one = nbinom.pmf(1, simple.history_shape, simple.history_prob)
    hybrid = panel_one * one.p_multi_given_one
    print("Panel-margin sensitivity, expected count, Brier", hybrid.sum(), ((hybrid - event)**2).mean())


def so920_check(project):
    # Omit SO-920 only when estimating the weight.
    path = project / "empirical_dec" / "robust_recording" / "training.csv"
    ratios = pd.read_csv(path).set_index("road", verify_integrity=True)["full_to_marked_ratio"]
    assert len(ratios) == 348
    # The posterior kernel is (1-e)^98 times a product of linear factors in e.
    # Both polynomial degrees, including the extra e in the numerator, are below 512.
    x, w = roots_legendre(256)
    e = (x + 1) / 2
    for values in (ratios, ratios.drop("SO-920")):
        kernel = np.log(w) + 98 * np.log1p(-e)
        kernel += np.log1p(e[:, None] * (values.to_numpy() - 1)).sum(axis=1)
        mean = np.exp(logsumexp(kernel + np.log(e)) - logsumexp(kernel))
        print("Poisson fallback weight for", len(values), "records", mean)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Project root")
    parser.add_argument("--roads", type=Path, help="Directory with the road fits for the SO-920 check")
    args = parser.parse_args()
    forecast_checks(args.project)
    if args.roads:
        so920_check(args.roads)
