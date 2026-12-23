"""Decompose archived held-out joint scores on the original simulation draws."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from count_models import simulate
from fitting_study import GRID, NS, NTEST, REPS, SCENARIOS

RESULTS = HERE.parents[1] / "results"


def record_key(row):
    return row["scenario"], row["n"], row["rep"]


def mean_margin_scores(test, fit):
    """Convolve the private Poisson baseline with each mixed-Poisson residual."""
    b, *loads = fit["rates"]
    alpha = fit["alpha"]
    means = []
    for j, rate in enumerate(loads):
        counts = test[:, j]
        axis = np.arange(int(counts.max()) + 1)
        if np.isinf(alpha):
            log_mass = poisson.logpmf(axis, b + rate)
        else:
            odds = alpha / (alpha + rate)
            mass = np.convolve(poisson.pmf(axis, b), nbinom.pmf(axis, alpha, odds))
            log_mass = np.log(mass[:len(axis)])
        means.append(log_mass[counts].mean())
    return np.array(means)


def main():
    nulls = {}
    with (RESULTS / "fitting_runs.jsonl").open() as file:
        for line in file:
            run = json.loads(line)
            nulls[record_key(run)] = run["fits"]["0"], run["test_pgf"]
    rows = []
    with (RESULTS / "locked_margins_runs.jsonl").open() as file:
        for line in file:
            run = json.loads(line)
            key = record_key(run)
            joint_null, archived_pgf = nulls.pop(key)
            seed = run["seed"]
            name, law, loads, shape, eta, mix = SCENARIOS[seed[1]]
            assert (name, NS[seed[2]], seed[3]) == key and run["failure"] is None
            rng = np.random.default_rng(np.random.SeedSequence(seed))
            args = dict(baseline=1., eta=eta, mixing=mix)
            simulate(rng, key[1], loads, shape, law, **args)
            test = simulate(rng, NTEST, loads, shape, law, **args)
            actual_pgf = np.prod(GRID[:, None, :] ** test, axis=-1).mean(axis=1)
            np.testing.assert_array_equal(actual_pgf, archived_pgf)
            anchored = run["predictions"]["0"]
            learned = run["predictions"]["P"]
            reference_margin = np.asarray(anchored["test_marginal_logp_sums"]) / NTEST
            np.testing.assert_allclose(reference_margin, mean_margin_scores(test, run["marginal_fit"]),
                                       atol=1e-11, rtol=0)
            np.testing.assert_allclose(reference_margin, np.asarray(learned["test_marginal_logp_sums"]) / NTEST,
                                       atol=1e-11, rtol=0)
            marginal = mean_margin_scores(test, joint_null) - reference_margin
            refit_gain = joint_null["test_mean_logp"] - anchored["test_mean_joint_logp"]
            sharing_gain = learned["test_mean_joint_logp"] - anchored["test_mean_joint_logp"]
            rows.append(dict(scenario=name, n=key[1], rep=key[2], margin1=marginal[0],
                             margin2=marginal[1], marginal=marginal.sum(), joint=refit_gain,
                             pairing=refit_gain - marginal.sum(), sharing=sharing_gain,
                             sharing_vs_refit=sharing_gain - refit_gain))
    assert not nulls and len(rows) == len(NS) * REPS * len(SCENARIOS)
    draws = pd.DataFrame(rows).sort_values(["scenario", "n", "rep"])
    cols = ["margin1", "margin2", "marginal", "pairing", "joint", "sharing", "sharing_vs_refit"]
    groups = draws.groupby(["scenario", "n"])[cols]
    summary = groups.mean().join(groups.sem().add_suffix("_mcse"))
    assert (groups.size() == REPS).all()
    draws.to_csv(HERE / "simulation_runs.csv", index=False)
    summary.to_csv(HERE / "simulation_summary.csv")
    print(summary.xs(1600, level="n")[["marginal", "pairing", "joint", "sharing"]].to_string())


if __name__ == "__main__":
    main()
