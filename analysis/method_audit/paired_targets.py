"""Separate prediction of a double zero from prediction of the remaining cells.

All contrasts use archived fits and the original test observations. The
conditional contribution is averaged over all observations, with a zero
contribution from a double zero. Scores are in natural logarithms.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.special import rel_entr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "results"
INDEX = ["scenario", "n", "rep"]
COMPARISONS = [("sharing", "anchor"), ("refit", "anchor"), ("sharing", "refit")]


def population_losses():
    info = json.loads((HERE / "projection_results.json").read_text())
    law = info["main"]["finite_eta"]["0.4"]
    p = law["truth_joint_zero"]
    rows = []
    for label, source, objective in [("anchor", "locked_joint_zero", "locked_objective"),
                                      ("refit", "projected_joint_zero", "objective")]:
        q = law[source]
        event = rel_entr(p, q) + rel_entr(1 - p, 1 - q)
        total = law[objective]
        assert 0 < event < total
        rows.append(dict(null=label, double_zero=event, remaining=total-event, joint=total))
    return pd.DataFrame(rows).set_index("null")


def indicator_score(freq, p):
    assert 0 < p < 1
    return freq * np.log(p) + (1 - freq) * np.log1p(-p)


def simulation_scores():
    runs = pd.read_csv(HERE / "simulation_runs.csv").set_index(INDEX, verify_integrity=True).sort_index()
    with (ARCHIVE / "joint_zero_runs.jsonl").open() as stream:
        events = {(x["scenario"], x["n"], x["rep"]): x for x in map(json.loads, stream)}
    with (ARCHIVE / "fitting_runs.jsonl").open() as stream:
        for trial in map(json.loads, stream):
            key = tuple(trial[x] for x in INDEX)
            event = events.pop(key)
            freq = event["test_p00"]
            assert freq == trial["test_pgf"][0]
            null = trial["fits"]["0"]
            assert trial["seed"][-1] == trial["rep"]
            anchor = indicator_score(freq, event["predicted_p00"]["0"])
            runs.loc[key, "event_anchor"] = 0.0
            runs.loc[key, "event_refit"] = indicator_score(freq, null["predicted_pgf"][0]) - anchor
            runs.loc[key, "event_sharing"] = indicator_score(freq, event["predicted_p00"]["P"]) - anchor
            free = trial["fits"]["P"]["test_mean_logp"]
            runs.loc[key, "free_vs_refit"] = free - null["test_mean_logp"]
            runs.loc[key, "scaled_vs_free"] = trial["fits"]["G"]["test_mean_logp"] - free
    assert not events and len(runs) == 1440 and not runs.isna().any().any()
    runs["free_vs_sharing"] = runs["free_vs_refit"] - runs["sharing_vs_refit"]
    runs["score_anchor"] = 0.0
    runs["score_refit"] = runs["joint"]
    runs["score_sharing"] = runs["sharing"]
    return runs


def summarize(frame, group, n):
    rows = []
    for left, right in COMPARISONS:
        binary = frame["event_" + left] - frame["event_" + right]
        joint = frame["score_" + left] - frame["score_" + right]
        parts = dict(double_zero=binary, remaining=joint-binary, joint=joint)
        row = dict(group=group, train_n=n, units=len(frame), left=left, right=right)
        for column, values in parts.items():
            row[column] = values.mean()
            row[column + "_se"] = values.sem()
        rows.append(row)
    return rows


def main():
    population = population_losses()
    runs = simulation_scores()
    rows = []
    for (setting, size), sample in runs.groupby(["scenario", "n"]):
        assert len(sample) == 80
        rows.extend(summarize(sample, setting, size))
    road_data = pd.read_csv(ROOT / "empirical_dec/score_decomposition/roads.csv")
    for pair, sample in road_data.groupby("pair"):
        roads = pd.DataFrame()
        for name, model in [("anchor", "anchored_zero"), ("sharing", "anchored_selected"),
                            ("refit", "jointly_fitted_zero")]:
            fit = sample.loc[sample.model == model].set_index("road", verify_integrity=True)
            is_zero = (fit.x1 == 0) & (fit.x2 == 0)
            log_event = np.where(is_zero, np.log(fit.p_joint_zero), np.log1p(-fit.p_joint_zero))
            np.testing.assert_allclose(log_event, fit.joint_zero_logscore, rtol=0, atol=1e-12)
            np.testing.assert_allclose(fit.joint[is_zero], log_event[is_zero], rtol=0, atol=1e-12)
            roads["event_" + name] = fit.joint_zero_logscore
            roads["score_" + name] = fit.joint
        assert len(roads) == 150 and not roads.isna().any().any()
        rows.extend(summarize(roads, pair, 348))
    targets = pd.DataFrame(rows)
    np.testing.assert_allclose(targets.double_zero + targets.remaining, targets.joint, atol=1e-12)
    free = runs.groupby(["scenario", "n"])[["free_vs_refit", "free_vs_sharing", "scaled_vs_free"]]
    population.to_csv(HERE / "target_population.csv")
    targets.to_csv(HERE / "target_comparisons.csv", index=False)
    free.mean().join(free.sem().add_suffix("_mcse")).to_csv(HERE / "joint_fits.csv")
    print(population)
    print(targets.query("group in ['partial_gamma', 'overlapping_victims'] and train_n >= 348")
          .to_string(index=False))


if __name__ == "__main__":
    main()
