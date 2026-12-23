"""Conditional check of equal crash and casualty counts on the original 150 test roads.

Holding each road's observed positive casualty-crash count C fixed, compare the
number of roads recording V=C with the distribution implied by independent
marks. The all-positive cohort keeps SG-222 as a non-equality in 2021. Both
mark laws use the same frozen training mean for extra casualties per crash.
Tail probabilities are descriptive, conditional on the observed crash counts,
independent roads, and the fitted mean. The discrepancy was chosen after
inspection of the records.
"""

import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "recording_rule"


def expected_equalities(year, cohort, rows, model, log_zero_mark_probability):
    counts = np.array([int(row["crashes"]) for row in rows])
    observed = sum(int(row["casualties"]) == int(row["crashes"]) for row in rows)
    probabilities = np.exp(counts * log_zero_mark_probability)

    # The number of roads with V=C is a sum of independent, nonidentical Bernoullis.
    pmf = np.array([1.0])
    for p in probabilities:
        pmf = np.convolve(pmf, [1.0 - p, p])
    expected = probabilities.sum()
    if not (np.isclose(pmf.sum(), 1.0) and np.isclose(pmf @ np.arange(len(pmf)), expected)):
        raise ArithmeticError("Poisson-binomial distribution failed its moment checks.")
    lower, upper = np.searchsorted(np.cumsum(pmf), [0.025, 0.975])
    return {
        "year": year,
        "cohort": cohort,
        "mark_law": model,
        "positive_crash_roads": len(rows),
        "outside_support": sum(row["valid_record"] == "False" for row in rows),
        "observed_equal_roads": observed,
        "expected_equal_roads": f"{expected:.8f}",
        "predictive_q025": int(lower),
        "predictive_q975": int(upper),
        "upper_tail_inclusive": f"{pmf[observed:].sum():.10f}",
    }


def main():
    theta = json.loads((SOURCE / "summary.json").read_text())["theta"]
    with (SOURCE / "predictions.csv").open(newline="") as handle:
        test_roads = [row for row in csv.DictReader(handle) if row["original_test_id"] == "True"]
    results = []
    for year in (2023, 2022, 2021):
        roads = [row for row in test_roads if int(row["year"]) == year]
        if len(roads) != 150 or len({row["road"] for row in roads}) != 150:
            raise ValueError(f"Expected 150 distinct held-out road IDs in {year}.")
        positive = [row for row in roads if int(row["crashes"]) > 0]
        cohorts = {"all_positive": positive}
        if any(row["valid_record"] == "False" for row in positive):
            cohorts["valid_positive_sensitivity"] = [row for row in positive if row["valid_record"] == "True"]
        for cohort, rows in cohorts.items():
            for model, log_p_zero in (("poisson", -theta), ("geometric", -np.log1p(theta))):
                results.append(expected_equalities(year, cohort, rows, model, log_p_zero))

    with (HERE / "equal_counts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
