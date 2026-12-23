"""Exploratory conditional casualty checks and road-prefix sensitivity.

Run python3 empirical_dec/revision_checks/diagnostics.py from the project root.
These discrepancies were chosen after viewing the data. They condition on the
published casualty-crash counts C and the 2023 training estimate of the mean
extra casualties per crash. The predictive intervals and inclusive tails use
independent roads and independent marks with no fallback. In 2021 SG-222 is
included as published. Its negative extra count has zero probability under
both strict models even if a summary of the entire panel looks plausible.

The second calculation holds fits fixed and drops a *score* group at a time.
The group names come from road codes, not spatial coordinates. The 10 groups
are nine named prefixes and one pool of all others. A small-cluster CR1
standard error is included as a sensitivity calculation only.
"""
import csv
import re
from pathlib import Path

import numpy as np
from scipy.stats import nbinom, poisson

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
PREFIXES = {"AV", "BU", "LE", "P", "SA", "SG", "SO", "VA", "ZA"}


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (HERE / f"diagnostics_{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.12g}" if isinstance(v, float) else v
                             for k, v in row.items()})


def count_law(probabilities, observed):
    """Exact Poisson-binomial calculation with nonidentical road probabilities."""
    pmf = np.array([1.0])
    for p in probabilities:
        pmf = np.convolve(pmf, (1 - p, p))
    mean = probabilities.sum()
    np.testing.assert_allclose([pmf.sum(), pmf @ np.arange(len(pmf))], [1., mean])
    lo, hi = np.searchsorted(pmf.cumsum(), [0.025, 0.975])
    return dict(observed=observed, expected_count=mean, q025=lo, q975=hi,
                upper_tail_inclusive=pmf[observed:].sum())


def max_law(law, observed, shift=0):
    """CDF of the maximum is the product of road CDFs. No truncation at an arbitrary count."""
    def quantile(p):
        k = 0
        while np.prod(law.cdf(k)) < p:
            k += 1
        return k + shift

    cutoff = observed - shift - 1
    upper = -np.expm1(law.logcdf(cutoff).sum())
    np.testing.assert_allclose(upper, 1.0 - np.prod(law.cdf(cutoff)), atol=1e-13)
    return dict(observed=observed, expected_count="", q025=quantile(.025),
                q975=quantile(.975), upper_tail_inclusive=upper)


def conditional_checks(year, roads, theta):
    c = np.array([int(r["crashes"]) for r in roads])
    v = np.array([int(r["casualties"]) for r in roads])
    invalid = (v < c) | ((c == 0) & (v > 0))
    outside = [r["road"] for r, flag in zip(roads, invalid) if flag]
    assert outside == (["SG-222"] if year == 2021 else [])
    if outside:
        assert (c[invalid].item(), v[invalid].item()) == (2, 1)

    extra = v - c
    positive = c[c > 0]
    single = c[c == 1]
    for model in ("poisson", "geometric"):
        def law(count):
            if model == "poisson":
                return poisson(count * theta)
            return nbinom(count, 1 / (1 + theta))

        # C=0 forces V=0, so these rows contribute deterministically to the
        # all-road summaries. scipy's negative binomial requires positive size.
        all_positive = law(positive)
        one = law(single)
        np.testing.assert_allclose(all_positive.mean(), positive * theta)
        tail = all_positive.sf(3)
        n = np.count_nonzero
        checks = [
            ("roads_extra_ge4", len(roads), count_law(tail, n(extra >= 4))),
            ("max_extra", len(roads), max_law(all_positive, extra.max())),
            ("roads_V_ge5_given_C1", len(single), count_law(one.sf(3), n(v[c == 1] >= 5))),
            ("max_V_given_C1", len(single), max_law(one, v[c == 1].max(), shift=1)),
            ("roads_V_eq_C_given_Cpos", len(positive),
             count_law(all_positive.pmf(0), n((v == c) & (c > 0)))),
        ]
        for statistic, size, result in checks:
            yield dict(year=year, law=model, statistic=statistic, cohort_n=size,
                       panel_outside_support=len(outside), **result)


def prefix_groups(data):
    groups = {}
    for row in data:
        if row["split"] != "test":
            continue
        road = row["NOMBRE"]
        match = re.match(r"^([A-Z]+)-", road)
        prefix = match.group(1) if match else ""
        name = prefix if prefix in PREFIXES else "regional_multprovince"
        assert row["province"] == name
        groups[road] = prefix if prefix in PREFIXES else "other"
    assert len(groups) == 150 and set(groups.values()) == PREFIXES | {"other"}
    return groups


def contrasts(year, roads, refitted):
    def scores(key):
        return np.array([float(row[key]) for row in roads])

    full = scores("full_logp")
    if year == 2023:
        yield "full_minus_refitted", full - np.array([refitted[r["road"]] for r in roads])
        yield "strict_poisson_minus_full", scores("marked_logp") - full
        yield "strict_poisson_minus_conditioned", scores("marked_logp") - scores("conditioned_logp")
    if year == 2020:
        yield "poisson_mixture_minus_full", scores("robust_logp") - full
    if year == 2019:
        # The transfer file's poisson_logp and geometric_logp already include fallbacks.
        yield "poisson_mixture_minus_full", scores("poisson_logp") - full
        yield "geometric_mixture_minus_poisson_mixture", scores("geometric_logp") - scores("poisson_logp")


def influence(year, label, gain, membership):
    assert np.isfinite(gain).all()
    n = len(gain)
    mean = gain.mean()
    rows, totals = [], []
    for name in sorted(set(membership)):
        inside = membership == name
        totals.append((gain[inside] - mean).sum())
        rows.append(dict(year=year, contrast=label, group=name, group_n=inside.sum(),
                         group_gain=gain[inside].mean(), retained_n=(~inside).sum(),
                         retained_gain=gain[~inside].mean()))
    m = len(rows)
    assert m == 10 and sum(r["group_n"] for r in rows) == n
    # CR1 sandwich for an intercept-only regression of paired differences.
    cr1 = np.sqrt(m / (m - 1) * np.sum(np.square(totals))) / n
    retained = [r["retained_gain"] for r in rows]
    return dict(year=year, contrast=label, roads=n, mean_gain=mean,
                road_se=gain.std(ddof=1) / np.sqrt(n), prefix_cr1_se=cr1,
                groups=m, positive_groups=sum(r["group_gain"] > 0 for r in rows),
                min_retained_gain=min(retained), max_retained_gain=max(retained)), rows


def main():
    data = read("data_2023_with_split.csv")
    train = [r for r in data if r["split"] == "train"]
    crashes, casualties = [sum(float(r[k]) for r in train) for k in ("ACV", "casualties")]
    assert (len(train), crashes, casualties) == (348, 485, 701)
    theta = (casualties - crashes) / crashes
    groups = prefix_groups(data)
    refitted = {r["road"]: float(r["joint"]) for r in read("score_decomposition/roads.csv")
                if r["pair"] == "overlapping_victims" and r["model"] == "jointly_fitted_zero"}
    assert set(refitted) == set(groups)
    panel = read("robust_recording/predictions.csv") + read("transfer_2019/road_scores.csv")
    tails, summary, details = [], [], []
    for year in range(2023, 2018, -1):
        roads = [r for r in panel if int(r["year"]) == year]
        expected = set(groups) - ({"AV-927"} if year <= 2020 else set())
        assert len(roads) == len(expected) and {r["road"] for r in roads} == expected
        tails.extend(conditional_checks(year, roads, theta))
        membership = np.array([groups[r["road"]] for r in roads])
        for label, gain in contrasts(year, roads, refitted):
            row, by_group = influence(year, label, gain, membership)
            summary.append(row)
            details.extend(by_group)

    # Verify the existing equality diagnostic before extending it to 2020 and 2019.
    for row in read("mark_sensitivity/equal_counts.csv"):
        if row["cohort"] != "all_positive":
            continue
        match, = [r for r in tails if r["year"] == int(row["year"]) and
                  r["law"] == row["mark_law"] and r["statistic"] == "roads_V_eq_C_given_Cpos"]
        assert match["observed"] == int(row["observed_equal_roads"])
        assert match["q025"] == int(row["predictive_q025"]) and match["q975"] == int(row["predictive_q975"])
        np.testing.assert_allclose(match["expected_count"], float(row["expected_equal_roads"]), atol=1e-8)
        np.testing.assert_allclose(match["upper_tail_inclusive"], float(row["upper_tail_inclusive"]), atol=1e-10)
    write("conditional", tails)
    write("prefix_summary", summary)
    write("prefix_details", details)


if __name__ == "__main__":
    main()

