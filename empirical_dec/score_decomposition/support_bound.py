"""Check the two support minima using the frozen 2023 conditional margins."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EMP = HERE.parent
sys.path.insert(0, str(EMP / "exposure"))
from exposure_analysis import design


def main():
    source = pd.read_csv(EMP / "data_2023_with_split.csv")
    train, test = source[source.split == "train"], source[source.split == "test"]
    frozen = json.loads((EMP / "exposure/results/overlapping_victims_fixed.json").read_text())
    fit = frozen["marginal_fit"]
    exposure = test["LONG."] * test.IMD / frozen["exposure_reference_training_mean_length_ADT"]
    b = exposure.to_numpy() * fit["b"]
    alpha = fit["alpha"]
    z = design(train, test, True)[1]
    rates = np.exp(z @ np.asarray(fit["beta"]))
    zero = np.exp(-b[:, None] - alpha * np.log1p(rates / alpha))
    one = zero * (b[:, None] + alpha * rates / (alpha + rates))
    full00 = np.exp(-b - alpha * np.log1p(rates.sum(axis=1) / alpha))

    scores = pd.read_csv(HERE / "roads.csv")
    roads = scores[(scores.pair == "overlapping_victims") & (scores.model == "anchored_full")]
    roads = roads.set_index("road", verify_integrity=True).loc[test.NOMBRE]
    rule = pd.read_csv(EMP / "recording_rule/predictions.csv")
    rule = rule[(rule.year == 2023) & rule.original_test_id]
    rule = rule.set_index("road", verify_integrity=True).loc[test.NOMBRE]
    assert len(train) == 348 and len(roads) == len(test) == len(rule) == 150
    np.testing.assert_allclose(zero, roads[["p1_zero","p2_zero"]], rtol=0, atol=1e-13)
    np.testing.assert_allclose(full00, rule.full_p00, rtol=0, atol=1e-13)

    # The appendix proves both sharpness and monotonicity under these conditions.
    # Check them per road, before averaging any probabilities.
    reversed_rates = rates[:, 0] > rates[:, 1]
    zero_intersection_lower = zero.sum(axis=1) - 1
    if np.any(reversed_rates):
        assert (one[reversed_rates, 0] >= one[reversed_rates, 1]).all()
        assert (zero_intersection_lower[reversed_rates] > .5).all()
    mismatch = zero.sum(axis=1) - 2 * full00
    best_any = np.abs(zero[:, 0] - zero[:, 1])
    assert (mismatch + 1e-12 >= best_any).all()
    assert (rule.full_impossible.to_numpy() + 1e-12 >= mismatch).all()
    result = pd.DataFrame(dict(road=test.NOMBRE.to_numpy(), lambda_c=rates[:, 0],
                               lambda_v=rates[:, 1], p_c_zero=zero[:, 0], p_v_zero=zero[:, 1],
                               p_c_one=one[:, 0], p_v_one=one[:, 1],
                               minimum_any_coupling=best_any, minimum_one_zero_bridge=mismatch,
                               minimum_bridge=rule.full_impossible.to_numpy()))
    result.to_csv(HERE / "support_minima.csv", index=False)
    print(result.filter(like="minimum").mean())
    maximum = zero.min(axis=1).sum()
    np.testing.assert_allclose(maximum, (zero.sum() - best_any.sum()) / 2, rtol=0, atol=1e-12)
    print(f"Maximum expected double zeros at fixed margins = {maximum:.8f}")
    if np.any(reversed_rates):
        print("Reversed loadings:", int(reversed_rates.sum()))
        print("Minimum mass ratio at one:", (one[reversed_rates, 0]/one[reversed_rates, 1]).min())
        print("Minimum zero intersection bound:", zero_intersection_lower[reversed_rates].min())


if __name__ == "__main__":
    main()
