"""Reconstruct the annual paired comparisons in Appendix C from frozen road laws.

The strict 2019 score is an additional descriptive decomposition. It uses the
existing Poisson component without changing any fit or the historical protocol.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from empirical_dec.transfer_2019.evaluate import sample_panel, frozen_score
from empirical_dec.mark_sensitivity.evaluate import geometric_logp

EMP = ROOT / "empirical_dec"


def severity_check(train, roads, fit, mark, t, ref):
    """Check the 2019 paired contrast and the 2023 training example without refitting.

    The share of net gain is a signed sum ratio, not a fraction of roads.
    The leave-one-out mean is a post hoc summary of the same fixed forecasts.
    """
    assert len(t) == 149 and t.road.is_unique and t.road.tolist() == roads.NOMBRE.tolist()
    np.testing.assert_array_equal(t[["crashes", "casualties"]], ref[["crashes", "casualties"]])
    theta = mark["mean_extra"]
    weight = mark["training"]["geometric"]["posterior_mean"]
    geometric = np.logaddexp(np.log(weight) + t.full_logp,
                             np.log1p(-weight) + geometric_logp(t, theta))
    np.testing.assert_allclose(geometric, ref.geometric_logp, atol=1e-9, rtol=0)
    gain = geometric - t.robust_logp
    assert np.isfinite(gain).all()
    np.testing.assert_allclose(gain, ref.geometric_minus_full - ref.poisson_minus_full,
                               atol=1e-9, rtol=0)
    le = t.road.eq("LE-941")
    assert le.sum() == 1 and le.loc[gain.idxmax()]
    assert roads.loc[le, ["ACV", "HERIDOS", "MUERTOS"]].values.tolist() == [[1, 7, 0]]
    le_gain = gain.loc[le].item()
    assert gain.sum() > 0
    # Year-specific lengths can differ even for a matched road identifier.
    split = pd.read_csv(EMP / "data_2023_with_split.csv")
    test = split.loc[split.split.eq("test")].set_index("NOMBRE", verify_integrity=True)
    lengths = test.loc[roads.NOMBRE, "LONG."].to_numpy()
    changed = (~np.isclose(lengths, roads["LONG."], rtol=0, atol=1e-8)).sum()
    assert changed == 19

    # Compare unblended component masses for the 2023 training road.
    so = train.loc[train.NOMBRE.eq("SO-920")]
    assert so[["ASV", "ACV", "HERIDOS", "MUERTOS"]].values.tolist() == [[52, 1, 6, 0]]
    fixed = frozen_score(train, so, fit, theta)
    checks = dict(year=2019, roads=len(gain), length_changed_vs_2023=int(changed),
                  geometric_minus_poisson=gain.mean(), paired_se=gain.sem(ddof=1),
                  le941_gain=le_gain, le941_net_share=le_gain / gain.sum(),
                  mean_without_le941=gain.loc[~le].mean())
    for name, logmass in [("poisson", fixed.marked_logp),
                          ("geometric", geometric_logp(fixed, theta))]:
        ratio = np.exp(fixed.full_logp - logmass).item()
        expected = mark["training"][name]["SO-920"]["full_to_structural_ratio"]
        np.testing.assert_allclose(ratio, expected, rtol=1e-10)
        checks["so920_full_to_" + name] = ratio
    return pd.DataFrame([checks])


def main():
    train, roads, missing = sample_panel()
    assert missing == ["AV-927"]
    fit = json.loads((EMP / "exposure/results/overlapping_victims_fixed.json").read_text())
    mark = json.loads((EMP / "mark_sensitivity/summary.json").read_text())
    w = mark["training"]["poisson"]["posterior_mean"]
    t = frozen_score(train, roads, fit, mark["mean_extra"])
    ref = pd.read_csv(EMP / "transfer_2019/road_scores.csv")
    t["year"] = 2019
    t["robust_logp"] = np.logaddexp(np.log(w) + t.full_logp,
                                   np.log1p(-w) + t.marked_logp)
    assert t.road.tolist() == ref.road.tolist()
    np.testing.assert_allclose(t.full_logp, ref.full_logp, atol=1e-9, rtol=0)
    np.testing.assert_allclose(t.robust_logp, ref.poisson_logp, atol=1e-9, rtol=0)
    panel = pd.concat([pd.read_csv(EMP / "robust_recording/predictions.csv"),t])
    assert len(panel) == 748 and not panel.duplicated(["road", "year"]).any()
    bad = panel.loc[~panel.valid_record]
    assert list(zip(bad.year, bad.road)) == [(2021, "SG-222")]
    out = []
    for year,d in panel.groupby("year",sort=False):
        row = {"year":year,"roads":len(d),"outside":int((~d.valid_record).sum())}
        for name,delta in [("strict_vs_full", d.marked_logp - d.full_logp),
                           ("mixture_vs_full",d.robust_logp - d.full_logp),
                           ("mixture_vs_strict",d.robust_logp - d.marked_logp)]:
            row[name] = delta.mean()
            row[name+"_se"] = delta.sem() if np.isfinite(delta).all() else None
        out.append(row)
    report = pd.DataFrame(out).sort_values("year",ascending=False)
    report.to_csv(EMP/"poisson_baseline"/"annual.csv",index=False,float_format="%.12g")
    print(report.to_string(index=False))
    sensitivity = severity_check(train, roads, fit, mark, t, ref)
    sensitivity.to_csv(EMP / "poisson_baseline/severity_check.csv", index=False,
                       float_format="%.12g")
    print(sensitivity.to_string(index=False))


if __name__ == "__main__":
    main()
