"""Split the gain over full sharing into the casualty margin and the pairing term."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def compare(data, fit, annual, model):
    year = fit["year"]
    past = data[data["AÑO"] < year]
    last = past[past["AÑO"] == year - 1]
    assert len(past) == fit["training_rows"] and last.NOMBRE.is_unique
    _, z, design = model.design(past, last, True)
    np.testing.assert_allclose(design["log_covariate_training_center"],
                               fit["design"]["log_covariate_training_center"])
    exposure = (last["LONG."] * last.IMD).to_numpy() / fit["exposure_reference"]
    args = fit["b"], np.asarray(fit["beta"]), fit["alpha"]
    theta = annual["theta"]
    w = annual["laws"]["geometric"]["weight"]
    assert 0 < w < 1 and theta > 0

    target = data[data["AÑO"] == year].set_index("NOMBRE", verify_integrity=True)
    x = target.loc[last.NOMBRE, ["ACV", "V"]].to_numpy(int)
    c, v = x.T
    # All masses below are on the log scale. F is full sharing.
    fc, fv = model.ExposureMarginal(x, z, exposure).evaluate(*args).T
    f = model.ExposureJoint(x, z, exposure).evaluate(*args, rho=1.)
    g = fc + model.extras(c, v, theta, "geometric")
    q = np.logaddexp(np.log1p(-w) + g, np.log(w) + f)

    # The strict model G has C <= V. For each v sum G(k,v) over k=0,...,v.
    # The fallback has no such restriction, so use its full marginal F_V(v).
    row, k = np.nonzero(np.arange(v.max() + 1) <= v[:, None])
    counts = np.column_stack([k, np.zeros_like(k)])
    fk = model.ExposureMarginal(counts, z[row], exposure[row]).evaluate(*args)[:, 0]
    terms = fk + model.extras(k, v[row], theta, "geometric")
    gv = np.logaddexp.reduceat(terms, np.flatnonzero(k == 0))
    qv = np.logaddexp(np.log1p(-w) + gv, np.log(w) + fv)
    assert np.isfinite([fc, fv, f, q, qv]).all()
    assert np.all(f <= np.minimum(fc, fv) + 1e-10)
    assert np.all(q <= np.minimum(fc, qv) + 1e-10)
    scores = annual["pair_scores"]
    np.testing.assert_allclose([f.mean(), q.mean()], [scores["full"], scores["geometric_reset"]],
                               rtol=0, atol=1e-9)

    margin = qv - fv
    pairing = (q - fc - qv) - (f - fc - fv)
    np.testing.assert_allclose(margin + pairing, q - f, rtol=0, atol=1e-12)
    return pd.DataFrame(dict(V_margin=margin, pairing=pairing, joint=q - f),
                        index=last.NOMBRE.rename("road"))


def main(root):
    folder = root / "empirical_dec" / "risk_checks"
    sys.path.insert(0, str(folder))
    import joint_forward as model

    archive = json.loads((folder / "bridge_results.json").read_text())
    summary = json.loads((folder / "joint_summary.json").read_text())
    raw = folder.parent / "raw" / "accidentalidad_carretaras.csv"
    assert model.sha(raw) == archive["raw_sha256"]
    data = pd.read_csv(raw, sep=";")
    data = data[(data["AÑO"] >= 2018) & (data.NOMBRE != "TOTAL")].copy()
    data = data.sort_values(["NOMBRE", "AÑO"]).reset_index(drop=True)
    data["V"] = data.MUERTOS + data.HERIDOS
    frames = {r["year"]: compare(data, r, summary["years"][str(r["year"])], model)
              for r in archive["fits"]}
    scores = pd.concat(frames, names=["year", "road"], verify_integrity=True)
    assert len(scores) == 2477 and scores.index.get_level_values("road").nunique() == 497
    pooled = summary["pooled"]
    gain = pooled["structure"]["mean"] + pooled["geometric_vs_poisson"]["mean"]
    np.testing.assert_allclose(scores.joint.mean(), gain, rtol=0, atol=1e-9)
    print("Geometric mixture minus full sharing in nats per road-year")
    print(scores.groupby(level="year").mean())
    for name in scores:
        print(name, model.paired(scores[name]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Project root")
    main(parser.parse_args().project.resolve())
