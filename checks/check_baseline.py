"""Refit the crash margin with b = 0 and hold the forecast of V given C fixed."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import roots_genlaguerre


def compare(data, reference, bridge):
    year = reference["year"]
    past = data[data["AÑO"] < year].reset_index(drop=True)
    last = past[past["AÑO"] == year - 1]
    z, _, _ = bridge.design(past, last, True)
    x = past[["ACV", "V"]].to_numpy(int)
    exposure = (past["LONG."] * past.IMD).to_numpy()
    exposure /= exposure.mean()

    # Compare the best fit with the best solution on the boundary.
    free = bridge.fit_nuisance(x, z, exposure)
    zero = max((r for r in free["starts"] if r["b"] == 0), key=lambda r: r["loglik"])
    assert free["b"] > 0 and zero["success"] and zero["branch"] == "gamma_b_zero"
    assert abs(free["loglik"] - reference["composite_loglik"]) < 1e-5
    assert sum(r["success"] and r["b"] == 0 and abs(r["loglik"] - zero["loglik"]) < 1e-5
               for r in free["starts"]) >= 2

    target = data[data["AÑO"] == year].set_index("NOMBRE", verify_integrity=True)
    out = pd.DataFrame(index=last.NOMBRE.rename("road"))
    out["c"] = target.loc[out.index, "ACV"].astype(int)
    for key, fit in [("free", free), ("zero", zero)]:
        alpha = fit["alpha"]
        base = fit["b"] * exposure
        load = np.exp(z @ np.asarray(fit["beta"])[:, 0])
        nodes, weights = roots_genlaguerre(96, alpha - 1)
        rows = []
        for road, idx in past.groupby("NOMBRE", sort=False).indices.items():
            assert past["AÑO"].iat[idx[-1]] == year - 1
            # Carry forward only the last design row. Score the actual next count.
            ix = np.r_[idx, idx[-1]]
            c = np.r_[x[idx, 0], out.at[road, "c"]]
            _, logp, _, risk, _ = bridge.forecast(alpha, c, base[ix], load[ix], nodes, np.log(weights))
            rows.append((road, logp, (risk - float(c[-1] > 0))**2))
        pred = pd.DataFrame(rows, columns=["road", key + "_logp", key + "_brier"])
        out = out.join(pred.set_index("road"), validate="one_to_one")
    assert np.isfinite(out.to_numpy()).all()
    return out


def main(root):
    folder = root / "empirical_dec" / "risk_checks"
    sys.path.insert(0, str(folder))
    import bridge
    from forward import paired

    archive = json.loads((folder / "bridge_results.json").read_text())
    raw = folder.parent / "raw" / "accidentalidad_carretaras.csv"
    assert bridge.sha(raw) == archive["raw_sha256"]
    data = pd.read_csv(raw, sep=";")
    data = data[(data["AÑO"] >= 2018) & (data.NOMBRE != "TOTAL")].copy()
    data = data.sort_values(["NOMBRE", "AÑO"]).reset_index(drop=True)
    data["V"] = data.MUERTOS + data.HERIDOS
    frames = {r["year"]: compare(data, r, bridge) for r in archive["fits"]}
    scores = pd.concat(frames, names=["year", "road"], verify_integrity=True)
    assert len(scores) == 2477 and scores.index.get_level_values("road").nunique() == 497
    for metric in ("logp", "brier"):
        free, zero = scores["free_" + metric], scores["zero_" + metric]
        np.testing.assert_allclose(free.mean(), archive["pooled"]["history_" + metric], atol=1e-6)
        print(metric, "unrestricted", free.mean(), "b=0", zero.mean())
        print("b=0 minus unrestricted, paired by road", paired(zero - free))
        print("Annual differences", (zero - free).groupby(level="year").mean().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Project root")
    main(parser.parse_args().project.resolve())
