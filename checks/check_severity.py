"""Compare the pooled and single-crash fits on roads with one casualty crash."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def fallback(last, fit):
    """P(V >= 2 | C = 1) from full sharing, using last year's covariates."""
    x = last[["LONG.", "IMD"]].to_numpy()
    z = np.column_stack([np.ones(len(x)), np.log(x) - fit["design"]["log_covariate_training_center"],
                         last["T.RED"] == "CP", last["T.RED"] == "CL"])
    a = fit["alpha"]
    b = fit["b"] * x.prod(axis=1) / fit["exposure_reference"]
    u, v = np.exp(z @ np.array(fit["beta"])).T
    h = a / (a + u + v)
    p00 = np.exp(-b) * h**a
    p10 = p00 * u * h
    p11 = p00 * (b + u * v * (1 + 1 / a) * h**2)
    p1 = np.exp(-b) * (1 + u / a)**(-a) * (b + a * u / (a + u))
    return 1 - (p10 + p11) / p1


def check(root):
    emp = root / "empirical_dec"
    archive = emp / "risk_checks"
    fits = json.loads((archive / "bridge_results.json").read_text())
    scores = json.loads((archive / "joint_summary.json").read_text())["years"]
    checks = json.loads((archive / "single_crash.json").read_text())["annual"]
    raw = emp / "raw/accidentalidad_carretaras.csv"
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == fits["raw_sha256"]
    df = pd.read_csv(raw, sep=";")
    df = df[(df["AÑO"] >= 2018) & (df.NOMBRE != "TOTAL")].copy()
    df["extras"] = df.MUERTOS + df.HERIDOS - df.ACV
    rows = []
    for fit in fits["fits"]:
        year = fit["year"]
        params = scores[str(year)]
        past = df[(df["AÑO"] < year) & (df.ACV > 0) & (df.extras >= 0)]
        pooled = past.extras.sum() / past.ACV.sum()
        assert abs(pooled - params["theta"]) < 1e-12
        extras = past.loc[past.ACV == 1, "extras"]
        one = extras.mean()
        pi = (extras > 0).mean()
        last = df[df["AÑO"] == year - 1].set_index("NOMBRE", verify_integrity=True)
        w = params["laws"]["geometric"]["weight"]
        back = fallback(last, fit)
        pred = pd.DataFrame(index=last.index)
        pred["year"] = year
        pred["core"] = pooled / (1 + pooled)
        pred["pooled"] = (1 - w) * pred.core + w * back
        pred["single"] = (1 - w) * one / (1 + one) + w * back
        pred["hurdle"] = (1 - w) * pi + w * back
        actual = df[df["AÑO"] == year].set_index("NOMBRE", verify_integrity=True).loc[last.index]
        test = pred.join(actual[["ACV", "extras"]]).query("ACV == 1").copy()
        test["observed"] = (test.extras > 0).astype(int)
        assert abs(test.pooled.sum() - checks[str(year)]["predicted_given_one"]) < 1e-8
        rows.append(test)
    return pd.concat(rows).rename_axis("road")


def describe(out):
    cols = ["core", "pooled", "single", "hurdle", "observed", "extras"]
    print(out.groupby("year")[cols].sum())
    print(out[cols].sum())
    n = len(out)
    assert n == 498 and out.observed.sum() == 128
    print("C=1 road-years", n, "mean extras", out.extras.mean())
    print("Geometric count at observed mean", n * out.extras.sum() / (n + out.extras.sum()))
    delta = (out.pooled - out.observed)**2 - (out.single - out.observed)**2
    clusters = (delta - delta.mean()).groupby(level=0).sum()
    print("Conditional Brier reduction", delta.mean(), "road-cluster SE",
          clusters.std() * np.sqrt(len(clusters)) / n, "roads", len(clusters))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Project root")
    describe(check(parser.parse_args().project.resolve()))
