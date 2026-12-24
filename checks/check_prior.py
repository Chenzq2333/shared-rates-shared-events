"""Vary the fallback prior at fixed 2023 fits and score the 2018 road pairs."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import betaln, logsumexp, roots_jacobi
from scipy.stats import nbinom, poisson


def posterior_mean(core, fallback, a, d):
    """Group assignments by fallback count, then check by Gauss-Jacobi integration."""
    log_coef = np.zeros(1)
    for g, f in zip(core, fallback):
        log_coef = np.logaddexp(np.r_[log_coef + g, -np.inf],
                                np.r_[-np.inf, log_coef + f])
    n = len(core)
    k = np.arange(n + 1)
    log_mass = log_coef + betaln(a + k, d + n - k)
    mean = np.exp(log_mass - logsumexp(log_mass)) @ ((a + k) / (a + d + n))

    # The likelihood times epsilon has degree n+1, at most 349.
    nodes, weights = roots_jacobi(200, d - 1, a - 1)
    eps = (nodes + 1) / 2
    log_lik = np.logaddexp(np.log1p(-eps[:, None]) + core,
                           np.log(eps[:, None]) + fallback).sum(axis=1)
    log_weights = np.log(weights) + log_lik
    check = np.exp(log_weights - logsumexp(log_weights)) @ eps
    np.testing.assert_allclose(mean, check, atol=1e-10, rtol=0)
    return mean


def check(root):
    sys.path.insert(0, str(root.resolve()))
    from empirical_dec.exposure import exposure_analysis as model

    emp = root / "empirical_dec"
    split = pd.read_csv(emp / "data_2023_with_split.csv")
    train = split.loc[split.split == "train"]
    ids = set(split.loc[split.split == "test", "NOMBRE"])
    raw = pd.read_csv(emp / "raw/accidentalidad_carretaras.csv", sep=";")
    test = raw.loc[(raw["AÑO"] == 2018) & raw.NOMBRE.isin(ids)]
    n = len(train)
    assert train.NOMBRE.nunique() == n == 348 and not ids.intersection(train.NOMBRE)
    assert len(ids) == 150 and ids - set(test.NOMBRE) == {"AV-927"}
    assert len(test) == test.NOMBRE.nunique() == 149
    keep = train.NOMBRE.to_numpy() != "SO-920"
    assert keep.sum() == n - 1

    rows = pd.concat([train, test], ignore_index=True)
    counts = np.column_stack([rows.ACV, rows.HERIDOS + rows.MUERTOS]).astype(int)
    c, v = counts.T
    assert ((v >= c) & ((c > 0) | (v == 0))).all()
    _, z, _ = model.design(train, rows, True)
    travel = (rows["LONG."] * rows.IMD).to_numpy()
    exposure = travel / travel[:n].mean()
    fit = model.fit_nuisance(counts[:n], z[:n], exposure[:n], seed=model.SEED + 1000)
    pars = fit["b"], np.array(fit["beta"]), fit["alpha"]
    full = model.ExposureJoint(counts, z, exposure).evaluate(*pars, rho=1)
    crash = model.ExposureMarginal(counts, z, exposure).evaluate(*pars)[:, 0]
    theta = (v[:n] - c[:n]).sum() / c[:n].sum()
    pois = poisson.logpmf(v - c, c * theta)
    geom = np.zeros(len(c))
    pos = c > 0
    geom[pos] = nbinom.logpmf((v - c)[pos], c[pos], 1 / (1 + theta))

    print("2023 fallback weights in percent. Omit SO-920 only from weight estimation.")
    print("2018 gain = geometric minus Poisson mixture in nats per road, paired SE.")
    print("Prior          Poisson  Geometric    Omit P    Omit G      Gain        SE")
    for a, d in [(1, 199), (1, 99), (1, 49), (1, 1), (0.5, 0.5)]:
        scores, weights, omitted = [], [], []
        for core in (crash + pois, crash + geom):
            w = posterior_mean(core[:n], full[:n], a, d)
            weights.append(100 * w)
            omitted.append(100 * posterior_mean(core[:n][keep], full[:n][keep], a, d))
            scores.append(np.logaddexp(np.log1p(-w) + core[n:], np.log(w) + full[n:]))
        diff = scores[1] - scores[0]
        values = [*weights, *omitted, diff.mean(), diff.std(ddof=1) / np.sqrt(len(test))]
        prior = f"Beta({a},{d})"
        print(f"{prior:<14}" + "".join(f"{x:10.6f}" for x in values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Project root")
    check(parser.parse_args().project.resolve())
