"""Population KL projection of the matched-margin Gamma bridge onto zero sharing."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import root
from scipy.special import kl_div

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "empirical_dec/method_extensions"))
from score_theory import SETTINGS, information, mass, outside_bound


def local(theta, cutoff):
    audit, pmf, derivatives = information(theta, cutoff)
    d = np.stack(derivatives)
    weighted = (d / np.sqrt(pmf)).reshape(len(d), -1)
    I = weighted @ weighted.T
    direction = np.linalg.solve(I[1:,1:], I[1:,0])
    margins = []
    for sum_axis in (1,0):
        marginal = pmf.sum(axis=sum_axis)
        tangent = direction @ d[1:].sum(axis=1+sum_axis)
        margins.append(dict(d_probability_zero=tangent[0], d_mean=tangent @ np.arange(cutoff+1),
                            quadratic_KL_coefficient=.5*np.sum(tangent**2/marginal)))
    return dict(cross_information=I[1:,0].tolist(), theta_derivative=direction.tolist(), margins=margins,
                locked_quadratic_KL_coefficient=.5*I[0,0],
                projected_quadratic_KL_coefficient=.5*audit["efficient_information"],
                local_fraction_recovered=1-audit["efficient_information"]/I[0,0],
                truncation_outside_mass_bound=outside_bound(cutoff,*theta))


def finite(theta0, eta, cutoff, initial):
    """Find the interior stationary point by solving the expected null score."""
    p = mass(theta0,eta,cutoff)
    p = p/p.sum()
    def score(v):
        theta = np.exp(v)
        _, q, deriv = information(theta,cutoff)
        w = p/q-1/q.sum()
        return theta * np.array([np.sum(w*d) for d in deriv[1:]])
    fit = root(score,np.log(initial),tol=1e-10)
    assert fit.success and np.max(np.abs(fit.fun)) < 1e-10, fit.message
    theta = np.exp(fit.x)
    q = mass(theta,0,cutoff)
    q = q/q.sum()
    q_locked = mass(theta0,0,cutoff)
    q_locked = q_locked/q_locked.sum()
    dm = [q.sum(axis=k)-p.sum(axis=k) for k in (1,0)]
    steps = np.eye(4)*1e-5
    hessian = np.column_stack([(score(fit.x-step)-score(fit.x+step))/2e-5 for step in steps])
    smallest = np.linalg.eigvalsh((hessian+hessian.T)/2).min()
    assert smallest > 0
    return dict(theta=theta.tolist(), objective=float(kl_div(p,q).sum()),
                locked_objective=float(kl_div(p,q_locked).sum()),
                truth_joint_zero=p[0,0], locked_joint_zero=q_locked[0,0], projected_joint_zero=q[0,0],
                truth_margin_zeros=[p.sum(axis=k)[0] for k in (1,0)],
                projected_margin_zeros=[q.sum(axis=k)[0] for k in (1,0)],
                margin_zero_changes=[x[0] for x in dm],
                margin_mean_changes=[x @ np.arange(cutoff+1) for x in dm],
                marginal_KLs=[float(kl_div(p.sum(axis=k),q.sum(axis=k)).sum()) for k in (1,0)],
                fitted_outside_mass_bound=outside_bound(cutoff,*theta),
                minimum_objective_hessian_eigenvalue_log_parameters=float(smallest),
                max_expected_score_at_solution=float(np.max(np.abs(fit.fun))))


def main():
    result = {}
    for name, theta in SETTINGS.items():
        a = local(theta,64)
        b = local(theta,96)
        np.testing.assert_allclose(a["theta_derivative"],b["theta_derivative"],atol=1e-8,rtol=1e-9)
        assert abs(sum(row["d_mean"] for row in b["margins"]))<1e-10
        result[name] = b
    theta = np.array(SETTINGS["main"],dtype=float)
    main_local = result["main"]
    main_local["finite_eta"] = {}
    prior_fit = theta.copy()
    for eta in (.001,.01,.1,.2,.4):
        high = finite(theta,eta,96,prior_fit)
        low = finite(theta,eta,64,high["theta"])
        np.testing.assert_allclose(high["theta"],low["theta"],rtol=1e-8,atol=1e-8)
        assert max(high["fitted_outside_mass_bound"],main_local["truncation_outside_mass_bound"])<1e-19
        assert abs(sum(high["margin_mean_changes"]))<1e-9
        main_local["finite_eta"][eta] = high
        prior_fit = high["theta"]
    first=main_local["finite_eta"][.001]
    np.testing.assert_allclose((np.array(first["theta"])-theta)/.001,
                               main_local["theta_derivative"],rtol=.004)
    np.testing.assert_allclose(first["objective"]/.001**2,main_local["projected_quadratic_KL_coefficient"],rtol=.003)
    (HERE/"projection_results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
