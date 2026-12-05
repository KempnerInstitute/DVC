"""Check Gaussian and Frank fits and the numerical objective of the smooth vine."""

import numpy as np
import pytest
import torch
from scipy.optimize import minimize_scalar
from scipy.integrate import quad
from scipy.optimize._numdiff import approx_derivative
from scipy.stats import norm

from dvc_package.core import param_copula
from dvc_package.core.param_copula import fit_gaussian, frank_kendalltau_to_theta
from dvc_package.time import joint_dynamic_cvine as joint


def frank_tau_by_quadrature(theta):
    """Independent Debye integral, without the production table/dilogarithm."""
    magnitude = abs(theta)
    if magnitude < 1e-4:
        return theta / 9  # analytic limit avoids subtracting large terms
    integral = quad(
        lambda t: t / np.expm1(t) if t else 1.0,
        0.0,
        magnitude,
        epsabs=1e-12,
        epsrel=1e-12,
    )[0]
    return np.copysign(1 - 4 / magnitude + 4 * integral / magnitude**2, theta)


def test_frank_exact_relation_round_trip():
    taus = np.r_[np.linspace(-0.9, 0.9, 1801), [-0.99, -0.95, 0.95, 0.99]]
    recovered = np.array(
        [frank_tau_by_quadrature(frank_kendalltau_to_theta(tau)) for tau in taus]
    )
    assert np.max(np.abs(recovered - taus)) < 1e-6


def test_frank_map_is_odd_monotone_and_continuous_at_old_jump():
    taus = np.linspace(-0.99, 0.99, 2001)
    theta = np.array([frank_kendalltau_to_theta(tau) for tau in taus])
    assert np.all(np.diff(theta) > 0)
    np.testing.assert_allclose(theta, -theta[::-1], atol=1e-10, rtol=0)
    assert 5.73 < frank_kendalltau_to_theta(0.5) < 5.75
    assert (
        frank_kendalltau_to_theta(0.5 + 1e-8) - frank_kendalltau_to_theta(0.5 - 1e-8)
        < 1e-5
    )
    for target in np.linspace(4.0, 10.0, 25):
        np.testing.assert_allclose(
            frank_kendalltau_to_theta(frank_tau_by_quadrature(target)),
            target,
            atol=1e-6,
            rtol=0,
        )
    for tau in [0.0, 1e-10, -1e-10]:
        np.testing.assert_allclose(
            frank_kendalltau_to_theta(tau), 9 * tau, atol=1e-16, rtol=1e-8
        )


@pytest.mark.parametrize("outside_start", [-30.0, 30.0])
def test_frank_refinement_can_move_from_a_bounded_start(monkeypatch, outside_start):
    monkeypatch.setattr(
        param_copula, "frank_kendalltau_to_theta", lambda tau: outside_start
    )
    u = torch.tensor(
        np.random.default_rng(612).uniform(0.02, 0.98, (100, 2)), dtype=torch.float64
    )
    theta, ll, aic = param_copula.fit_frank(u)
    assert abs(theta) < 19.5
    assert np.isfinite(ll) and np.isfinite(aic)


@pytest.mark.parametrize("rho", [-0.7, -0.3, 0.0, 0.3, 0.7])
@pytest.mark.parametrize("seed", [12, 33, 57])
def test_small_window_gaussian_recovers_both_signs(rho, seed):
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0.0, 0.0], [[1.0, rho], [rho, 1.0]], size=100)
    u = torch.tensor(norm.cdf(z), dtype=torch.float32)
    fitted, ll, aic = fit_gaussian(u)
    scores = norm.ppf(u.double().numpy())

    def nll(r):
        x, y = scores.T
        denom = 1 - r * r
        return np.sum(
            0.5 * np.log(denom)
            + (r * r * (x * x + y * y) - 2 * r * x * y) / (2 * denom)
        )

    reference = minimize_scalar(
        nll, bounds=(-0.98, 0.98), method="bounded", options={"xatol": 1e-12}
    )
    assert abs(fitted - reference.x) < 0.015
    assert nll(fitted) - reference.fun < 0.025
    assert abs(np.arctanh(fitted) - np.arctanh(rho)) < 3 / np.sqrt(97)
    assert np.isfinite(ll) and np.isfinite(aic)


def five_point_gradient(objective, x):
    result = []
    for j in range(len(x)):
        step = 1e-4 * max(1.0, abs(x[j]))
        delta = np.zeros_like(x)
        delta[j] = step
        result.append(
            (
                -objective(x + 2 * delta)
                + 8 * objective(x + delta)
                - 8 * objective(x - delta)
                + objective(x - 2 * delta)
            )
            / (12 * step)
        )
    return np.asarray(result)


@pytest.mark.parametrize(
    "family,dynamic",
    [
        ("gaussian", False),
        ("student", False),
        ("clayton", False),
        ("gumbel", False),
        ("frank", False),
        ("student", True),
    ],
)
def test_smooth_uses_double_precision_central_gradient_and_descends(
    monkeypatch, family, dynamic
):
    rng = np.random.default_rng(921)
    pairs = [
        norm.cdf(
            rng.multivariate_normal([0.0, 0.0], [[1.0, rho], [rho, 1.0]], size=40)
        ).astype(np.float32)
        for rho in [0.3, 0.4, 0.5, 0.6]
    ]
    basis = joint._build_time_basis(np.arange(4), 2)
    model = joint.JointDynamicCVine(
        families=[family],
        n_basis=2,
        smoothness_penalty=1.0,
        student_df_grid=[8.0],
        dynamic_student_df=dynamic,
        maxiter=20,
    )
    original_minimize = joint.minimize
    original_pdf = joint.copulapdf
    records = []

    def double_pdf(copula, uv):
        assert uv.dtype == torch.float64
        return original_pdf(copula, uv)

    def checked_minimize(objective, initial, **kwargs):
        assert kwargs["jac"] == "3-point"
        initial = np.asarray(initial, dtype=np.float64)
        # Compare the gradient requested by the actual fitter against a distinct
        # five-point stencil with a larger step, away from link discontinuities.
        actual = approx_derivative(objective, initial, method=kwargs["jac"])
        expected = five_point_gradient(objective, initial)
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)
        result = original_minimize(objective, initial, **kwargs)
        assert objective(result.x) <= objective(initial) + 1e-7 * (
            1 + abs(objective(initial))
        )
        records.append({"initial": objective(initial), "final": objective(result.x)})
        return result

    monkeypatch.setattr(joint, "copulapdf", double_pdf)
    monkeypatch.setattr(joint, "minimize", checked_minimize)
    fit = model._fit_edge_family(
        family=family, basis_matrix=basis, u_pairs_by_time=pairs
    )
    assert len(records) == 1 and np.isfinite(fit.penalized_objective)
    # Gaussian and Student likelihoods have smooth, identifiable descent here.
    if family in ["gaussian", "student"]:
        assert records[0]["final"] < records[0]["initial"] - 1e-4
