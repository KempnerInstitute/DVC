"""Opt-in bounded features and the independence of the timing and forecast evaluations."""

from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtri

from dvc_package.modulation import cvine, trajectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "state_shift"))
from continuous_edge import edges
from matched_forecast import generate, moment_path
from rank_shape_projection import projections
from rank_shape_study import dataset, first_observations, shoulder


def test_percentile_features_have_unit_scale_and_apply_one_observation_at_a_time():
    u = (np.arange(10000) + 0.5) / 10000
    z = ndtri(u)[:, None]
    terms = [("rank_linear", (0,)), ("rank_quadratic", (0,))]
    a = cvine.component_features(terms, z)
    np.testing.assert_allclose(a.mean(axis=0), 0, atol=1.0e-7)
    np.testing.assert_allclose(a.T @ a / len(u), np.eye(2), atol=6.0e-7)
    np.testing.assert_allclose(cvine.component_features(terms, z[30:31])[0], a[30])
    np.testing.assert_allclose(trajectory.component_features(terms, z), a)
    assert max(abs(a[:, 1])) <= np.sqrt(5)


def test_modulated_edge_is_a_normalized_copula_with_a_reproducible_sampler():
    term = cvine.EdgeState(
        "gaussian", components=(("rank_quadratic", (0,)),), beta=np.array([0.05, 0.5])
    )
    model = cvine.DynamicCVine(
        [0, 1, 2], [[[cvine.EdgeState()], [cvine.EdgeState()]], [[term]]]
    )
    u = cvine.simulate(model, 0, 30000, np.random.default_rng(71853))
    np.testing.assert_allclose(u.mean(axis=0), 0.5, atol=0.007)
    z = ndtri(u)
    rho = np.tanh(0.05 + 0.5 * np.sqrt(5) * (3 * (2 * u[:, 0] - 1) ** 2 - 1) / 2)
    expected = -0.5 * np.log1p(-rho * rho) + (
        2 * rho * z[:, 1] * z[:, 2] - rho * rho * (z[:, 1] ** 2 + z[:, 2] ** 2)
    ) / (2 * (1 - rho * rho))
    np.testing.assert_allclose(cvine.log_density(model, [u])[0], expected, atol=1.0e-8)
    residual = z[:, 1] * z[:, 2] - rho
    for block in np.array_split(np.argsort(u[:, 0]), 4):
        assert abs(residual[block].mean()) < 0.06
    trained = cvine.fit(
        [u[:2500]],
        order=[0, 1, 2],
        states=["ind"],
        max_order=3,
        shapes=("rank_quadratic",),
        screen=0,
        allowed={(0, 1, 2): np.array([True])},
    )
    assert trained.edges[1][0][0].components == (("rank_quadratic", (0,)),)
    assert np.mean(cvine.log_density(trained, [u[2500:3500]])[0]) > 0


def test_longer_scoring_sample_changes_neither_training_nor_validation():
    args = (100, "gaussian", "reversal", 0)
    short, cut, _ = generate(*args, seed=[83, 19], modulation=shoulder)
    long, other_cut, _ = generate(
        *args, seed=[83, 19], modulation=shoulder, test_n=1200
    )
    assert cut == other_cut
    np.testing.assert_array_equal(short[:2], long[:2])
    assert long[2][3].shape == (1200, 3)
    edge = trajectory.edge_data(
        [long[2][3][:, 1]], [long[2][3][:, 2]], [long[2][3][:, :1]]
    )
    timing = first_observations(edge, 100)
    np.testing.assert_array_equal(timing.xy, edge.xy[:, :100])
    np.testing.assert_array_equal(timing.means, edge.means)


def test_population_oracle_recovers_the_known_gaussian_forecast():
    oracle = [r for r in projections(128) if r["shape"] == "oracle"]
    for row in oracle:
        assert abs(row["slope"] - 0.9) < 1.0e-7
        assert abs(row["excess_log_loss"]) < 1.0e-9
        assert row["excess_brier"] < 1.0e-12


def test_moment_solve_with_observations_at_the_correlation_clip():
    samples, _, _ = dataset(100, "clayton_mixture", "reversal", 16)
    train = edges(samples, shapes=("quadratic",))["quadratic"][0]
    theta = moment_path(train, 5)
    assert np.isfinite(theta).all()
    assert np.unique(theta[:5, 1]).size == np.unique(theta[5:, 1]).size == 1

    def loss(beta):
        eta = np.einsum("tnk,tk->tn", train.design, beta)
        rho = np.tanh(np.clip(eta, -cvine.ETA_MAX, cvine.ETA_MAX))
        return (
            0.5 * np.sum((rho - train.xy) ** 2)
            + 2 * np.sum(np.diff(beta[:, 0]) ** 2)
            + 0.005 * (train.counts @ beta[:, 1] ** 2)
        ) / train.counts.mean()

    fit_loss = loss(theta)
    rng = np.random.default_rng(61315)
    for _ in range(64):
        direction = rng.normal(size=(train.steps, 2))
        direction[:5, 1] = direction[0, 1]
        direction[5:, 1] = direction[-1, 1]
        assert loss(theta + 1.0e-4 * direction) >= fit_loss - 2.0e-7
