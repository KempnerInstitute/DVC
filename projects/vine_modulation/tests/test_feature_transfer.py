"""Regression checks for alternative feature selection and independent blind confirmation."""

import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from dvc_package.modulation import trajectory as tr, vinemodel, vinemodel2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "state_shift"))
from blind_transfer import lap_support, scalar_candidates


def test_training_screen_compares_representations_before_truncation():
    components = [
        ("linear", (0,)),
        ("rank_linear", (0,)),
        ("rank_quadratic", (0,)),
        ("linear", (1,)),
    ]
    rows = [
        dict(component=c, strength=s) for c, s in zip(components, (3.0, 5.0, 4.0, 2.0))
    ]
    assert [r["component"] for r in vinemodel.top_components(rows, 3)] == components[1:]


def test_joint_test_preserves_the_selected_bounded_component():
    terms = [
        dict(name=0, subset=[2, 4, 7], shape="own_rank_quadratic", strength=6.0),
        dict(name=1, subset=[2, 4, 8], shape="rank_linear", strength=5.0),
    ]
    (group,) = vinemodel2.groups_of(terms)
    assert group["pair"] == (2, 4)
    assert [m[2] for m in group["members"]] == ["own_rank_quadratic", "own_rank_linear"]


def test_gaussian_modulation_score_at_independence():
    x = np.array([-0.9, 0.3, 1.2])
    y = np.array([0.8, 1.4, -0.1])
    feature = np.array([[-0.7], [0.1], [0.6]])
    edge = tr.edge_data([ndtr(x)], [ndtr(y)], [feature], centre=False)
    h = 1e-6
    plus, minus = (tr.log_density(np.array([[0.0, s * h]]), edge) for s in (1, -1))
    np.testing.assert_allclose(
        (plus - minus)[0] / (2 * h), x * y * feature[:, 0], rtol=1e-7, atol=1e-8
    )


def test_confirmation_uses_independent_laps_and_both_comparisons():
    win = np.repeat(np.arange(8), 3)
    signal = np.where(win < 4, -1.0, 1.0)
    fits = scalar_candidates(signal, win, signal, win)
    assert max(fits, key=lambda cut: fits[cut][0]) == 4
    laps = np.repeat([0, 1, 2], 2)
    one = np.ones(6)
    assert lap_support(one, one, laps, 1.0)["supported"]
    assert not lap_support(one, -one, laps, 1.0)["supported"]
    assert not lap_support(one, one, laps, -1.0)["supported"]
