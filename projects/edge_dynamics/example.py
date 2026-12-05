"""Fit a small dynamic edge and score observations through training-only margins."""
import numpy as np

from drafts.projects.order_revision.dvc_gam_benchmark import score_path, transform_roles
from dvc_package.time.switching_dynamic_cvine import SwitchingDynamicCVine


def example():
    rng = np.random.default_rng(441)
    raw = {}
    for split, count in (("train", 100), ("validation", 100), ("test", 300)):
        sequence = []
        for correlation in (0, 0, .75, .75, .75, 0):
            u, residual = rng.normal(size=(2, count))
            v = correlation * u + np.sqrt(1 - correlation**2) * residual
            sequence.append(np.stack((u, v), axis=1))
        raw[split] = sequence
    uniform, _, _ = transform_roles(raw)
    model = SwitchingDynamicCVine(families=["gaussian"], order=[0, 1], family_switch_penalty=.025,
                               activation_penalty=.025)
    fit = model.fit(uniform["train"])
    scores, _, _ = score_path(fit.vines_by_time, uniform["test"])
    assert scores.shape == (6, 300) and np.isfinite(scores).all()
    print("Training-selected family by window:", fit.edge_fits[0].family_path)
    print("Held-out mean log copula density:", round(float(scores.mean()), 5))


if __name__ == "__main__":
    example()
