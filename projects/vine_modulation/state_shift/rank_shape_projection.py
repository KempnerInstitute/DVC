"""Population projections for a Gaussian pair whose correlation depends on a third variable."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtri

from dvc_package.modulation import cvine


def quadrant(rho):
    return 0.25 + np.arcsin(rho) / (2 * np.pi)


def projections(points):
    # Integrate each side of the cusp separately; there are no normal-score endpoints.
    nodes, weights = np.polynomial.legendre.leggauss(points)
    u = np.r_[(nodes + 1) / 4, 0.5 + (nodes + 1) / 4]
    w = np.tile(weights / 4, 2)
    truth = 4 * np.abs(u - 0.5) - 1
    rho_true = np.tanh(0.9 * truth)
    result = []
    for shape in ("quadratic", "rank_quadratic", "oracle"):
        if shape == "oracle":
            f = truth
        else:
            f = cvine.component_features([(shape, (0,))], ndtri(u)[:, None])[:, 0]
        design = np.column_stack((np.ones(len(u)), f))

        def risks(beta):
            eta = design @ beta
            rho = np.tanh(np.clip(eta, -cvine.ETA_MAX, cvine.ETA_MAX))
            denom = 1 - rho**2
            delta = rho - rho_true
            density = 0.5 * np.log(denom / (1 - rho_true**2)) + rho * delta / denom
            moment = 0.5 * delta**2
            event = (quadrant(rho) - quadrant(rho_true)) ** 2
            free = np.abs(eta) < cvine.ETA_MAX
            return (
                float(w @ density),
                design.T @ (w * free * delta * (1 + rho**2) / denom),
                float(w @ moment),
                design.T @ (w * free * delta * denom),
                float(w @ event),
            )

        for method, ix in (("likelihood", 0), ("moment", 2)):

            def objective(beta):
                out = risks(beta)
                return out[ix], out[ix + 1]

            seeds = (
                np.zeros(2),
                np.linalg.lstsq(
                    design * np.sqrt(w[:, None]), 0.9 * truth * np.sqrt(w), rcond=None
                )[0],
            )
            fits = [
                minimize(
                    objective, start, jac=True, method="BFGS", options={"gtol": 1.0e-10}
                )
                for start in seeds
            ]
            best = min(fits, key=lambda fit: fit.fun)
            out = risks(best.x)
            if np.max(np.abs(out[ix + 1])) > 1.0e-6 or not np.all(np.isfinite(best.x)):
                raise ArithmeticError(
                    (shape, method, best.message, best.x, out[ix + 1])
                )
            result.append(
                dict(
                    points_per_half=points,
                    shape=shape,
                    method=method,
                    baseline=float(best.x[0]),
                    slope=float(best.x[1]),
                    excess_brier=out[4],
                    excess_log_loss=out[0],
                )
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [r for n in (128, 256) for r in projections(n)]
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
