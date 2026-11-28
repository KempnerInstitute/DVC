"""Compare two estimators of the same changing conditional correlation on continuous observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import lsq_linear, minimize
from scipy.special import ndtr
from dvc_package.modulation import cvine, trajectory as tr

from continuous_edge import CASES, CUTS, SHAPES, edges, lower, path, qprob, write

LAWS = ("gaussian", "clayton_mixture")
SIZES = (100, 300)
REPLICATES = 80


def generate(n, law, case, rep, *, seed=None, modulation=None, test_n=None):
    if seed is None:
        seed = [9140327, n, LAWS.index(law), rep]
    rng = np.random.default_rng(seed)
    cut = int(rng.choice(list(CUTS)))
    roles = []
    for count in (n, n, n if test_n is None else test_n):
        windows = []
        for t in range(8):
            z, x, noise = rng.normal(size=(3, count))
            u = ndtr(x)
            amplitude = (
                0.0
                if case == "pairs"
                else (0.9 if case == "persistent" or t >= cut else -0.9)
            )
            feature = 4 * ndtr(abs(z)) - 3 if modulation is None else modulation(z)
            eta = 0.25 * np.sin(np.pi * t / 4) + amplitude * feature
            rho = np.tanh(eta)
            if law == "gaussian":
                v = ndtr(rho * x + np.sqrt(1 - rho * rho) * noise)
            else:
                # Clayton conditional quantile at theta=2; reflecting its second margin reverses association.
                uniform = np.clip(ndtr(noise), 1.0e-12, 1.0 - 1.0e-12)
                v = (
                    1.0
                    + np.maximum(u, 1.0e-12) ** -2
                    * np.expm1(-2.0 / 3 * np.log(uniform))
                ) ** -0.5
                v = np.where(rng.random(count) < (1 + rho) / 2, v, 1 - v)
            windows.append(np.column_stack((ndtr(z), u, v)))
        roles.append(windows)
    return roles, cut, seed


def moment_path(edge, cut):
    t = edge.steps
    groups = (np.arange(t) >= cut).astype(int) if cut else np.zeros(t, int)
    terms = 0 if cut is None else int(groups.max()) + 1
    feature = edge.f[:, :, 0]
    normalize = edge.counts.mean()

    def objective(params, region=None):
        base = params[:t]
        slopes = params[t:][groups] if terms else np.zeros(t)
        eta = base[:, None] + slopes[:, None] * feature
        if region is None:
            active = np.abs(eta) < cvine.ETA_MAX
            predictor = np.clip(eta, -cvine.ETA_MAX, cvine.ETA_MAX)
        else:
            active = region == 0
            predictor = np.where(active, eta, cvine.ETA_MAX * region)
        rho = np.tanh(predictor)
        residual = edge.w * (rho - edge.xy)
        deriv = residual * (1.0 - rho * rho) * active
        diff = np.diff(base)
        loss = (
            0.5 * np.sum(residual**2)
            + 2 * np.dot(diff, diff)
            + 0.005 * np.dot(edge.counts, slopes**2)
        )
        grad = np.empty_like(params)
        grad[:t] = deriv.sum(axis=1)
        grad[: t - 1] -= 4 * diff
        grad[1:t] += 4 * diff
        if terms:
            grad[t:] = np.bincount(
                groups,
                weights=(deriv * feature).sum(axis=1) + 0.01 * edge.counts * slopes,
                minlength=terms,
            )
        return loss / normalize, grad / normalize

    start = np.zeros(t + terms)

    def subgradient(params):
        # The correlation clip has an interval of admissible slopes at a corner.
        # Test whether zero lies in the subgradient with that interval included.
        _, grad = objective(params)
        if np.linalg.norm(grad, np.inf) < 1.0e-4:
            return grad
        b = params[:t]
        mod = params[t:][groups] if terms else np.zeros(t)
        eta = b[:, None] + mod[:, None] * feature
        rows, cols = np.where(
            (edge.w > 0) & (np.abs(np.abs(eta) - cvine.ETA_MAX) < 1.0e-6)
        )
        if not len(rows):
            return grad
        rho = np.tanh(np.clip(eta[rows, cols], -cvine.ETA_MAX, cvine.ETA_MAX))
        weight = (rho - edge.xy[rows, cols]) * (1 - rho * rho) / normalize
        jumps = np.zeros((len(params), len(rows)))
        j = np.arange(len(rows))
        jumps[rows, j] = weight
        if terms:
            jumps[t + groups[rows], j] = weight * feature[rows, cols]
        inside = np.abs(eta[rows, cols]) < cvine.ETA_MAX
        fixed = grad - jumps @ inside.astype(float)
        frac = lsq_linear(jumps, -fixed, bounds=(0.0, 1.0), tol=1.0e-12).x
        return fixed + jumps @ frac

    def stationarity(params):
        return np.linalg.norm(subgradient(params), np.inf)

    fit = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=180, ftol=1.0e-13, gtol=2.0e-7),
    )
    if stationarity(fit.x) > 1.0e-4:
        alternative = minimize(
            objective,
            fit.x,
            jac=True,
            method="BFGS",
            options=dict(maxiter=180, gtol=2.0e-6),
        )
        if alternative.fun <= fit.fun + 1.0e-13:
            fit = alternative
    if stationarity(fit.x) > 1.0e-4:
        # A derivative-free polish can move along a clipping face during training.
        polish = minimize(
            lambda v: objective(v)[0],
            fit.x,
            method="Powell",
            options=dict(xtol=1.0e-10, ftol=1.0e-13),
        )
        retry = minimize(
            objective,
            polish.x,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=300, ftol=1.0e-15, gtol=1.0e-8),
        )
        fit = min((fit, polish, retry), key=lambda candidate: candidate.fun)
    # At a clipping corner neither unconstrained gradient follows the face.
    # Optimize along that face, keeping the original loss and derivatives.
    for _ in range(8):
        if stationarity(fit.x) <= 1.0e-4:
            break
        mod = fit.x[t:][groups] if terms else np.zeros(t)
        eta = fit.x[:t, None] + mod[:, None] * feature
        rows, cols = np.where(
            (edge.w > 0) & (np.abs(np.abs(eta) - cvine.ETA_MAX) < 2.0e-6)
        )
        if not len(rows):
            break
        face = np.zeros((len(rows), len(fit.x)))
        j = np.arange(len(rows))
        face[j, rows] = 1.0
        if terms:
            face[j, t + groups[rows]] = feature[rows, cols]
        target = np.sign(eta[rows, cols]) * cvine.ETA_MAX
        point = fit.x + np.linalg.lstsq(face, target - face @ fit.x, rcond=None)[0]
        basis = null_space(face)
        if not basis.shape[1]:
            break

        def along_face(v):
            value, gradient = objective(point + basis @ v)
            return value, basis.T @ gradient

        along = minimize(
            along_face,
            np.zeros(basis.shape[1]),
            jac=True,
            method="BFGS",
            options=dict(maxiter=300, gtol=1.0e-8),
        )
        candidate = point + basis @ along.x
        if objective(candidate)[0] > fit.fun + 1.0e-12:
            break
        fit.x = candidate
        fit.fun = objective(candidate)[0]
    if stationarity(fit.x) > 1.0e-4:
        fit.x = _polish_clipping_regions(
            fit.x, edge, feature, groups, terms, objective, subgradient
        )
        fit.fun = objective(fit.x)[0]
    if not np.isfinite(fit.fun) or stationarity(fit.x) > 1.0e-4:
        raise RuntimeError(f"Unresolved moment stationarity {stationarity(fit.x):.4g}")
    slopes = fit.x[t:][groups] if terms else np.zeros(t)
    return np.column_stack((fit.x[:t], slopes))


def _polish_clipping_regions(
    params, edge, feature, groups, terms, objective, subgradient
):
    """Minimize the unchanged objective over one smooth region at a time.

    Within a window the predictor is affine in the single feature. Its minimum
    and maximum in each of the three subsets therefore impose all constraints
    needed to keep the same observations above, below or inside the clip.
    """
    steps = edge.steps
    cap = cvine.ETA_MAX
    for _ in range(24):
        slope = params[steps:][groups] if terms else np.zeros(steps)
        eta = params[:steps, None] + slope[:, None] * feature
        region = (eta >= cap).astype(int) - (eta <= -cap).astype(int)
        rows, bounds = [], []
        for t in range(steps):
            for segment in (-1, 0, 1):
                f = feature[t, (edge.w[t] > 0) & (region[t] == segment)]
                if not len(f):
                    continue
                for value in np.unique([f.min(), f.max()]):
                    row = np.zeros(len(params))
                    row[t] = 1
                    if terms:
                        row[steps + groups[t]] = value
                    if segment >= 0:
                        rows.append(row)
                        bounds.append(cap if segment == 1 else -cap)
                    if segment <= 0:
                        rows.append(-row)
                        bounds.append(cap if segment == -1 else -cap)
        matrix, rhs = np.asarray(rows), np.asarray(bounds)
        constraints = dict(
            type="ineq", fun=lambda p: matrix @ p - rhs, jac=lambda p: matrix
        )
        within = minimize(
            lambda p: objective(p, region),
            params,
            jac=True,
            method="SLSQP",
            constraints=constraints,
            options=dict(maxiter=200, ftol=1.0e-14),
        )
        if objective(within.x)[0] <= objective(params)[0] + 1.0e-13:
            params = within.x
        gradient = subgradient(params)
        if np.linalg.norm(gradient, np.inf) <= 1.0e-4:
            break
        # Step into an adjacent region when a feasible descent direction remains.
        value = objective(params)[0]
        descent = gradient @ gradient
        for k in range(32):
            scale = 0.5**k
            next_params = params - scale * gradient
            if objective(next_params)[0] < value - 1.0e-4 * scale * descent:
                params = next_params
                break
        else:
            break
    return params


def brier(theta, edge):
    event = (edge.x > 0) & (edge.y > 0)
    return (event - qprob(theta, edge)) ** 2


def predict(all_edges, estimator):
    proposals = []
    for shape in SHAPES:
        train, val, _ = all_edges[shape]
        for cut in (None, 0, *CUTS):
            if cut is None and shape != SHAPES[0]:
                continue
            theta = estimator(train, cut)
            proposals.append((float(brier(theta, val).mean()), shape, cut, theta))
    plain = proposals[0]
    persistent = min((row for row in proposals if not row[2]), key=lambda row: row[0])
    changing = min((row for row in proposals if row[2]), key=lambda row: row[0])

    def score(row):
        _, shape, _, theta = row
        test = all_edges[shape][2]
        return brier(theta, test), float(tr.score(theta, test))

    static, _ = score(plain)
    old, ll_old = score(persistent)
    new, ll_new = score(changing)
    return dict(
        persistent_brier=float(old.mean()),
        changing_brier=float(new.mean()),
        gain=float((old - new).mean()),
        log_gain=ll_new - ll_old,
        conditional_log=ll_new,
        boundary=changing[2],
        shape=changing[1],
        constant_shape=persistent[1] if persistent[2] == 0 else "off",
        supported=bool(
            changing[0] < persistent[0]
            and min(lower(old - new), lower(static - new)) > 0
        ),
    )


def fit_one(task):
    n, law, case, rep = task
    sample, cut, seed = generate(n, law, case, rep)
    edge = edges(sample)
    return dict(
        n=n,
        law=law,
        case=case,
        rep=rep,
        seed=seed,
        true_cut=cut,
        vine=predict(edge, path),
        moment=predict(edge, moment_path),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tasks = list(product(SIZES, LAWS, CASES, range(REPLICATES)))[a.shard :: a.shards]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(fit_one, tasks))
    write(a.output, rows)
    print("Completed", len(rows), "matched forecast trials", flush=True)
