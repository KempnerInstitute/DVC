"""Compare blind trio and time nominations on exactly the same held-out laps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from dvc_package.modulation import trajectory as tr
from continuous_controls import CASES, population
from continuous_edge import CUTS, edges, path, write
from reward_fit import active_scores, residual_ranks, screen, spatial_samples

SHAPES = ("linear", "quadratic", "rank_linear", "rank_quadratic")
TASKS = list(product(CASES, (*range(20), *range(2800, 2840))))


def gains(y, window, cut, mu, before, after, variance):
    means = np.where(window < cut, before, after)
    changed = (y - means) ** 2
    return (y**2 - changed) / variance, ((y - mu) ** 2 - changed) / variance


def scalar_candidates(train, tw, val, vw):
    """For a scalar moment, compare each step against both zero and constant expectation."""
    mu = train.mean()
    variance = max(train.var(), 1e-8)
    candidates = {}
    for cut in CUTS:
        params = (mu, train[tw < cut].mean(), train[tw >= cut].mean(), variance)
        d0, dp = gains(val, vw, cut, *params)
        candidates[cut] = (float(min(d0.mean(), dp.mean())), params)
    return candidates


def roles(u, window, role, order, indices):
    return [
        [u[(role == i) & (window == t)][:, order] for t in range(8)] for i in indices
    ]


def lap_support(d0, dp, laps, validation_gain):
    per_lap = np.array(
        [[v[laps == j].mean() for v in (d0, dp)] for j in np.unique(laps)]
    )
    lower = per_lap.mean(axis=0) - 1.96 * per_lap.std(axis=0, ddof=1) / np.sqrt(
        len(per_lap)
    )
    return dict(
        supported=bool(validation_gain > 0 and min(lower) > 0),
        validation=float(validation_gain),
        mean=per_lap.mean(axis=0).tolist(),
        lower=lower.tolist(),
        laps=len(per_lap),
    )


def summarize_candidate(candidate):
    return dict(
        trio=list(candidate["trio"]),
        root=candidate["order"][0],
        feature=candidate["shape"],
        cut=candidate["cut"],
    )


def search(data):
    samples, _ = spatial_samples(data)
    u, good = residual_ranks(samples)
    lap, _, _, _, window, role = samples
    if not np.array_equal(np.asarray(data["cell_ids"])[good], np.arange(50)):
        raise ValueError("The benchmark requires all 50 original cells")
    shortlist = [tuple(map(int, ix)) for ix in screen(u, window, role)]
    train, val, test = (role == i for i in range(3))
    z = ndtri(u)
    for t in range(8):
        mask = window == t
        z[mask] -= z[mask & train].mean(axis=0)

    moments = {}
    stable = {}
    choices = []
    for trio in shortlist:
        y = np.prod(z[:, trio], axis=1)
        for cut, entry in scalar_candidates(
            y[train], window[train], y[val], window[val]
        ).items():
            moments[trio, cut] = entry
        for root in trio:
            order = (root, *(v for v in trio if v != root))
            es = edges(roles(u, window, role, order, (0, 1)), shapes=SHAPES)
            no = path(es["linear"][0], None)
            val_no = tr.score(no, es["linear"][1])
            fits = {}
            for shape in SHAPES:
                a, b = es[shape]
                beta = path(a, 0)
                fits[shape] = (tr.score(beta, b), beta)
            stable_shape = max(fits, key=lambda s: fits[s][0])
            stable[order] = (
                no,
                val_no,
                stable_shape,
                fits[stable_shape],
                fits["linear"],
            )
            for shape, (a, b) in es.items():
                fa = (a.xy * a.f[:, :, 0])[a.w > 0]
                fb = (b.xy * b.f[:, :, 0])[b.w > 0]
                proposal = scalar_candidates(fa, window[train], fb, window[val])
                for cut in CUTS:
                    beta = path(a, cut)
                    score = tr.score(beta, b)
                    choices.append(
                        dict(
                            trio=trio,
                            order=order,
                            shape=shape,
                            cut=cut,
                            beta=beta,
                            density=float(score - max(val_no, fits[stable_shape][0])),
                            legacy=float(score - max(val_no, fits["linear"][0])),
                            scalar=proposal[cut][0],
                        )
                    )
    symmetric_key = max(moments, key=lambda k: moments[k][0])

    def canonical(key):
        return max(
            (v for v in choices if (v["trio"], v["cut"]) == key),
            key=lambda v: v["density"],
        )

    proposed = {
        "legacy": max(
            (v for v in choices if v["shape"] == "linear"), key=lambda v: v["legacy"]
        ),
        "expanded": max(choices, key=lambda v: v["density"]),
        "symmetric": canonical(symmetric_key),
        "conditional_moment": max(choices, key=lambda v: v["scalar"]),
    }

    # Only the nominated choices reach the independent laps. Identical subset/time
    # nominations share one density refit, including its orientation and stable competitor.
    test_edges = {}

    def density_result(candidate, legacy=False):
        order, shape = candidate["order"], candidate["shape"]
        if order not in test_edges:
            test_edges[order] = edges(
                roles(u, window, role, order, (0, 2)), shapes=SHAPES
            )
        es = test_edges[order]
        no, _, best_shape, persistent, linear = stable[order]
        if legacy:
            best_shape, persistent = "linear", linear
        ll = active_scores(candidate["beta"], es[shape][1])
        d0 = ll - active_scores(no, es["linear"][1])
        dp = ll - active_scores(persistent[1], es[best_shape][1])
        return lap_support(
            d0, dp, lap[test], candidate["legacy" if legacy else "density"]
        )

    results = {}
    for name, nomination in proposed.items():
        trio, cut = nomination["trio"], nomination["cut"]
        reference = canonical((trio, cut))
        y = np.prod(z[test][:, trio], axis=1)
        value, params = moments[trio, cut]
        d0, dp = gains(y, window[test], cut, *params)
        results[name] = dict(
            nomination=summarize_candidate(nomination),
            refit=summarize_candidate(reference),
            moment=lap_support(d0, dp, lap[test], value),
            density=density_result(reference),
            locked_density=density_result(nomination, legacy=name == "legacy"),
        )
    return shortlist, results


def fit_one(task):
    case, rep, out = task
    data, cut = population(case, rep)
    shortlist, results = search(data)
    write(
        out / f"{case}_{rep}.json",
        dict(
            case=case,
            rep=rep,
            true_cut=cut,
            true_shortlisted=(0, 1, 2) in shortlist,
            shortlist=shortlist,
            results=results,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    if not (0 <= a.part < a.parts and a.workers > 0):
        parser.error("Invalid shard or worker count")
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(fit_one, ((c, r, a.output) for c, r in TASKS[a.part :: a.parts])))
    print(f"Completed {len(TASKS[a.part :: a.parts])} blind populations", flush=True)
