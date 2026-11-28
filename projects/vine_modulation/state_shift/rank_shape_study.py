"""Matched forecasts and change dates with bounded conditioning features on a known vine edge."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from dvc_package.modulation import trajectory as tr
from continuous_edge import CASES, CUTS, SHAPES, edges, lower, path, qprob, write
from matched_forecast import generate, moment_path
from shape_test import moments

LAWS = ("gaussian", "clayton_mixture", "gaussian_shoulder")
SIZES = (100, 300)
REPLICATES = 80
TEST_SIZE = 1200
RANK_SHAPES = (*SHAPES, "rank_linear", "rank_quadratic")
DICTIONARIES = {"original": SHAPES, "expanded": RANK_SHAPES}


def shoulder(z):
    return np.tanh(3 * np.cos(2 * np.pi * ndtr(z))) / np.tanh(3)


def dataset(n, law, condition, rep):
    seed = [27115083, n, LAWS.index(law), rep]
    conditional_law = "clayton_mixture" if law == "clayton_mixture" else "gaussian"
    feature = shoulder if law == "gaussian_shoulder" else None
    return generate(
        n,
        conditional_law,
        condition,
        rep,
        seed=seed,
        modulation=feature,
        test_n=TEST_SIZE,
    )


def event_loss(theta, edge):
    observed = (edge.x > 0) & (edge.y > 0)
    return (observed - qprob(theta, edge)) ** 2


@dataclass
class Candidate:
    shape: str
    cut: int | None
    theta: np.ndarray
    validation_brier: float
    validation_log: float


def fit_candidates(edge_sets, estimator):
    candidates = []
    for shape in RANK_SHAPES:
        train, validation, _ = edge_sets[shape]
        for cut in (None, 0, *CUTS):
            if cut is None and shape != RANK_SHAPES[0]:
                continue
            theta = estimator(train, cut)
            candidates.append(
                Candidate(
                    shape,
                    cut,
                    theta,
                    float(event_loss(theta, validation).mean()),
                    tr.score(theta, validation),
                )
            )
    return candidates


def best(candidates, shapes, changing, by):
    eligible = (c for c in candidates if c.shape in shapes and bool(c.cut) == changing)
    if by == "brier":
        return min(eligible, key=lambda c: c.validation_brier)
    return max(eligible, key=lambda c: c.validation_log)


def forecast(candidates, edge_sets, shapes):
    record = {}
    for name, changing in (("persistent", False), ("changing", True)):
        selected = best(candidates, shapes, changing, "brier")
        test = edge_sets[selected.shape][2]
        record[name] = {
            "shape": selected.shape if selected.cut is not None else "off",
            "cut": selected.cut,
            "brier": float(event_loss(selected.theta, test).mean()),
            "log_score": tr.score(selected.theta, test),
        }
    return record


def first_observations(edge, count):
    return tr.Edge(
        edge.x[:, :count],
        edge.y[:, :count],
        edge.f[:, :count],
        edge.w[:, :count],
        edge.means,
    )


def likelihood_date(candidates, shapes, edge_sets):
    null = candidates[0]
    assert null.cut is None
    persistent = best(candidates, shapes, False, "log")
    changing = best(candidates, shapes, True, "log")

    def ll(candidate):
        return tr.log_density(candidate.theta, edge_sets[candidate.shape][2])

    delta = ll(changing)
    support = (
        changing.validation_log > persistent.validation_log
        and min(lower(delta - ll(null)), lower(delta - ll(persistent))) > 0
    )
    return dict(cut=changing.cut, shape=changing.shape, supported=bool(support))


def fit_one(task):
    n, law, condition, rep = task
    samples, cut, seed = dataset(n, law, condition, rep)
    all_edges = edges(samples, shapes=RANK_SHAPES)
    timing_edges = {
        shape: (train, val, first_observations(test, n))
        for shape, (train, val, test) in all_edges.items()
    }
    record = dict(
        n=n,
        law=law,
        condition=condition,
        rep=rep,
        seed=seed,
        true_cut=cut,
        forecasts={},
        timing={},
    )
    for method, estimator in (("likelihood", path), ("moment", moment_path)):
        candidates = fit_candidates(all_edges, estimator)
        for dictionary, shapes in DICTIONARIES.items():
            record["forecasts"][f"{method}_{dictionary}"] = forecast(
                candidates, all_edges, shapes
            )
            if method == "likelihood":
                date = likelihood_date(candidates, shapes, timing_edges)
            else:
                date = moments(timing_edges, shapes)
            record["timing"][f"{method}_{dictionary}"] = date
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.workers < 1:
        parser.error("Invalid shard or worker count")
    tasks = list(product(SIZES, LAWS, CASES, range(REPLICATES)))[
        args.shard :: args.shards
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(fit_one, tasks))
    write(args.output, rows)
    print(f"Completed {len(rows)} matched datasets", flush=True)
