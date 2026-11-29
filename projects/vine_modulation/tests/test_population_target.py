"""The accelerated contingency tables must reproduce the released estimator's inputs."""
import itertools
from pathlib import Path
import sys

import numpy as np

from dvc_package.modulation.binary_pooled import trio_tables

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(EXPERIMENTS))
from e63_population_tables import activity_edges, pattern_tables


def test_rounded_quartiles_with_ties():
    rng = np.random.default_rng(102)
    for n in (7, 19, 80, 151, 300):
        x = rng.integers(1, 8, size=n)
        assert np.array_equal(activity_edges(np.bincount(x, minlength=12)),
                              np.unique(np.round(np.quantile(x, [0.25, 0.5, 0.75]))))
    assert np.array_equal(activity_edges([0, 8, 0]), [1])


def test_pattern_counts_against_event_enumeration():
    rng = np.random.default_rng(202)
    x = np.vstack([rng.binomial(1, 0.3, size=(101, 15)), np.eye(15), np.ones(15), np.zeros(15)]).astype(np.uint8)
    sets = np.array(list(itertools.combinations(range(x.shape[1]), 3)))
    sizes = x.sum(axis=1).astype(int)
    edges = activity_edges(np.bincount(sizes))
    expected = trio_tables(x, sets, size=sizes, edges=edges)
    assert np.array_equal(pattern_tables(x, sets, edges), expected)
    assert np.array_equal(pattern_tables(x[:50], sets, edges) + pattern_tables(x[50:], sets, edges), expected)
