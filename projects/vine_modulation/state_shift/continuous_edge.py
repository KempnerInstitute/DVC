"""Shared conditional-edge fits, features and probabilities for the simulation comparisons."""

import json

import numpy as np
from dvc_package.modulation import cvine, trajectory as tr

CUTS = range(2, 7)
SHAPES = ("linear", "quadratic")
CASES = ("pairs", "persistent", "reversal")


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False) + "\n")
    temp.replace(path)


def path(edge, cut):
    pen = tr.penalty(1, smooth=(2.0, np.inf), jump=0.0, order=1, ridge=0.005)
    pieces = np.zeros((edge.steps, 2), int)
    on = np.ones_like(pieces, dtype=bool)
    if cut is None:
        on[:, 1] = False
    elif cut > 0:
        pieces[cut:, 1] = 1
    start = tr.Trajectory(
        np.zeros(pieces.shape), pieces, on, 0.0, 0.0, pen, edge.means, 0
    )
    return tr.fit(edge, pen, search=False, start=start).theta


def lower(difference):
    # Independent observations, equal-weight fixed windows.
    return float(
        difference.mean()
        - 1.96
        * np.sqrt((difference.var(axis=1, ddof=1) / difference.shape[1]).sum())
        / len(difference)
    )


def qprob(theta, edge):
    eta = np.einsum("tnk,tk->tn", edge.design, theta)
    rho = np.tanh(np.clip(eta, -cvine.ETA_MAX, cvine.ETA_MAX))
    return 0.25 + np.arcsin(rho) / (2 * np.pi)


def edges(samples, shapes=SHAPES):
    low = cvine.fit(
        samples[0],
        order=[0, 1, 2],
        states=[
            "ind",
            "gaussian",
            "frank",
            "clayton",
            "gumbel",
            "clayton180",
            "gumbel180",
        ],
        max_order=2,
        max_depth=1,
    )
    out = {}
    for shape in shapes:
        es = []
        for s in samples:
            x, y, f = tr.edge_inputs(low, s, 1, 0, [(shape, (0,))])
            es.append(tr.edge_data(x, y, f, centre=True if not es else es[0].means))
        out[shape] = es
    return out
