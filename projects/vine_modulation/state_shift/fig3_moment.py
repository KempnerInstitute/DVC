"""Fit segmented moment regression on the original known-edge episode benchmark."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtri

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "experiments"))
sys.path.insert(0, str(PROJECT / "figures"))
import e17_joint_trajectories as e17
from known_edge_timing import PARTS, TARGETS, half_peak

PENALTIES = (0.0, 1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0)
FEATURES = ((0,), (1,), (2,), (3,), (0, 1, 2, 3))
LIMIT = np.tanh(e17.ETA_MAX)
ANCHORS = {}


def make_reference(archive, manifest, output):
    expected = json.loads(manifest.read_text())["input_sha256"]
    anchors = {}
    for part in PARTS:
        p = archive / f"e17_joint_trajectories_{part}.json"
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected[p.name]:
            raise ValueError(f"Archive digest mismatch for {p.name}")
        for r in json.loads(data):
            key = (r["design"], r["g"], r["n"], r["seed"])
            if key in TARGETS:
                if key in anchors or "error" in r:
                    raise ValueError(f"Duplicate or failed reference fit {key}")
                anchors[key] = [
                    r["arms"][name]["score"] for name in ("oracle", "windows")
                ]
    keys = sorted(TARGETS)
    if set(anchors) != TARGETS:
        raise ValueError("Missing reference fits")
    if output.suffix == ".json":
        output.write_text(
            json.dumps([[list(k), anchors[k]] for k in keys], separators=(",", ":"))
            + "\n"
        )
    else:
        np.savez_compressed(
            output,
            keys=np.array([json.dumps(k) for k in keys]),
            scores=np.array([anchors[k] for k in keys]),
        )


def initialize(path):
    if path.suffix == ".json":
        ANCHORS.update(
            {tuple(k): np.asarray(r) for k, r in json.loads(path.read_text())}
        )
        return
    with np.load(path, allow_pickle=False) as data:
        ANCHORS.update(
            {tuple(json.loads(k)): r for k, r in zip(data["keys"], data["scores"])}
        )


def segments(features, response):
    """Precompute centered least-squares slopes and losses for every contiguous interval."""
    steps, n, k = features.shape
    gram = np.einsum("tnk,tnl->tkl", features, features)
    grad = np.einsum("tnk,tn->tk", features, response)
    g = np.concatenate((np.zeros((1, k, k)), np.cumsum(gram, axis=0)))
    h = np.vstack((np.zeros(k), np.cumsum(grad, axis=0)))
    starts, stops = np.triu_indices(steps + 1, 1)
    matrices = g[stops] - g[starts]
    vectors = h[stops] - h[starts]
    matrices += 1.0e-8 * (stops - starts)[:, None, None] * n * np.eye(k)
    slopes = np.linalg.solve(matrices, vectors[:, :, None])[:, :, 0]
    all_slopes = np.zeros((steps + 1, steps + 1, k))
    all_slopes[starts, stops] = slopes
    loss = np.full((steps + 1, steps + 1), np.inf)
    loss[starts, stops] = -0.5 * np.sum(slopes * vectors, axis=1)
    return all_slopes, loss


def best_path(slopes, cost, penalty):
    steps = cost.shape[0] - 1
    value = np.zeros(steps + 1)
    previous = np.zeros(steps + 1, int)
    for stop in range(1, steps + 1):
        score = value[:stop] + cost[:stop, stop] + penalty
        start = int(np.argmin(score))
        previous[stop] = start
        value[stop] = score[start]
    beta = np.zeros((steps, slopes.shape[2]))
    stop = steps
    while stop > 0:
        start = previous[stop]
        beta[start:stop] = slopes[start, stop]
        stop = start
    return beta


def fitted_rho(base, features, slopes):
    return np.clip(
        base[:, None] + np.einsum("tnk,tk->tn", features, slopes), -LIMIT, LIMIT
    )


def select_moments(train, val, fx, fy):
    base = train.xy.mean(axis=1)
    y = train.xy - base[:, None]
    means = fx.mean(axis=1, keepdims=True)
    a, b = fx - means, fy - means
    var = np.mean(y * y)
    stable = np.zeros((len(base), fx.shape[-1]))
    best = (
        float(np.mean((val.xy - np.clip(base, -LIMIT, LIMIT)[:, None]) ** 2)),
        stable,
        [],
        None,
    )
    for subset in FEATURES:
        slopes, cost = segments(a[:, :, subset], y)
        for pen in PENALTIES:
            candidate = best_path(slopes, cost, pen * var)
            pred = fitted_rho(base, b[:, :, subset], candidate)
            mse = float(np.mean((val.xy - pred) ** 2))
            if mse < best[0]:
                full = np.zeros_like(stable)
                full[:, subset] = candidate
                best = (mse, full, list(subset), pen)
    return base, means, best


def fit_one(key):
    design, g, n, seed = key
    rng = np.random.default_rng(
        [seed, n, int(round(100 * g)), e17.DESIGNS.index(design)]
    )
    truth, base, c = e17.law(design, g)
    raw = {
        role: np.stack([e17.cvine.simulate(truth, t, m, rng) for t in range(e17.T)])
        for role, m in (("train", n), ("validation", n), ("test", e17.TEST))
    }
    data = {"train": np.stack([e17.cvine.pseudo_observations(x) for x in raw["train"]])}
    for role in ("validation", "test"):
        data[role] = e17.training_transform(raw["train"], raw[role])
    low = e17.lower_fit(data["train"])
    inputs = {
        k: e17.tr.edge_inputs(low, list(v), 2, 0, e17.COMPONENTS)
        for k, v in data.items()
    }
    edges = {k: e17.tr.edge_data(*v, centre=False) for k, v in inputs.items()}
    f = {k: np.stack(v[2]) for k, v in inputs.items()}
    z = ndtri(raw["test"][:, :, 0])
    eta = base[:, None] + c[:, None] * z
    test = edges["test"]

    def measure(value):
        return e17.measures(value, test.x, test.y, eta, z)

    u, v, feature = inputs["train"]
    win = np.array(
        [
            e17.cvine.fit_modulated_gaussian(u[t], v[t], feature[t])[0]
            for t in range(e17.T)
        ]
    )
    scores = np.array(
        [measure(eta)["score"], measure(e17.predictor(win, f["test"]))["score"]]
    )
    error = np.max(np.abs(scores - ANCHORS[key]), axis=1)
    row = dict(
        design=design,
        g=g,
        n=n,
        seed=seed,
        oracle_error=float(error[0]),
        window_error=float(error[1]),
    )
    if max(error) > 1.0e-5:
        return dict(row, status="source mismatch")
    intercept, means, best = select_moments(
        edges["train"], edges["validation"], f["train"], f["validation"]
    )
    rho = fitted_rho(intercept, f["test"] - means, best[1])
    slope = measure(np.arctanh(rho))["slope"]
    active = half_peak(slope)
    return dict(
        row,
        status="fit",
        features=best[2],
        cost=best[3],
        validation_mse=best[0],
        slope=slope,
        exact=int(active == half_peak(c)),
        selected_windows=sorted(active),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    ref = commands.add_parser("reference")
    for name in ("archive", "manifest", "output"):
        ref.add_argument(name, type=Path)
    fit = commands.add_parser("fit")
    fit.add_argument("reference", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--workers", type=int, default=1)
    fit.add_argument("--shard", type=int, default=0)
    fit.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "reference":
        make_reference(args.archive, args.manifest, args.output)
    else:
        keys = sorted(TARGETS)[args.shard :: args.shards]
        with ProcessPoolExecutor(
            args.workers, initializer=initialize, initargs=(args.reference,)
        ) as pool:
            rows = list(pool.map(fit_one, keys))
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, allow_nan=False) + "\n")
        tmp.replace(args.output)
        print(
            "Finished",
            len(rows),
            "datasets;",
            sum(v["status"] == "fit" for v in rows),
            "matched",
            flush=True,
        )
        if not all(v["status"] == "fit" for v in rows):
            raise SystemExit(1)
