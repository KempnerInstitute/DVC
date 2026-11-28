"""Refit the original and percentile representations on the 720 E17 episode datasets."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from continuous_edge import write
from fig3_moment import (
    PROJECT,
    PARTS,
    TARGETS,
    e17,
    fitted_rho,
    half_peak,
    select_moments,
)


def references(source, destination):
    evidence = PROJECT / "figures/evidence"
    hashes = json.loads((evidence / "known_edge_timing.json").read_text())[
        "input_sha256"
    ]
    with (evidence / "known_edge_timing_with_moments.csv").open() as stream:
        exact = {
            (r["design"], float(r["g"]), int(r["n"]), int(r["seed"])): r
            for r in csv.DictReader(stream)
        }
    refs = []
    for part in PARTS:
        path = source / f"e17_joint_trajectories_{part}.json"
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[path.name]:
            raise ValueError(f"Original reference changed: {path.name}")
        for row in json.loads(data):
            key = tuple(row[k] for k in ("design", "g", "n", "seed"))
            if key in TARGETS:
                refs.append(
                    dict(
                        key=key,
                        penalty=row["selected"]["joint"],
                        scores=row["arms"]["joint"]["score"],
                        slope=row["arms"]["joint"]["slope"],
                        moment=int(exact[key]["half_moment"]),
                    )
                )
    if len(refs) != 720 or {tuple(r["key"]) for r in refs} != TARGETS:
        raise ValueError("Incomplete E17 reference")
    write(destination, sorted(refs, key=lambda r: r["key"]))


def fit_one(task):
    ref, output = task
    design, g, n, seed = ref["key"]
    rng = np.random.default_rng(
        [seed, n, int(round(100 * g)), e17.DESIGNS.index(design)]
    )
    truth, base, c = e17.law(design, g)
    raw = [
        np.stack([e17.cvine.simulate(truth, t, m, rng) for t in range(e17.T)])
        for m in (n, n, e17.TEST)
    ]
    data = [np.stack([e17.cvine.pseudo_observations(x) for x in raw[0]])] + [
        e17.training_transform(raw[0], r) for r in raw[1:]
    ]
    low = e17.lower_fit(data[0])
    z = ndtri(raw[2][:, :, 0])
    eta = base[:, None] + c[:, None] * z
    truth_active = half_peak(c)
    fits = {}
    for label in ("normal", "percentile"):
        components = [
            (("rank_" + s if label == "percentile" and s != "product" else s), m)
            for s, m in e17.COMPONENTS
        ]
        ins = [e17.tr.edge_inputs(low, list(role), 2, 0, components) for role in data]
        train = e17.tr.edge_data(*ins[0])
        val = e17.tr.edge_data(*ins[1], centre=train.means)
        test = e17.tr.edge_data(*ins[2], centre=False)
        f = [np.stack(x[2]) for x in ins]
        if label == "normal":
            pen = e17.tr.penalty(4, **ref["penalty"])
            model = e17.tr.fit(train, pen)
        else:
            model, pen = e17.tune_joint(train, val, 4, n)

        def measure(pred):
            return e17.measures(pred, test.x, test.y, eta, z)

        lr = measure(e17.predictor(model.coefficients(), f[2]))
        intercept, means, best = select_moments(train, val, f[0], f[1])
        mr = measure(np.arctanh(fitted_rho(intercept, f[2] - means, best[1])))
        fits[label] = dict(
            validation_log=e17.tr.score(model.theta, val),
            validation_mse=best[0],
            joint_exact=half_peak(lr["slope"]) == truth_active,
            moment_exact=half_peak(mr["slope"]) == truth_active,
            joint_slope=lr["slope"],
            moment_slope=mr["slope"],
            joint_test_log=float(np.mean(lr["score"])),
            moment_test_log=float(np.mean(mr["score"])),
            penalty=e17.clean(dict(jump=pen.jump, smooth=pen.smooth)),
        )
        if label == "normal":
            anchor = max(
                np.max(np.abs(np.array(lr[field]) - ref[name]))
                for field, name in (("score", "scores"), ("slope", "slope"))
            )
            if anchor > 1e-5 or fits[label]["moment_exact"] != bool(ref["moment"]):
                raise ValueError(
                    f"Original fit did not reproduce for {ref['key']}: {anchor}, {fits[label]['moment_exact']}"
                )
    joint = (
        "percentile"
        if fits["percentile"]["validation_log"]
        > fits["normal"]["validation_log"] + 1e-12
        else "normal"
    )
    moment = (
        "percentile"
        if fits["percentile"]["validation_mse"] < fits["normal"]["validation_mse"]
        else "normal"
    )
    result = dict(
        key=ref["key"],
        original_max_abs_error=float(anchor),
        joint_choice=joint,
        moment_choice=moment,
        fits=fits,
    )
    write(output / f"{design}_{g}_{n}_{seed}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    ref = modes.add_parser("references")
    ref.add_argument("source", type=Path)
    ref.add_argument("destination", type=Path)
    fit = modes.add_parser("fit")
    fit.add_argument("source", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--part", type=int, default=0)
    fit.add_argument("--parts", type=int, default=1)
    fit.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "references":
        references(args.source, args.destination)
    else:
        if not (0 <= args.part < args.parts and args.workers > 0):
            parser.error("Invalid shard or worker count")
        rows = json.loads(args.source.read_text())[args.part :: args.parts]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(fit_one, ((r, args.output) for r in rows)))
        print(f"Completed {len(rows)} reference-checked datasets", flush=True)
