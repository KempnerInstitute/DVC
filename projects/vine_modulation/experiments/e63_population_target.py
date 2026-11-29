"""Estimate the marginal trio target of the published changing-pair calibration law.

Use one BLAS thread per process. Run 'simulate' for every session and batch,
then 'tables' for the same jobs after all simulations, then 'summarize'.
All nine sessions contribute with their original ratio of pre/post ripples.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import e63_cohort2_gate as gate


LAW_SEED = 990640
DRAW_SEED = 20261129
BATCHES = 16
REPEATS = 16


def simulate(args):
    if gate.PAIR_AFTER != 0.3 or gate.SEPARATE_AFTER != 0 or gate.BY_SESSION is not None:
        raise ValueError("The population calculation requires the original changing-pair law.")
    session = sorted(gate.cohort_module().SESSIONS)[args.session]
    template = gate.template(args.census, args.fields, session)
    out = args.out / session
    out.mkdir(parents=True, exist_ok=True)
    result = dict(session=session, batch=args.batch, cells=len(template["rate_a"]),
                  repeats=REPEATS, law_seed=LAW_SEED, draw_seed=DRAW_SEED)
    for period, key, which in (("A", "A", 0), ("B", "B_pairs", 1)):
        prefix = args.calibration / (session + "__" + key)
        cfg = json.loads(prefix.with_suffix(".json").read_text())
        if (cfg["seed"], cfg["session"], cfg["law"], cfg["pair_after"]) != (LAW_SEED, session, key, 0.3):
            raise ValueError("Calibration provenance mismatch in " + str(prefix))
        intercept = np.load(prefix.with_suffix(".npy"))
        model = gate.law(len(intercept), template["sets"], "pairs", period, LAW_SEED, template["index"])
        model["sigma"] = cfg["sigma"]
        n = template["n_" + period.lower()]
        packed, counts = [], []
        for repeat in range(REPEATS):
            rng = np.random.default_rng([DRAW_SEED, args.session, args.batch, repeat, which])
            x = gate.simulate(rng, n, intercept, model)
            packed.append(np.packbits(x, axis=1, bitorder="little"))
            counts.append(np.bincount(x.sum(axis=1), minlength=len(intercept) + 1))
        result[period] = np.concatenate(packed)
        result["hist_" + period] = np.sum(counts, axis=0)
    dest = out / f"draws_{args.batch:02d}.npz"
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, **result)
    os.replace(tmp, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("simulate", "tables", "summarize"))
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--session", type=int, choices=range(9))
    parser.add_argument("--batch", type=int, choices=range(BATCHES))
    args = parser.parse_args()
    if args.stage != "summarize" and (args.session is None or args.batch is None):
        parser.error("simulate and tables require a session index and a batch index")
    if args.stage == "simulate":
        simulate(args)
    else:
        from e63_population_tables import summarize, tables
        (tables if args.stage == "tables" else summarize)(args)


if __name__ == "__main__":
    main()
