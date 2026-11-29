"""Exact pattern counts and fixed-margin fits for the high-exposure calibration."""
import json
import os
from pathlib import Path

import numpy as np

from dvc_package.modulation.binary_pooled import ONES, SplitFamily, shared_shift
import e63_cohort2_gate as gate


def activity_edges(histogram):
    """Rounded pooled quartiles, identical to np.quantile on the expanded counts."""
    cumulative = np.cumsum(histogram, dtype=np.int64)
    pos = (cumulative[-1] - 1) * np.array([0.25, 0.5, 0.75])
    low = np.searchsorted(cumulative, np.floor(pos), side="right")
    high = np.searchsorted(cumulative, np.ceil(pos), side="right")
    return np.unique(np.rint(low + (high - low) * (pos % 1)).astype(int))


def pattern_tables(events, trios, edges):
    """Stratify on all cells except the trio; use intersections to count rare triples."""
    totals = events.sum(axis=1)
    tables = np.zeros((len(trios), len(edges) + 1, 8), dtype=np.int64)
    popcount = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint8)
    for total in np.unique(totals):
        z = events[totals == total]
        singles = z.sum(axis=0, dtype=np.int64)
        floating = z.astype(float)
        pairs = (floating.T @ floating).astype(np.int64)
        packed = np.packbits(z.T, axis=1)
        levels = np.searchsorted(edges, int(total) - ONES.astype(int), side="right")
        for start in range(0, len(trios), 256):
            part = trios[start:start + 256]
            i, j, k = part.T
            all_three = popcount[packed[i] & packed[j] & packed[k]].sum(axis=1, dtype=np.int64)
            ij, ik, jk = pairs[i, j], pairs[i, k], pairs[j, k]
            only_i, only_j, only_k = singles[i]-ij-ik+all_three, singles[j]-ij-jk+all_three, singles[k]-ik-jk+all_three
            none = len(z)-singles[i]-singles[j]-singles[k]+ij+ik+jk-all_three
            counts = (none, only_i, only_j, ij-all_three, only_k, ik-all_three, jk-all_three, all_three)
            for h, column in enumerate(counts):
                tables[start:start+len(part), levels[h], h] += column
    if np.any(tables < 0) or not np.all(tables.sum(axis=(1, 2)) == len(events)):
        raise ValueError("The pattern counts did not conserve events.")
    return tables


def tables(args):
    from e63_population_target import BATCHES, LAW_SEED, DRAW_SEED, REPEATS
    session = sorted(gate.cohort_module().SESSIONS)[args.session]
    root = args.out / session
    template = gate.template(args.census, args.fields, session)
    overlap, separate = (np.asarray(template["sets"]["trios_" + cls], dtype=int).reshape(-1, 3)
                         for cls in ("overlapping", "separate"))
    trios = np.concatenate([overlap, separate])
    histogram = np.zeros(len(template["rate_a"]) + 1, dtype=np.int64)
    for batch in range(BATCHES):
        with np.load(root / f"draws_{batch:02d}.npz") as data:
            if (str(data["session"]), int(data["batch"]), int(data["law_seed"]), int(data["draw_seed"]),
                int(data["repeats"])) != (session, batch, LAW_SEED, DRAW_SEED, REPEATS):
                raise ValueError("Draw provenance mismatch.")
            histogram += data["hist_A"] + data["hist_B"]
    edges = activity_edges(histogram)
    result = dict(split=len(overlap), edges=edges, batch=args.batch, session=session, repeats=REPEATS)
    with np.load(root / f"draws_{args.batch:02d}.npz") as data:
        for period in ("A", "B"):
            events = np.unpackbits(data[period], axis=1, count=int(data["cells"]), bitorder="little")
            if len(events) != template["n_" + period.lower()] * REPEATS:
                raise ValueError("Unexpected event count.")
            result[period] = pattern_tables(events, trios, edges)
            result["n_" + period] = len(events)
    dest = root / f"tables_{args.batch:02d}.npz"
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **result)
    os.replace(tmp, dest)


def fit_exposure(root, sessions, batches):
    """Pool counts within each original row, preserving session, trio and population stratum."""
    parts = [([], []), ([], [])]
    total = 0
    cuts = {}
    for session in sessions:
        sums = None
        for batch in batches:
            with np.load(root / session / f"tables_{batch:02d}.npz") as data:
                current = (int(data["split"]), tuple(data["edges"]))
                if int(data["batch"]) != batch or str(data["session"]) != session:
                    raise ValueError("Table provenance mismatch.")
                if sums is None:
                    index = current
                    sums = [data["A"].astype(np.int64), data["B"].astype(np.int64)]
                else:
                    if current != index:
                        raise ValueError("Incompatible row or stratum definitions.")
                    sums[0] += data["A"]
                    sums[1] += data["B"]
                total += int(data["n_A"]) + int(data["n_B"])
        split, edges = index
        cuts[session] = list(map(int, edges))
        for region, lists in zip((slice(None, split), slice(split, None)), parts):
            for output, counts in zip(lists, sums):
                output.append(counts[region].reshape(-1, 8))
    slopes = []
    for periods in parts:
        fit = SplitFamily(*(np.concatenate(p) for p in periods), batch_cells=350_000)
        shift, information, _, _ = shared_shift(fit)
        if not np.isfinite(shift) or information <= 0:
            raise ValueError("Unidentified population shift.")
        slopes.append(float(shift))
        del fit
    return dict(batches=list(batches), ripples=total, overlap=slopes[0], separate=slopes[1],
                contrast=slopes[0] - slopes[1], edges=cuts)


def summarize(args):
    from e63_population_target import BATCHES, LAW_SEED, DRAW_SEED, REPEATS
    sessions = sorted(gate.cohort_module().SESSIONS)
    blocks = [fit_exposure(args.out, sessions, range(i, i+2)) for i in range(0, BATCHES, 2)]
    halves = [fit_exposure(args.out, sessions, range(i, i+8)) for i in (0, 8)]
    full = fit_exposure(args.out, sessions, range(BATCHES))
    se = float(np.std([row["contrast"] for row in blocks], ddof=1) / np.sqrt(len(blocks)))
    record = dict(sessions=sessions, law_seed=LAW_SEED, independent_draw_seed=DRAW_SEED,
                  repeats_per_batch=REPEATS, full=full, halves=halves, blocks=blocks,
                  batch_mcse=se, units="log ratio of odds ratios, overlap minus separate, post minus pre")
    dest = Path(args.out) / "population_target.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(tmp, dest)
