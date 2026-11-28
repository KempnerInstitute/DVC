"""Assemble the matched timing and forecasting studies from complete, seed-level records."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "figures"))
from known_edge_timing import TARGETS, half_peak

LAWS = ("gaussian", "clayton_mixture")
CASES = ("pairs", "persistent", "reversal")
METHODS = ("vine", "moment")
DRAWS = 20000
BOOT_SEED = 20261127


def read_parts(folder, pattern, fields, expected):
    records = {}
    for filename in sorted(folder.glob(pattern)):
        for row in json.loads(filename.read_text()):
            key = tuple(row[f] for f in fields)
            if key in records:
                raise ValueError(f"Repeated dataset {key}")
            records[key] = row
    if records.keys() != expected:
        raise ValueError(
            f"Incomplete or unexpected records in {folder}: {len(records)} of {len(expected)}"
        )
    return records


def read_table(path, delimiter=","):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def write_table(path, rows, delimiter=","):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, list(rows[0]), delimiter=delimiter, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def timing(folder, evidence, output):
    raw = read_parts(folder, "fig3_*.json", ("design", "g", "n", "seed"), TARGETS)
    original = read_table(evidence / "known_edge_timing.csv")
    rows = []
    keys = set()
    for row in original:
        key = (row["design"], float(row["g"]), int(row["n"]), int(row["seed"]))
        item = raw[key]
        if (
            key in keys
            or item["status"] != "fit"
            or max(item["oracle_error"], item["window_error"]) > 1.0e-5
        ):
            raise ValueError(f"Unverified timing dataset {key}")
        if sorted(half_peak(item["slope"])) != item["selected_windows"]:
            raise ValueError(f"Invalid activity flag {key}")
        keys.add(key)
        rows.append(dict(row, half_moment=item["exact"]))
    if keys != TARGETS:
        raise ValueError("Incomplete historical comparisons")
    write_table(output / "known_edge_timing_with_moments.csv", rows)
    examples = read_table(evidence / "figures" / "known_edge_examples.tsv", "\t")
    for row in examples:
        key = (row["design"], float(row["strength"]), int(row["n"]), int(row["seed"]))
        row["moment"] = f'{raw[key]["slope"][int(row["window"])-1]:.6f}'
    if len(examples) != 48:
        raise ValueError("Expected two complete illustrative paths")
    write_table(output / "known_edge_examples_with_moments.tsv", examples, "\t")
    return dict(
        trials=len(raw),
        oracle_max=max(t["oracle_error"] for t in raw.values()),
        window_max=max(t["window_error"] for t in raw.values()),
    )


def forecasts(folder, output):
    expected = set(product((100, 300), LAWS, CASES, range(80)))
    raw = read_parts(folder, "forecast_*.json", ("n", "law", "case", "rep"), expected)
    flat = []
    for (n, law, case, rep), row in sorted(raw.items()):
        if (
            row["seed"] != [9140327, n, LAWS.index(law), rep]
            or not 2 <= row["true_cut"] <= 6
        ):
            raise ValueError("Unexpected randomization")
        if row["true_cut"] != raw[n, law, "persistent", rep]["true_cut"]:
            raise ValueError("Unmatched boundaries")
        entry = dict(n=n, law=law, case=case, rep=rep, true_cut=row["true_cut"])
        for method in METHODS:
            scores = row[method]
            for name in ("changing_brier", "persistent_brier"):
                if not 0 <= scores[name] <= 1:
                    raise ValueError(f"Invalid Brier loss {scores}")
            if not np.isclose(
                scores["gain"],
                scores["persistent_brier"] - scores["changing_brier"],
                atol=1.0e-13,
                rtol=0,
            ):
                raise ValueError("Held-out difference disagrees with the two scores")
            for name, val in scores.items():
                entry[method + "_" + name] = val
            entry[method + "_located"] = int(scores["boundary"] == row["true_cut"])
            entry[method + "_supported_exact"] = int(
                scores["supported"] and scores["boundary"] == row["true_cut"]
            )
        flat.append(entry)
    write_table(output / "matched_forecast_trials.csv", flat)
    summary = []
    rng = np.random.default_rng(BOOT_SEED)
    for n, law in product((100, 300), LAWS):
        samples = rng.integers(0, 80, size=(DRAWS, 80))

        def add(case, metric, values):
            values = np.asarray(values, dtype=float)
            if not np.all(np.isfinite(values)):
                raise ValueError((n, law, case, metric))
            lo, hi = np.quantile(values[samples].mean(axis=1), (0.025, 0.975))
            summary.append(
                dict(
                    n=n,
                    law=law,
                    condition=case,
                    metric=metric,
                    mean=float(values.mean()),
                    lower=float(lo),
                    upper=float(hi),
                    datasets=80,
                )
            )

        gaps = {}
        for case in CASES:
            rows = sorted(
                (
                    row
                    for row in flat
                    if (row["n"], row["law"], row["case"]) == (n, law, case)
                ),
                key=lambda row: row["rep"],
            )

            def col(method, metric):
                return np.array(
                    [row[f"{method}_{metric}"] for row in rows], dtype=float
                )

            for method in METHODS:
                for metric in (
                    "persistent_brier",
                    "changing_brier",
                    "gain",
                    "conditional_log",
                    "log_gain",
                    "supported",
                ):
                    add(case, method + "_" + metric, col(method, metric))
                if case == "reversal":
                    for metric in ("located", "supported_exact"):
                        add(case, method + "_" + metric, col(method, metric))
            gaps[case] = col("vine", "gain") - col("moment", "gain")
            add(case, "differential_change_gain", gaps[case])
            add(
                case,
                "head_to_head",
                col("moment", "changing_brier") - col("vine", "changing_brier"),
            )
            add(
                case,
                "conditional_log_vine_minus_moment",
                col("vine", "conditional_log") - col("moment", "conditional_log"),
            )
        for control in ("persistent", "pairs"):
            add(
                "reversal_minus_" + control,
                "change_specific",
                gaps["reversal"] - gaps[control],
            )
    write_table(output / "matched_forecast_summary.csv", summary)
    return dict(trials=len(flat), draws=DRAWS, bootstrap_seed=BOOT_SEED)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("timing_folder", "forecast_folder", "historical_evidence", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    summary = dict(
        timing=timing(args.timing_folder, args.historical_evidence, args.output),
        forecast=forecasts(args.forecast_folder, args.output),
    )
    (args.output / "matched_study.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
