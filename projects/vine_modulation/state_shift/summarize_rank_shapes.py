"""Summarize paired, out-of-sample comparisons on fresh seeds; reject incomplete study cells."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from rank_shape_study import CASES, CUTS, DICTIONARIES, LAWS, REPLICATES, SIZES
from summarize_matched import read_parts, write_table

ESTIMATORS = ("likelihood", "moment")
ARMS = [
    f"{method}_{dictionary}" for method, dictionary in product(ESTIMATORS, DICTIONARIES)
]
DRAWS = 20000
SEED = 27115084


def flatten(source):
    keys = set(product(SIZES, LAWS, CASES, range(REPLICATES)))
    raw = read_parts(source, "trials_*.json", ("n", "law", "condition", "rep"), keys)
    rows = []
    for key in sorted(raw):
        n, law, condition, rep = key
        record = raw[key]
        assert record["seed"] == [27115083, n, LAWS.index(law), rep]
        cut = record["true_cut"]
        assert cut in CUTS and cut == raw[n, law, "persistent", rep]["true_cut"]
        assert set(record["forecasts"]) == set(record["timing"]) == set(ARMS)
        out = dict(n=n, law=law, condition=condition, rep=rep, true_cut=cut)
        for arm in ARMS:
            for which, scores in record["forecasts"][arm].items():
                assert 0 <= scores["brier"] <= 1 and np.isfinite(scores["log_score"])
                assert (
                    scores["cut"] in (0, None)
                    if which == "persistent"
                    else scores["cut"] in CUTS
                )
                for k, v in scores.items():
                    out[f"{arm}_{which}_{k}"] = v
            timing = record["timing"][arm]
            assert timing["cut"] in CUTS
            out[arm + "_timing_shape"] = timing["shape"]
            out[arm + "_located"] = int(timing["cut"] == cut)
            out[arm + "_supported"] = int(timing["supported"])
            out[arm + "_supported_exact"] = int(
                timing["supported"] and timing["cut"] == cut
            )
        rows.append(out)
    return rows


def paired_summary(rows):
    contrasts = []
    counts = []
    rng = np.random.default_rng(SEED)
    for n, law in product(SIZES, LAWS):
        draws = rng.integers(REPLICATES, size=(DRAWS, REPLICATES))

        def add(condition, metric, values):
            values = np.asarray(values, dtype=float)
            assert values.shape == (REPLICATES,) and np.isfinite(values).all()
            lo, hi = np.quantile(values[draws].mean(axis=1), (0.025, 0.975))
            contrasts.append(
                dict(
                    n=n,
                    law=law,
                    condition=condition,
                    metric=metric,
                    mean=float(values.mean()),
                    lower=float(lo),
                    upper=float(hi),
                    datasets=REPLICATES,
                )
            )

        gaps = {}
        for condition in CASES:
            selected = sorted(
                (
                    r
                    for r in rows
                    if (r["n"], r["law"], r["condition"]) == (n, law, condition)
                ),
                key=lambda r: r["rep"],
            )
            assert [r["rep"] for r in selected] == list(range(REPLICATES))

            def col(arm, metric):
                return np.array([r[arm + "_" + metric] for r in selected], dtype=float)

            for dictionary in DICTIONARIES:
                like = "likelihood_" + dictionary
                mom = "moment_" + dictionary
                like_gain = col(like, "persistent_brier") - col(like, "changing_brier")
                mom_gain = col(mom, "persistent_brier") - col(mom, "changing_brier")
                gaps[condition, dictionary] = like_gain - mom_gain
                add(
                    condition,
                    "direct_" + dictionary,
                    col(mom, "changing_brier") - col(like, "changing_brier"),
                )
                add(
                    condition,
                    "log_score_gap_" + dictionary,
                    col(like, "changing_log_score") - col(mom, "changing_log_score"),
                )
                add(condition, "differential_gain_" + dictionary, like_gain - mom_gain)
                if condition == "reversal":
                    add(
                        condition,
                        "supported_date_gap_" + dictionary,
                        col(like, "supported_exact") - col(mom, "supported_exact"),
                    )
            for method in ESTIMATORS:
                a, b = method + "_original", method + "_expanded"
                add(
                    condition,
                    method + "_repair_brier",
                    col(a, "changing_brier") - col(b, "changing_brier"),
                )
                add(
                    condition,
                    method + "_repair_log",
                    col(b, "changing_log_score") - col(a, "changing_log_score"),
                )
                if condition == "reversal":
                    add(
                        condition,
                        method + "_repair_supported_date",
                        col(b, "supported_exact") - col(a, "supported_exact"),
                    )
            for arm in ARMS:
                count = dict(
                    n=n,
                    law=law,
                    condition=condition,
                    arm=arm,
                    datasets=len(selected),
                    supported=int(sum(col(arm, "supported"))),
                )
                for metric in ("located", "supported_exact"):
                    count[metric] = (
                        int(sum(col(arm, metric))) if condition == "reversal" else ""
                    )
                counts.append(count)
        for dictionary in DICTIONARIES:
            add(
                "reversal_minus_persistent",
                "change_specific_" + dictionary,
                gaps["reversal", dictionary] - gaps["persistent", dictionary],
            )
    return contrasts, counts


def decisions(contrasts):
    def at(law, n, condition, metric):
        return next(
            r
            for r in contrasts
            if (r["law"], r["n"], r["condition"], r["metric"])
            == (law, n, condition, metric)
        )

    result = {}
    for law in LAWS:

        def positive(condition, metric):
            return all(at(law, n, condition, metric)["lower"] > 0 for n in SIZES)

        direct = positive("reversal", "direct_expanded")
        result[law] = dict(
            improves_native_at_both_sizes=positive(
                "reversal", "likelihood_repair_brier"
            ),
            beats_equal_feature_moments_at_both_sizes=direct,
            change_specific_advantage=direct
            and positive("reversal_minus_persistent", "change_specific_expanded"),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = flatten(args.source)
    contrasts, counts = paired_summary(rows)
    write_table(args.output / "trials.csv", rows)
    write_table(args.output / "contrasts.csv", contrasts)
    write_table(args.output / "timing.csv", counts)
    result = decisions(contrasts)
    (args.output / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{len(rows)} verified datasets", json.dumps(result))
