"""Export cohort simulation counts, high-exposure estimates and temporal-clustering checks."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import e63_cohort2_gate as gate


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def wilson(hits, n):
    p, z = hits/n, 1.959963984540054
    denom = 1 + z*z/n
    midpoint = (p + z*z/(2*n)) / denom
    width = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return midpoint-width, midpoint+width


def export(initial, fresh, target, evidence):
    pop = json.loads(target.read_text())
    ref = pop["full"]["contrast"]
    per_cohort, conditions = [], []
    for series, directory in (("initial", initial), ("fresh", fresh)):
        for law in gate.SCENARIOS:
            rows = []
            for line in (directory / f"cohorts_{law}.jsonl").read_text().splitlines():
                r = json.loads(line)
                estimate, se = r["trios"]["cohort"][:2]
                groups = {g: v[0] if v is not None else float("nan") for g, v in r["trios"]["groups"].items()}
                calibrated = 1.11 * se
                verdict = gate.cohort_module().rule_d2(estimate, calibrated, groups)[0]
                rows.append(dict(series=series, law=law, seed=r["seed"], replicate=r["replicate"], contrast=estimate,
                                 raw_se=se, adjusted_se=calibrated, raw_excludes_zero=int(abs(estimate/se)>=1.96),
                                 adjusted_excludes_zero=int(abs(estimate/calibrated)>=1.96), full_rule=int(verdict),
                                 high_exposure_outside=int(abs(estimate-ref)>1.96*calibrated)
                                 if series=="fresh" and law=="pairs" else ""))
            rows.sort(key=lambda x:x["replicate"])
            n = len(rows)
            if n != 200 or len({r["replicate"] for r in rows}) != n:
                raise ValueError("Incomplete or repeated cohort simulation.")
            hits = sum(r["adjusted_excludes_zero"] for r in rows)
            lo, hi = wilson(hits,n)
            conditions.append(dict(series=series, law=law, cohorts=n, mean=mean(r["contrast"] for r in rows),
                                   sd=stdev(r["contrast"] for r in rows), mean_raw_se=mean(r["raw_se"] for r in rows),
                                   raw_hits=sum(r["raw_excludes_zero"] for r in rows), adjusted_hits=hits,
                                   wilson_lo=lo, wilson_hi=hi, full_rule_hits=sum(r["full_rule"] for r in rows)))
            per_cohort.extend(rows)
    write_rows(evidence / "margin_cohorts.tsv", per_cohort)
    write_rows(evidence / "margin_calibration.tsv", conditions)

    sizes = []
    for exposure, results in ((32, pop["blocks"]), (128, pop["halves"]), (256, [pop["full"]])):
        for row in results:
            sizes.append(dict(exposure=exposure, first_batch=min(row["batches"]), last_batch=max(row["batches"]),
                              ripples=row["ripples"], overlapping=row["overlap"], separate=row["separate"],
                              contrast=row["contrast"], batch_mcse=pop["batch_mcse"] if exposure==256 else ""))
    write_rows(evidence / "margin_exposure.tsv", sizes)
    temporal = []
    for name, file, group, blocks, field, factor in (
        ("Achilles", "first_cohort_reserved.tsv", "achilles", "sleep bout", "se_bouts", 1.),
        ("Achilles and Cicero", "first_cohort_reserved.tsv", "achilles_cicero", "sleep bout", "se_bouts", 1.),
        ("Five rats", "second_cohort.tsv", "cohort", "five-minute block", "se_blocks", 1.11)):
        with (evidence / file).open() as stream:
            row, = [r for r in csv.DictReader(stream, delimiter="\t") if
                    (r["group"], r["quantity"], r["contrast"]) == (group, "trios_difference", "maze")]
        d = float(row["delta"])
        for grouping, se in (("ripple", float(row["se"])), (blocks, float(row[field]))):
            temporal.append(dict(animals=name, grouping=grouping, contrast=d, raw_se=se, multiplier=factor,
                                 adjusted_se=se*factor, lower=d-1.96*se*factor, upper=d+1.96*se*factor))
    write_rows(evidence / "margin_clustering.tsv", temporal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "fresh", "target", "evidence"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    export(args.initial, args.fresh, args.target, args.evidence)
