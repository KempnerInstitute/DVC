"""Typeset the class-change calibration counts from their simulation summaries."""
import argparse
import csv
from pathlib import Path


def render(folder):
    def counts(file, key):
        with (folder / file).open() as stream:
            rows = [r for r in csv.DictReader(stream,delimiter="\t") if r["comparison"] == "class_change"]
        result = {(r["group"],r["scenario"]):int(r[key]) for r in rows}
        assert len(rows) == len(result) == 6 and all(int(r["cohorts"]) == 24 for r in rows)
        return result
    standard = counts("fold_calibration.tsv","training_scaled_exceedances")
    common = counts("common_count_scenarios.tsv","crossings")
    lines = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
             r"Matched to & Count unit & Replay alone & Shared change & Overlap change \\", r"\midrule"]
    for group, label in (("cohort","Independent cohort"),("achilles","Achilles")):
        for unit, data in (("Per class SD",standard),("Per active pair",common)):
            cells = " & ".join(str(data[group,condition]) for condition in ("replay","apart","class"))
            lines.append(f"{label} & {unit} & {cells} " + r"\\")
    lines.extend((r"\bottomrule",r"\end{tabular}"))
    return "\n".join(lines)+"\n"


def margin_table(folder):
    """Counts and Wilson intervals for the pooled three-cell shift in simulated cohorts."""
    with (folder / "margin_calibration.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    names = {"rates": "Rates", "pairs": "Pair couplings", "gain": "Shared gain", "shift": "Planted trio shift"}
    lines = [r"\begin{tabular}{@{}llrrrrrr@{}}\toprule",
             r"Series & Changing quantity & Mean & SD & SE & Raw & Adjusted (95\% CI) & Rule \\\midrule"]
    for row in rows:
        assert int(row["cohorts"]) == 200
        interval = r"%.1f--%.1f\%%" % (100*float(row["wilson_lo"]), 100*float(row["wilson_hi"]))
        adjusted = f'{row["adjusted_hits"]} ({interval})'
        fields = [row["series"].title(), names[row["law"]], "$%+.3f$" % float(row["mean"]),
                  f'{float(row["sd"]):.3f}', f'{float(row["mean_raw_se"]):.3f}', row["raw_hits"],
                  adjusted, row["full_rule_hits"]]
        lines.append(" & ".join(fields) + r" \\")
    return "\n".join(lines + [r"\bottomrule\end{tabular}"]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parent/"evidence"/"hippocampus")
    parser.add_argument("--margins", action="store_true", help="Render the fixed-margin cohort calibration")
    args = parser.parse_args()
    args.output.write_text((margin_table if args.margins else render)(args.inputs))
