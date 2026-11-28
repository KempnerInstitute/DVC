"""Count supported exact dates in the earlier eight-window shape experiment."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path


def summarize(source, output):
    rows = json.loads(source.read_text())
    design = set(product((100, 300), ("pairs", "persistent", "reversal"), range(40)))
    keys = {(r["n"], r["case"], r["rep"]) for r in rows}
    if len(rows) != len(design) or keys != design:
        raise ValueError("Expected 240 unique shape datasets")
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("n", "method", "supported_exact", "datasets"))
        for n, method in product((100, 300), ("vine", "linear", "aware")):
            cell = [r for r in rows if r["n"] == n and r["case"] == "reversal"]
            success = sum(r[method]["supported"] and r[method]["cut"] == r["cut"] for r in cell)
            writer.writerow((n, method, success, len(cell)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.source, args.output)
