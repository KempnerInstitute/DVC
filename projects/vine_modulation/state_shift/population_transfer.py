"""Repeat the E31 and E80 population fits with the expanded one-variable screen."""

import argparse
import json
from itertools import product
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "experiments"))
import e31_challenge
import e80_laws

SHAPES = ("linear", "quadratic", "rank_linear", "rank_quadratic")
LAWS = ("step", "ushape", "clayton", "sum", "hub", "mixed", "exposed", "nested")
CASES = [
    (law, n, seed) for law, n, seed in product(LAWS, (300, 1000), range(990000, 990004))
]
CASES += [
    ("quartets", n, s)
    for n, s in product((300, 1000), (*range(991800, 991804), *range(990000, 990003)))
]


def run(index, output, workers):
    law, n, seed = CASES[index]
    g = 0.0 if seed in (990003, 991803) else 0.6
    source = e80_laws.generate if law == "quartets" else None
    summary, edges = e31_challenge.run(
        law, n, g, seed, workers, generator=source, shapes=SHAPES
    )
    artifact = dict(summary=summary, edges=edges, tested_shapes=SHAPES)
    target = output / f"{law}_{n}_{seed}.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(
        json.dumps(artifact, default=lambda x: x.tolist(), allow_nan=False) + "\n"
    )
    temp.replace(target)
    print(target.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=int, choices=range(len(CASES)))
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    run(args.index, args.output, args.workers)
