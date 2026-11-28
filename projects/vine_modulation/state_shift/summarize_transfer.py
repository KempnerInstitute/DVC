"""Summarize all paired feature-transfer datasets and verify the historical controls."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from itertools import product
import numpy as np

from blind_transfer import CASES as BLIND_LAWS, TASKS
from fig3_moment import PROJECT, TARGETS
from population_transfer import CASES as POPULATION
from summarize_matched import write_table


def population_endpoints(s):
    plants = s["planted"]
    p = dict(
        law=s["law"],
        n=s["n"],
        seed=s["seed"],
        g=s["g"],
        simplified=s["scores"]["simplified"],
        log_gain=s["scores"]["assembled"] - s["scores"]["simplified"],
        extra_installed=sum(bool(r["installed"]) for r in s["unplanted"]),
        extra_changes=sum(bool(r["change"]) for r in s["unplanted"]),
        constant_changes=sum(
            bool(r["change"]) for r in plants if r["shape"] == "constant"
        ),
        n_constant=sum(r["shape"] == "constant" for r in plants),
        screened_components=s["components"],
        fallback=int(bool(s["whole"]["fallback"])),
    )
    p["terms"] = []
    for r in plants:
        if r["shape"] not in ("a", "b", "constant", "ramp"):
            raise ValueError("Unknown type of planted time course")
        p["terms"].append(
            dict(
                subset=sorted(r["subset"]),
                order=r["order"],
                course=r["shape"],
                installed=int(bool(r["installed"])),
                changed=int(bool(r["change"])),
                exact=int(
                    bool(r["installed"] and r["windows_true"] == r["windows_on"])
                ),
            )
        )
    return p


def prepare(source, e80_table, old_blind, output):
    evidence = PROJECT / "figures/evidence"
    challenge = json.loads((evidence / "worked.json").read_text())["challenge"]
    hashes = {(r["law"], r["n"], r["seed"]): r["sha256"] for r in challenge}
    with e80_table.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            key = (r["law"], int(r["n"]), int(r["seed"]))
            if key in hashes:
                assert hashes[key] == r["sha256"]
            hashes[key] = r["sha256"]
    source_records = []
    for law, n, seed in POPULATION:
        g = 0.0 if seed in (990003, 991803) else 0.6
        label = "e31_a2" if law != "quartets" else ("e80" if seed >= 991800 else "e80p")
        path = (
            source
            / ("e31" if law != "quartets" else "e80")
            / f"{label}_{law}_n{n}_g{g}_s{seed}.json"
        )
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == hashes[law, n, seed], path
        z = population_endpoints(json.loads(data)["summary"])
        source_records.append(dict(**z, sha256=hashes[law, n, seed]))
    original_m = json.loads((old_blind / "moment.json").read_text())["sim"]
    orig = {
        (r["case"], r["replicate"]): r
        for path in old_blind.glob("continuous_controls_*.json")
        for r in json.loads(path.read_text())
    }
    blind = []
    for r in original_m:
        old = orig[r["case"], r["replicate"]]
        out = r["result"]
        assert old["true_cut"] == r["true_cut"]
        blind.append(
            dict(
                case=r["case"],
                rep=r["replicate"],
                cut=r["true_cut"],
                vine=[
                    sorted(old["selected"]),
                    old["selected"][0],
                    old["boundary"],
                    old["supported"],
                ],
                moment=[sorted(out["subset"]), out["cut"], out["supported"]],
            )
        )
    assert len(source_records) == 78 and len(blind) == 80
    output.write_text(
        json.dumps(dict(population=source_records, blind=blind), separators=(",", ":"))
        + "\n"
    )


def known_summary(root, out):
    records = []
    for path in sorted((root / "known").glob("*.json")):
        r = json.loads(path.read_text())
        design, g, n, seed = r["key"]
        fits = r["fits"]
        row = dict(
            design=design, g=g, n=n, seed=seed, anchor=r["original_max_abs_error"]
        )
        for m in ("joint", "moment"):
            old = fits["normal"]
            choice = r[m + "_choice"]
            new = fits[choice]
            row.update(
                {
                    m + "_choice": choice,
                    m + "_old": int(old[m + "_exact"]),
                    m + "_expanded": int(new[m + "_exact"]),
                    m + "_log_delta": new[m + "_test_log"] - old[m + "_test_log"],
                }
            )
        records.append(row)
    keys = {(r["design"], r["g"], r["n"], r["seed"]) for r in records}
    assert keys == TARGETS and len(records) == 720
    assert max(r["anchor"] for r in records) <= 1e-5
    write_table(out / "transfer_known_trials.csv", records)
    rng = np.random.default_rng(28112026)
    table = []
    for n, m in product((100, 250, 1000), ("joint", "moment")):
        rs = [r for r in records if r["n"] == n]
        a = np.array([r[m + "_old"] for r in rs])
        b = np.array([r[m + "_expanded"] for r in rs])
        d = b - a
        draws = np.zeros(20000)
        for design, g in sorted({(r["design"], r["g"]) for r in rs}):
            idx = [i for i, r in enumerate(rs) if (r["design"], r["g"]) == (design, g)]
            assert len(idx) == 40
            draws += d[rng.choice(idx, size=(len(draws), len(idx)), replace=True)].sum(
                axis=1
            ) / len(rs)
        lo, hi = np.quantile(draws, [0.025, 0.975])
        table.append(
            dict(
                n=n,
                estimator=m,
                datasets=len(rs),
                original=int(a.sum()),
                expanded=int(b.sum()),
                improved=int((d > 0).sum()),
                lost=int((d < 0).sum()),
                difference=d.mean(),
                lower=lo,
                upper=hi,
                percentile_selected=sum(r[m + "_choice"] == "percentile" for r in rs),
                mean_log_delta=np.mean([r[m + "_log_delta"] for r in rs]),
            )
        )
    assert [r["original"] for r in table] == [150, 121, 211, 187, 240, 240]
    write_table(out / "transfer_known.csv", table)
    return table


def population_summary(root, reference, out):
    original = {(r["law"], r["n"], r["seed"]): r for r in reference["population"]}
    assert set(original) == set(POPULATION)
    rows = []
    terms = []
    for key in POPULATION:
        law, n, seed = key
        s = json.loads(
            (root / "population_final" / f"{law}_{n}_{seed}.json").read_text()
        )["summary"]
        assert (s["law"], s["n"], s["seed"], s["d"], s["replicates"]) == (*key, 50, 399)
        new = population_endpoints(s)
        old = original[key]
        assert abs(new["simplified"] - old["simplified"]) < 1e-6, key
        study = (
            "challenge"
            if law != "quartets"
            else ("quartets" if seed >= 991800 else "quartets_paired")
        )

        def term_keys(r):
            return [(i["subset"], i["order"], i["course"]) for i in r["terms"]]

        assert term_keys(new) == term_keys(old), key
        for version, values in (("original", old), ("expanded", new)):
            simple = {k: v for k, v in values.items() if k not in ("terms", "sha256")}
            for order in (3, 4):
                ep = [
                    t
                    for t in values["terms"]
                    if t["order"] == order and t["course"] in ("a", "b")
                ]
                simple[f"episodes_{order}"] = len(ep)
                simple[f"recovered_{order}"] = sum(
                    t["installed"] and t["changed"] and t["exact"] for t in ep
                )
            rows.append(dict(study=study, version=version, **simple))
            for t in values["terms"]:
                terms.append(
                    dict(
                        study=study,
                        version=version,
                        law=law,
                        n=n,
                        seed=seed,
                        **dict(t, subset="-".join(map(str, t["subset"]))),
                    )
                )
    write_table(out / "transfer_population_trials.csv", rows)
    write_table(out / "transfer_population_terms.csv", terms)
    table = []
    for study, version in product(
        ("challenge", "quartets", "quartets_paired"), ("original", "expanded")
    ):
        rs = [r for r in rows if (r["study"], r["version"]) == (study, version)]
        controls = [r for r in rs if r["g"] == 0]
        positive = [r for r in rs if r["g"] > 0]
        sums = {
            k: sum(r[k] for r in rs)
            for k in (
                "episodes_3",
                "recovered_3",
                "episodes_4",
                "recovered_4",
                "n_constant",
                "constant_changes",
                "extra_installed",
                "extra_changes",
            )
        }
        table.append(
            dict(
                study=study,
                version=version,
                datasets=len(rs),
                **sums,
                null_datasets=len(controls),
                null_with_install=sum(r["extra_installed"] > 0 for r in controls),
                null_with_change=sum(r["extra_changes"] > 0 for r in controls),
                gain_over_simplified=sum(r["log_gain"] > 0 for r in positive),
                planted_datasets=len(positive),
                mean_planted_log_gain=float(np.mean([r["log_gain"] for r in positive])),
            )
        )
    assert (
        table[0]["recovered_3"],
        table[0]["episodes_3"],
        table[0]["recovered_4"],
        table[0]["episodes_4"],
    ) == (104, 138, 4, 24)
    assert (table[2]["recovered_4"], table[2]["episodes_4"]) == (20, 24)
    write_table(out / "transfer_population.csv", table)
    return table


def blind_summary(root, reference, out):
    refs = {(r["case"], r["rep"]): r for r in reference["blind"]}
    rows = []
    original_matches = 0
    for case, rep in TASKS:
        r = json.loads((root / "blind" / f"{case}_{rep}.json").read_text())
        assert (r["case"], r["rep"]) == (case, rep)
        is_old = (case, rep) in refs
        checked = {}
        for m, s in r["results"].items():
            p = s["nomination"]
            trio = p["trio"]
            cut = p["cut"]
            k = tuple(trio), cut
            shared = s["refit"], s["density"], s["moment"]
            assert shared == checked.setdefault(k, shared)
            if is_old:
                old = refs[case, rep]
                assert old["cut"] == r["true_cut"]
                if m == "legacy":
                    assert [
                        trio,
                        p["root"],
                        cut,
                        s["locked_density"]["supported"],
                    ] == old["vine"]
                if m == "symmetric":
                    assert [trio, cut, s["moment"]["supported"]] == old["moment"]
            positive = case.startswith("step")
            row = dict(
                group="original" if is_old else "fresh",
                case=case,
                rep=rep,
                true_cut=r["true_cut"],
                estimator=m,
                true_shortlisted=int(r["true_shortlisted"]),
                trio="-".join(map(str, trio)),
                root=p["root"],
                feature=p["feature"],
                cut=cut,
                correct_trio=int(trio == [0, 1, 2]) if positive else "",
                exact=int(trio == [0, 1, 2] and cut == r["true_cut"])
                if positive
                else "",
            )
            for rule in ("density", "moment", "locked_density"):
                row[rule] = int(s[rule]["supported"])
                row[rule + "_exact"] = (
                    int(bool(row["exact"] and row[rule])) if positive else ""
                )
            support = s["density"]
            row["test_laps"] = support["laps"]
            row["density_validation_gain"] = support["validation"]
            for index, comparator in enumerate(("absent", "persistent")):
                row["density_mean_vs_" + comparator] = support["mean"][index]
                row["density_lower_vs_" + comparator] = support["lower"][index]
            rows.append(row)
        original_matches += is_old
    assert len(rows) == 960 and original_matches == 80
    write_table(out / "transfer_blind_trials.csv", rows)
    table = []
    for group, case, m in product(
        ("original", "fresh"),
        BLIND_LAWS,
        ("legacy", "expanded", "symmetric", "conditional_moment"),
    ):
        rs = [
            r
            for r in rows
            if (r["group"], r["case"], r["estimator"]) == (group, case, m)
        ]
        table.append(
            dict(
                group=group,
                case=case,
                estimator=m,
                datasets=len(rs),
                **{
                    k: sum(r[k] for r in rs) if rs[0][k] != "" else ""
                    for k in (
                        "true_shortlisted",
                        "correct_trio",
                        "exact",
                        "density",
                        "density_exact",
                        "moment",
                        "moment_exact",
                        "locked_density",
                        "locked_density_exact",
                    )
                },
            )
        )
    write_table(out / "transfer_blind.csv", table)
    pairs = []
    for group, case in product(("original", "fresh"), BLIND_LAWS):
        subset = {
            (r["rep"], r["estimator"]): r
            for r in rows
            if (r["group"], r["case"]) == (group, case)
        }
        reps = sorted({rep for rep, _ in subset})
        metrics = (
            ("exact", "density_exact", "moment_exact")
            if case.startswith("step")
            else ("density", "moment")
        )
        for first, second in (
            ("legacy", "expanded"),
            ("expanded", "symmetric"),
            ("expanded", "conditional_moment"),
            ("symmetric", "conditional_moment"),
        ):
            for metric in metrics:
                diff = np.array(
                    [
                        subset[rep, second][metric] - subset[rep, first][metric]
                        for rep in reps
                    ]
                )
                pairs.append(
                    dict(
                        group=group,
                        case=case,
                        first=first,
                        second=second,
                        metric=metric,
                        datasets=len(reps),
                        first_only=int(sum(diff < 0)),
                        second_only=int(sum(diff > 0)),
                        equal=int(sum(diff == 0)),
                    )
                )
    write_table(out / "transfer_blind_pairs.csv", pairs)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="mode", required=True)
    pre = cmd.add_parser("references")
    for name in ("population_source", "e80_manifest", "old_blind", "output"):
        pre.add_argument(name, type=Path)
    for mode in ("known", "blind", "population", "all"):
        run = cmd.add_parser(mode)
        for name in ("root", "references", "output"):
            run.add_argument(name, type=Path)
    a = parser.parse_args()
    if a.mode == "references":
        prepare(a.population_source, a.e80_manifest, a.old_blind, a.output)
    else:
        a.output.mkdir(exist_ok=True, parents=True)
        ref = json.loads(a.references.read_text())
        if a.mode in ("known", "all"):
            known = known_summary(a.root, a.output)
        if a.mode in ("blind", "all"):
            blind = blind_summary(a.root, ref, a.output)
        if a.mode in ("population", "all"):
            pop = population_summary(a.root, ref, a.output)
        if a.mode == "all":
            reasons = [
                f"known_edge_n{r['n']}"
                for r in known
                if r["estimator"] == "joint" and r["expanded"] < r["original"]
            ]
            for study in ("challenge", "quartets"):
                old, new = [r for r in pop if r["study"] == study]
                for k in ("recovered_3", "recovered_4"):
                    if new[k] < old[k]:
                        reasons.append(f"{study}_{k}")
                for k in (
                    "null_with_install",
                    "null_with_change",
                    "extra_changes",
                    "constant_changes",
                ):
                    if new[k] > old[k]:
                        reasons.append(f"{study}_{k}")
            (a.output / "decision.json").write_text(
                json.dumps(
                    dict(
                        known_datasets=720,
                        challenge_datasets=64,
                        quartet_datasets=14,
                        blind_datasets=240,
                        old_blind_reproduced=80,
                        eligible_for_promotion=not reasons,
                        failed_promotion_checks=reasons,
                    ),
                    indent=2,
                )
                + "\n"
            )
