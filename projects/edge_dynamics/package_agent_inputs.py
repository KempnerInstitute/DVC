"""Package the original synthetic S4 inputs and check them against the fits that used them."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo


PREFIX = "dvc_vs_gam_main_v4_20260929"
ROLES = ("train", "validation", "test")
SCORED = {role + ".npy" for role in ROLES} | {"report.json"}
FILES = SCORED | {"truth.json", "training_sorted_margins.npy"}
FILES |= {"raw_" + role + ".npy" for role in ROLES}
FILES |= {role + ".csv.gz" for role in ROLES}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def package(records, segmented_records, destination, receipt):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    datasets = []
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        pending = Path(tmp) / destination.name
        with ZipFile(pending, "w") as archive:
            for index in range(120, 160):
                source = records / f"{PREFIX}_data_{index}"
                report_bytes = (source / "report.json").read_bytes()
                report = json.loads(report_bytes)
                cell = report["cell"]
                n, seed = (100 if index < 140 else 250), 910001 + index % 20
                if ((cell["scenario"]["id"], cell["n"], cell["seed"], cell["smoke"]) != ("S4", n, seed, False)
                        or not all(report[k] for k in ("complete", "inputs_unchanged", "sources_unchanged"))):
                    raise ValueError(f"Unexpected data record for shard {index}")
                hashes = dict(report["artifacts"], **{"report.json": digest(report_bytes)})
                if hashes.keys() != FILES or report["input_hashes"]:
                    raise ValueError(f"Unexpected data artifacts for shard {index}")
                for stage, root in (("native", records), ("GAM", records), ("SA4rsvine", records),
                                    ("SA5cpvine", segmented_records)):
                    fitted = json.loads((root / f"{PREFIX}_{stage}_{index}" / "report.json").read_bytes())
                    used = {Path(path).name: value for path, value in fitted["input_hashes"].items()}
                    if not fitted["complete"] or any(used.get(k) != hashes[k] for k in SCORED):
                        raise ValueError(f"Inputs differed for {stage}, shard {index}")
                folder = f"benchmark_data_{index}"
                for name in sorted(FILES):
                    data = (source / name).read_bytes()
                    if digest(data) != hashes[name]:
                        raise ValueError(f"Original digest mismatch in {folder}/{name}")
                    entry = ZipInfo(folder + "/" + name)
                    entry.external_attr = 0o100644 << 16
                    archive.writestr(entry, data, compress_type=ZIP_STORED if name.endswith(".gz") else ZIP_DEFLATED)
                datasets.append(dict(shard=index, seed=seed, training_per_window=n, files=hashes))
        with ZipFile(pending) as archive:
            for row in datasets:
                for name, expected in row["files"].items():
                    member = f"benchmark_data_{row['shard']}/{name}"
                    if digest(archive.read(member)) != expected:
                        raise ValueError(f"Archive digest mismatch in {member}")
        with pending.open("rb") as stream:
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        result = dict(archive=destination.name, sha256=h.hexdigest(), bytes=pending.stat().st_size,
                      verified_against=["native", "GAM", "SA4rsvine", "SA5cpvine"], datasets=datasets)
        pending.rename(destination)
    receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"{len(datasets)} datasets, {len(FILES) * len(datasets)} files, SHA-256 {result['sha256']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="original data, native, GAM and regime-switching records")
    parser.add_argument("segmented_records", type=Path, help="original family-segmented fit records")
    parser.add_argument("destination", type=Path, help="new ZIP file for distribution")
    parser.add_argument("receipt", type=Path, help="per-file digests and verification record")
    options = parser.parse_args()
    package(options.records, options.segmented_records, options.destination, options.receipt)
