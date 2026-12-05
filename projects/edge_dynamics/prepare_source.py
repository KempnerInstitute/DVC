"""Assemble the frozen fitting code in a new directory from a public DVC checkout."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent


def prepare(checkout, output):
    if output.exists():
        raise FileExistsError(f"Choose a new destination: {output}")
    manifest = json.loads((HERE / "sources.json").read_text())
    commit = manifest["base_commit"]
    base = subprocess.check_output(["git", "--no-optional-locks", "-C", str(checkout), "archive",
                                    commit, "src/dvc_package"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "study"
        staging.mkdir()
        with tarfile.open(fileobj=io.BytesIO(base)) as tar:
            for member in tar:
                parts = PurePosixPath(member.name)
                if parts.is_absolute() or ".." in parts.parts or parts.parts[:2] != ("src", "dvc_package"):
                    if member.isdir() and member.name == "src":
                        continue
                    raise ValueError(member.name)
                if member.isdir():
                    continue
                if not member.isreg():
                    raise ValueError(member.name)
                target = staging / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(member).read())
        with zipfile.ZipFile(HERE / "study_overlay.zip") as overlay:
            if set(overlay.namelist()) != set(manifest["files"]):
                raise ValueError("Archive file list differs from the source manifest")
            for name, record in manifest["files"].items():
                parts = PurePosixPath(name)
                if parts.is_absolute() or ".." in parts.parts:
                    raise ValueError(name)
                data = overlay.read(name)
                if hashlib.sha256(data).hexdigest() != record["sha256"]:
                    raise ValueError(f"Source hash mismatch: {name}")
                target = staging / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        frozen = {"repositories": {"library": {"head": commit}, "study_overlay": {
                        "sha256": hashlib.sha256((HERE / "study_overlay.zip").read_bytes()).hexdigest()}}}
        (staging / "frozen_manifest.json").write_text(json.dumps(frozen, indent=2) + "\n")
        (staging / "example.py").write_bytes((HERE / "example.py").read_bytes())
        staging.rename(output)
    print(f"Prepared {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Clone of KempnerInstitute/DVC")
    parser.add_argument("output", type=Path, help="New destination")
    args = parser.parse_args()
    prepare(args.checkout, args.output)
