"""Cache the cohort selected by protocol and verify each published SHA-256."""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = "https://api.dandiarchive.org/api"
VERSION = "0.250406.0045"


def get(url):
    response = requests.get(url, timeout=40)
    response.raise_for_status()
    return response.json()


def write_json(path, obj):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def download(entry, folder):
    name = entry["path"].split("/")[-1]
    dest = folder / name
    temp = dest.with_suffix(".part")
    meta = get(f"{BASE}/assets/{entry['asset_id']}/")
    expected = meta["digest"]["dandi:sha2-256"]
    if dest.exists() and dest.stat().st_size == entry["size"]:
        with dest.open("rb") as src:
            digest = hashlib.sha256()
            for part in iter(lambda: src.read(4 << 20), b""):
                digest.update(part)
            if digest.hexdigest() == expected:
                return dict(path=name, size=entry["size"], sha256=expected, asset=entry["asset_id"])
    for attempt in range(4):
        try:
            digest = hashlib.sha256()
            with requests.get(meta["contentUrl"][-1], stream=True, timeout=(30, 100)) as response:
                response.raise_for_status()
                with temp.open("wb") as dst:
                    for part in response.iter_content(4 << 20):
                        dst.write(part)
                        digest.update(part)
            if digest.hexdigest() != expected or temp.stat().st_size != entry["size"]:
                raise ValueError("SHA-256 or size mismatch")
            os.replace(temp, dest)
            print("verified", name, flush=True)
            return dict(path=name, size=entry["size"], sha256=expected, asset=entry["asset_id"])
        except (OSError, ValueError, requests.RequestException):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    url = f"{BASE}/dandisets/001361/versions/{VERSION}/assets/?page_size=100"
    assets = []
    while url:
        page = get(url)
        assets.extend(entry for entry in page["results"] if any(
            f"_ses-{day}_behavior+ophys.nwb" in entry["path"] for day in ("05", "06")))
        url = page["next"]
    assets.sort(key=lambda x: x["path"])
    with ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(lambda entry: download(entry, args.folder), assets))
    write_json(args.folder / "inventory.json", dict(version=VERSION, recordings=records))


if __name__ == "__main__":
    main()
