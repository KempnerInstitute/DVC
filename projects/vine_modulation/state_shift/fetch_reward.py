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


def file_sha(path):
    with path.open("rb") as src:
        digest = hashlib.sha256()
        for part in iter(lambda: src.read(4 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def fetch_piece(url, total, lo, hi, path):
    if path.exists() and path.stat().st_size == hi-lo:
        return path
    partial = path.with_suffix(".pending")
    for attempt in range(4):
        try:
            with requests.get(url, headers={"Range":f"bytes={lo}-{hi-1}"}, stream=True, timeout=(30,100)) as r:
                r.raise_for_status()
                if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {lo}-{hi-1}/{total}":
                    raise ValueError("Server did not return requested byte range")
                with partial.open("wb") as out:
                    for data in r.iter_content(1 << 20):
                        out.write(data)
            if partial.stat().st_size != hi-lo:
                raise ValueError("Truncated range")
            partial.replace(path)
            return path
        except (OSError, ValueError, requests.RequestException):
            if attempt==3:
                raise
            time.sleep(2**attempt)


def download(entry, folder):
    name = entry["path"].split("/")[-1]
    dest = folder / name
    temp = dest.with_suffix(".part")
    meta = get(f"{BASE}/assets/{entry['asset_id']}/")
    expected = meta["digest"]["dandi:sha2-256"]
    total = entry["size"]
    record=dict(path=name,size=total,sha256=expected,asset=entry["asset_id"])
    if dest.exists() and dest.stat().st_size==total and file_sha(dest)==expected:
        return record
    start=temp.stat().st_size if temp.exists() else 0
    pieces=dest.with_suffix(".pieces")
    pieces.mkdir(exist_ok=True)
    spans=[(lo,min(total,lo+(24 << 20))) for lo in range(start,total,24 << 20)]
    with ThreadPoolExecutor(6) as pool:
        paths=list(pool.map(lambda span: fetch_piece(meta["contentUrl"][-1],total,*span,pieces/str(span[0])),spans))
    with temp.open("ab") as out:
        for path in paths:
            with path.open("rb") as src:
                for data in iter(lambda:src.read(2 << 20),b""):
                    out.write(data)
    if temp.stat().st_size!=total or file_sha(temp)!=expected:
        raise ValueError(f"Unverified asset {name}")
    os.replace(temp,dest)
    for path in pieces.iterdir():
        path.unlink()
    pieces.rmdir()
    print("verified",name,flush=True)
    return record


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
