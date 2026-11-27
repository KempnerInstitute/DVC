"""Download one published day archive in resumable pieces; verify its Figshare MD5."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil

from fetch_reward import fetch_piece, get
from session_archive import FILES


def main(day, folder):
    fid, size=FILES[day]
    meta=next(f for f in get("https://api.figshare.com/v2/articles/27098065")["files"] if f["id"]==fid)
    assert size==meta["size"]
    expected=meta["supplied_md5"] or meta["computed_md5"]
    destination=folder/f"day{day}.pickle"
    receipt=folder/f"day{day}.md5"
    if destination.is_file() and receipt.is_file() and receipt.read_text().strip()==expected and destination.stat().st_size==size:
        return
    folder.mkdir(parents=True,exist_ok=True)
    chunks=folder/f"pieces-{day}"
    chunks.mkdir(exist_ok=True)
    stride=32<<20
    spans=[(lo,min(lo+stride,size)) for lo in range(0,size,stride)]
    def one(span):
        return fetch_piece(meta["downloadUrl"] if "downloadUrl" in meta else meta["download_url"],size,*span,chunks/str(span[0]))
    with ThreadPoolExecutor(20) as pool:
        files=list(pool.map(one,spans))
    temp=destination.with_suffix(".partial")
    md5=hashlib.md5()
    with temp.open("wb") as out:
        for src in files:
            with src.open("rb") as stream:
                for data in iter(lambda:stream.read(4<<20),b""):
                    out.write(data)
                    md5.update(data)
    if md5.hexdigest()!=expected:
        raise ValueError("Figshare checksum mismatch")
    temp.replace(destination)
    receipt.write_text(expected+"\n")
    for f in files:
        f.unlink()
    chunks.rmdir()
    print("Verified",day,destination.stat().st_size,expected,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("day",type=int,choices=[5,6]);p.add_argument("folder",type=Path)
    a=p.parse_args();main(a.day,a.folder)
