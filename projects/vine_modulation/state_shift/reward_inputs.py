"""Extract fluorescence and frame-aligned covariates from the same original session."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np

from session_archive import ANIMALS, Payload, archive

def numeric(f, node):
    _, shape, dtype, fortran, data = node.state
    dt = np.dtype(dtype.args[1][0]).newbyteorder(dtype.state[1])
    if dt.hasobject:
        raise TypeError("Only numeric arrays may be materialized")
    order = "F" if fortran else "C"
    if isinstance(data, Payload):
        if int(np.prod(shape)) * dt.itemsize != data.size:
            raise ValueError("Numeric payload size mismatch")
        return np.memmap(f.name, dtype=dt, mode="r", offset=data.start, shape=shape, order=order)
    return np.frombuffer(data, dtype=dt).reshape(shape, order=order)

def column(f, session, key):
    _, blocks, indices, _ = session["vr_data"].state["_mgr"].state
    for arr, ix in zip(blocks, indices):
        names = ix.args[1][1]["data"].state[-1]
        if key in names:
            return numeric(f, arr)[names.index(key)]
    raise KeyError(key)

def fingerprint(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def extract(day, original, nwb, out):
    f, animals = archive(day, original)
    out.mkdir(parents=True, exist_ok=True)
    result = []
    for animal in ANIMALS:
        session = animals[f"GCAMP{animal}"]["sess"].state
        raw = numeric(f, session["timeseries"]["F"])
        neuropil = numeric(f, session["timeseries"]["Fneu"])
        pos = column(f, session, "pos")
        trial = column(f, session, "trialnum")
        speed = numeric(f, session["timeseries"]["speed"]).ravel()
        assert raw.shape == neuropil.shape and raw.shape[1] == len(pos) == len(trial) == len(speed)
        planes = numeric(f, session["plane_per_cell"]).ravel()
        iscell = numeric(f, session["iscell"])
        valid = (iscell[:,0] > 0) if iscell.ndim == 2 else (iscell.ravel() > 0)
        if len(planes) == len(valid) and len(planes) != raw.shape[0]:
            planes = planes[valid]
        if len(planes) != raw.shape[0]:
            raise ValueError(f"Plane indexing {animal}: {len(planes)}, {valid.shape}, {raw.shape}")
        keep = planes == np.min(planes)
        if len(valid) == len(keep):
            keep &= valid
        elif int(valid.sum()) != len(keep):
            raise ValueError(f"Cell indexing {animal}: {valid.sum()}, {valid.shape}, {raw.shape}")
        eligible = np.flatnonzero(keep)
        ids = np.sort(np.random.default_rng(217019).choice(eligible, min(50,len(eligible)), replace=False))
        signal = (raw[ids] - .7*neuropil[ids]).T
        name = f"sub-m{animal}_ses-{day:02d}"
        dst = out / (name + ".npz")
        tmp = out / (name + ".tmp.npz")
        np.savez_compressed(tmp, position=pos, trial=trial, speed=speed, fluor=signal, cell_ids=ids)
        tmp.replace(dst)
        info = dict(recording=name, frames=len(pos), original_position_hash=fingerprint(pos), original_cells=raw.shape[0],
                    plane1_cells=len(eligible), cells=len(ids), day=day, mouse=animal)
        path = nwb / (name + "_behavior+ophys.nwb")
        with h5py.File(path) as h:
            paths = []
            h.visititems(lambda key,node: paths.append(key) if isinstance(node,h5py.Dataset) and key.endswith("/data") else None)
            pos_candidates = [key for key in paths if key.lower().endswith("/position/data")]
            if len(pos_candidates) != 1:
                raise ValueError(f"Expected a single NWB position series for {name}")
            raw_candidates = [key for key in paths if "fluorescence" in key.lower() and "neuropil" not in key.lower() and "dfover" not in key.lower()]
            info.update(nwb_positions={key:[h[key].shape[0],fingerprint(h[key][:])] for key in pos_candidates},
                        nwb_optical={key:list(h[key].shape) for key in raw_candidates})
        result.append(info)
        print(name, raw.shape, len(eligible), len(np.unique(trial[np.isfinite(trial)])), flush=True)
    f.close()
    (out/f"alignment_{day}.json").write_text(json.dumps(result,indent=1)+"\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("day",type=int)
    for arg in ("original","nwb","out"):
        ap.add_argument(arg,type=Path)
    a=ap.parse_args()
    extract(a.day,a.original,a.nwb,a.out)
