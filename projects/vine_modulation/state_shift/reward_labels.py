"""Read experimental reward boundaries only after verifying the entire forecast lock."""
import argparse
import json
from pathlib import Path
from hashlib import sha256

import h5py
import numpy as np
from reward_inputs import archive, numeric, column, fingerprint, ANIMALS

def labels(f, model):
    s=model["sess"].state
    trial=column(f,s,"trialnum")
    start=numeric(f,s["trial_start_inds"].args[1][1]["data"])
    end=numeric(f,s["teleport_inds"].args[1][1]["data"])
    zone=numeric(f,model["rzone"])[:,0]
    if not len(start)==len(end)==len(zone):
        raise ValueError("Scheduled trials and frame markers disagree")
    table={}
    for first,last,entry in zip(start,end,zone):
        unique,counts=np.unique(trial[int(first):int(last)+1],return_counts=True)
        lap=int(unique[counts.argmax()])
        if lap in table or counts.max()<=.8*counts.sum():
            raise ValueError("Ambiguous original lap ID")
        table[lap]=float(entry)
    return table

def find_step(zone):
    values=np.asarray(zone,float)
    if not np.isfinite(values).all():
        return "unresolved",None,None
    candidates=[]
    for cut in range(5,len(values)-4):
        left,right=values[:cut],values[cut:]
        v1,v2=np.median(left),np.median(right)
        if abs(v2-v1)<40 or min(np.mean(abs(left-v1)<=20),np.mean(abs(right-v2)<=20))<.8:
            continue
        candidates.append((float(abs(left-v1).sum()+abs(right-v2).sum()),cut))
    if candidates:
        _,cut=min(candidates)
        return "switch",cut,[float(np.median(values[:cut])),float(np.median(values[cut:]))]
    if np.mean(abs(values-np.median(values))<=20)>=.9:
        return "stable",None,[float(np.median(values))]
    return "unresolved",None,None

def run(src,nwb,forecasts,lock,out):
    sealed=json.loads(lock.read_text())["files"]
    assert len(sealed)==2*len(ANIMALS)
    for name,digest in sealed.items():
        if sha256((forecasts/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("Forecast differs from lock: "+name)
    result=[]
    for day in (5,6):
        f,data=archive(day,src/f"day{day}.pickle")
        for animal in ANIMALS:
            name=f"sub-m{animal}_ses-{day:02d}"
            pred=json.loads((forecasts/(name+".json")).read_text())
            m=data[f"GCAMP{animal}"]
            zone=labels(f,m)
            common=[v for v in pred["laps"] if v in zone]
            if common!=pred["laps"]:
                raise ValueError("Behavioral session does not cover all fit laps")
            cls,boundary,levels=find_step([zone[lap] for lap in common])
            # Cross-check zone entries against frame-level reward-zone pulses where available.
            session=m["sess"].state
            trace=column(f,session,"rzone");pos=column(f,session,"pos");trial=column(f,session,"trialnum")
            entries=[abs(float(pos[(trial==lap)&(trace>0)][0])-zone[lap]) for lap in common if np.any((trial==lap)&(trace>0))]
            nwpath=nwb/(name+"_behavior+ophys.nwb")
            with h5py.File(nwpath) as h:
                d=h["processing/behavior/BehavioralTimeSeries/position/data"]
                npos=fingerprint(d[:]); nposframes=d.shape[0]
            row=dict(mouse=animal,day=day,name=name,eligible=pred["status"]=="fit",usable_laps=len(common),label=cls,
                     levels=levels,true_ordinal=boundary,actual_lap=None if boundary is None else common[boundary],
                     logged_entries=len(entries),entry_median_error_cm=None if not entries else float(np.median(entries)),
                     nwb_pos_frames=nposframes,nwb_pos_sha=npos,original_pos_frames=len(pos),original_pos_sha=fingerprint(pos))
            if pred["status"]=="fit":
                row.update(selected_lap=pred["lap_boundary"],ordinal=pred["ordinal"],grid=pred["allowed_ordinals"],
                           gain_add=pred["gain_add"],gain_p=pred["gain_p"],val=pred["validation_gain"])
                if boundary is not None:
                    distance=abs(np.array(pred["allowed_ordinals"])-boundary)
                    profile=np.asarray(pred["validation_profile"])
                    nearest=distance==distance.min()
                    row.update(distance=abs(boundary-pred["ordinal"]),grid_floor=int(distance.min()),
                               rank=int(1+(profile>profile[nearest].max()).sum()))
            result.append(row)
        f.close()
    tmp=out.with_suffix(".tmp");tmp.write_text(json.dumps(result,allow_nan=False,indent=1)+"\n");tmp.replace(out)

if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    for arg in ("src","nwb","forecasts","lock","output"):
        parser.add_argument(arg,type=Path)
    a=parser.parse_args()
    run(a.src,a.nwb,a.forecasts,a.lock,a.output)
