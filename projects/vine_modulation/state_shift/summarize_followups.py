"""Summarize locked follow-ups on common simulations, with uncertainty across seeds."""
import argparse
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from summarize import read, rate, bootstrap
from binary import write

def summarize(data,out):
    moment=read(data/"moment.json")
    shapes=sum([read(path) for path in sorted(data.glob("shape_*.json"))],[])
    unique={(row["case"],row["n"],row["rep"]) for row in shapes}
    assert len(unique)==len(shapes)==240 and len(moment["sim"])==80 and len(moment["actual"])==22
    result=dict(moment=moment["comparisons"],shape={},moment_recordings={})
    labels=read(data/"reward_labels.json")
    for cls in ("switch","stable"):
        rows=[d for d in labels if d["label"]==cls]
        cases=[moment["actual"][row["name"]] for row in rows]
        result["moment_recordings"][cls]=dict(total=len(rows),supported=sum(row["supported"] for row in cases),
                                               selected_lap=[row["lap"] for row in cases],mouse=[row["mouse"] for row in rows])
        if cls=="switch":
            result["moment_recordings"][cls]["correct"]=sum(f["lap"]==l["actual_lap"] for l,f in zip(rows,cases))
    for n in (100,300):
        result["shape"][str(n)]={}
        for case in ("pairs","persistent","reversal"):
            r=[row for row in shapes if row["n"]==n and row["case"]==case]
            assert len(r)==40 and {row["rep"] for row in r}==set(range(40))
            item={}
            for model in ("vine","linear","aware"):
                item[model]=dict(supported=rate(sum(v[model]["supported"] for v in r),len(r)),
                                 exact=rate(sum(v[model]["supported"] and v[model]["cut"]==v["cut"] for v in r),len(r)))
            for metric in ("brier_gain_p","brier_gain_regression"):
                item[metric]=bootstrap([v[metric] for v in r])
            item["loggain"]=bootstrap([v["vine"]["log_gain"] for v in r])
            result["shape"][str(n)][case]=item
    write(out,result)

if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__);p.add_argument("results",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();summarize(a.results,a.out)
