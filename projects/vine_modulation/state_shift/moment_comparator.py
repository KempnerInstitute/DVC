"""Third-moment change detector using the vine search's training-only shortlist."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.stats import binomtest

from continuous_controls import population, CASES, write
from reward_fit import spatial_samples, residual_ranks, screen, CUTS

def moment(data):
    samples,laps=spatial_samples(data)
    if samples is None:
        return dict(status="ineligible")
    u,good=residual_ranks(samples)
    if u is None:
        return dict(status="ineligible")
    lap,_,_,_,window,role=samples
    train,val,test=(role==i for i in range(3))
    z=ndtri(u)
    for t in range(8):
        mask=window==t
        z[mask]-=z[mask&train].mean(axis=0)
    pool=screen(u,window,role)
    best=None
    for ix in pool:
        y=np.prod(z[:,ix],axis=1)
        mean=y[train].mean()
        var=max(y[train].var(),1.e-8)
        loss0=y*y
        lossp=(y-mean)**2
        for cut in CUTS:
            left=window<cut
            mu=np.where(left,y[train&left].mean(),y[train&~left].mean())
            lossc=(y-mu)**2
            improvement=(min(loss0[val].mean(),lossp[val].mean())-lossc[val].mean())/var
            if best is None or improvement>best[0]:
                best=(float(improvement),ix,cut,(lossp-lossc)/var,(loss0-lossc)/var)
    valid,ix,cut,delta,delta0=best
    def evidence(values):
        means=[values[test&(lap==j)].mean() for j in np.unique(lap[test])]
        return float(np.mean(means)),float(np.mean(means)-1.96*np.std(means,ddof=1)/np.sqrt(len(means)))
    avg,lower=evidence(delta);_,low0=evidence(delta0)
    ordinal=int(lap[window==cut][0])
    return dict(status="fit",subset=np.asarray(data["cell_ids"])[good][ix].astype(int).tolist(),cut=int(cut),
                ordinal=ordinal,lap=laps[ordinal],heldout_gain=avg,supported=bool(valid>0 and min(lower,low0)>0))

def simulation(args):
    case,rep=args
    data,cut=population(case,rep)
    out=moment(data)
    return dict(case=case,replicate=rep,true_cut=cut,result=out)

if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    for name in ("aligned","previous","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    actual={}
    for path in sorted(a.aligned.glob("*.npz")):
        with np.load(path,allow_pickle=False) as d:
            actual[path.stem]=moment(d)
    assert len(actual)==22
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(simulation,[(case,rep) for case in CASES for rep in range(20)]))
    vra={(r["case"],r["replicate"]):r for f in a.previous.glob("continuous_controls_*.json") for r in json.loads(f.read_text())}
    assert len(vra)==len(rows)==80
    comparisons={}
    for case in CASES:
        data=[x for x in rows if x["case"]==case]
        a1=[];a2=[];corr=[];exact=[];supported=[]
        for x in data:
            v=vra[(case,x["replicate"])];m=x["result"];assert x["true_cut"]==v["true_cut"]
            is_id=set(m["subset"])=={0,1,2}
            corr.append(is_id);exact.append(is_id and m["cut"]==v["true_cut"]);supported.append(m["supported"])
            a1.append(v["correct"] and v["boundary"]==v["true_cut"] and v["supported"])
            a2.append(exact[-1] and m["supported"])
        only_v=sum(v and not m for v,m in zip(a1,a2));only_m=sum(m and not v for v,m in zip(a1,a2))
        comparisons[case]=dict(total=len(data),identity=sum(corr),exact=sum(exact),any_supported=sum(supported),
                               supported_exact=sum(a2),vine_only=only_v,moment_only=only_m,
                               paired_p=1. if not only_v+only_m else binomtest(only_v,only_v+only_m).pvalue)
    write(a.out,dict(sim=rows,actual=actual,comparisons=comparisons))
