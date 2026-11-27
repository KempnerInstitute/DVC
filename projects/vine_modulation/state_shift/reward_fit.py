"""Reward-blind analysis of continuous CA1 fluorescence. Input files contain no reward variables."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from dvc_package.modulation import cvine, trajectory as tr

WINDOWS=8
CUTS=range(2,7)


def spatial_samples(data):
    pos,speed,trial=[np.asarray(data[k]).ravel() for k in ("position","speed","trial")]
    f=np.asarray(data["fluor"])
    if not (len(pos)==len(speed)==len(trial)==len(f)):
        raise ValueError("Frame alignment")
    posbin=np.floor(np.nan_to_num(pos,nan=-500.)/22.5).astype(int)
    usable=(posbin>=0)&(posbin<20)&(speed>2)&np.isfinite(trial)&(trial>=0)
    lapids=np.unique(trial[usable].astype(int))
    rows=[];laps=[]
    for lap in lapids:
        ix=np.flatnonzero(usable&(trial==lap))
        bins=np.unique(posbin[ix])
        if len(bins)<10 or bins.min()>2 or bins.max()<17:
            continue
        ordinal=len(laps)
        laps.append(int(lap))
        for loc in bins:
            frames=ix[posbin[ix]==loc]
            rows.append((ordinal,loc,float(speed[frames].mean()),f[frames].mean(axis=0)))
    if len(laps)<32:
        return None,laps
    lap,position,s,y=zip(*rows)
    window=np.zeros(len(laps),int)
    role=np.zeros(len(laps),int)
    for t,ix in enumerate(np.array_split(np.arange(len(laps)),WINDOWS)):
        window[ix]=t
        role[ix]=np.array([0,1,0,2])[(np.arange(len(ix))+t)%4]
    lap=np.array(lap)
    return (lap,np.array(position),np.array(s),np.array(y),window[lap],role[lap]),laps


def residual_ranks(samples):
    lap,position,speed,y,window,role=samples
    train=role==0
    good=np.isfinite(y).all(axis=0)&(y[train].std(axis=0)>1.e-8)
    y=y[:,good]
    if y.shape[1]<12:
        return None,good
    s=np.clip((speed-speed[train].mean())/max(speed[train].std(),.05),-4,4)
    # Smooth triangular position basis spanning the entire track, with linear and quadratic speed terms.
    knots=np.arange(0,21,2)
    field=np.maximum(0.,1-np.abs(position[:,None]-knots[None,:])/2.)
    x=np.column_stack((field,s,s*s))
    identity=np.eye(x.shape[1])
    global_b=np.linalg.solve(x[train].T@x[train]+identity,x[train].T@y[train])
    u=np.zeros_like(y,dtype=float)
    for t in range(WINDOWS):
        ix=window==t
        fit=ix&train
        b=np.linalg.solve(x[fit].T@x[fit]+3*identity,x[fit].T@y[fit]+3*global_b)
        res=y[ix]-x[ix]@b
        ref=np.sort(res[role[ix]==0],axis=0)
        for cell in range(y.shape[1]):
            left=np.searchsorted(ref[:,cell],res[:,cell],side="left")
            right=np.searchsorted(ref[:,cell],res[:,cell],side="right")
            u[ix,cell]=(.5*(left+right)+.5)/(len(ref)+1.)
    return u,good


def screen(u,window,role):
    d=u.shape[1]
    triples=np.array(list(combinations(range(d),3)),int)
    pairs=np.array(list(combinations(range(d),2)),int)
    paircode=np.zeros((d,d),int)
    paircode[pairs[:,0],pairs[:,1]]=np.arange(len(pairs))
    a,b,c=triples.T
    moments=[];counts=[]
    for t in range(WINDOWS):
        z=ndtri(u[(window==t)&(role==0)])
        z=z-z.mean(axis=0)
        pair_products=z[:,pairs[:,0]]*z[:,pairs[:,1]]
        moment=pair_products.T@z/len(z)
        moments.append(moment[paircode[a,b],c]);counts.append(len(z))
    scores=[]
    for cut in CUTS:
        n1,n2=sum(counts[:cut]),sum(counts[cut:])
        left=np.average(moments[:cut],axis=0,weights=counts[:cut])
        right=np.average(moments[cut:],axis=0,weights=counts[cut:])
        scores.append(abs(right-left)*np.sqrt(n1*n2/(n1+n2)))
    return triples[np.argsort(-np.max(scores,axis=0),kind="stable")[:8]]


def edge_sets(u, window, role, trio):
    windows=[[u[(window==t)&(role==r)][:,trio] for t in range(WINDOWS)] for r in range(3)]
    low=cvine.fit(windows[0],order=[0,1,2],states=["ind","gaussian","frank","clayton","gumbel","clayton180","gumbel180"],
                  max_order=2,max_depth=1)
    edges=[]
    for role_data in windows:
        a,b,z=tr.edge_inputs(low,role_data,1,0,[("linear",(0,))])
        edges.append(tr.edge_data(a,b,z,centre=True if not edges else edges[0].means))
    return edges


def path(edge,cut):
    pen=tr.penalty(1,smooth=(2.,np.inf),jump=0.,order=1,ridge=.005)
    pieces=np.zeros((edge.steps,2),int)
    on=np.ones_like(pieces,dtype=bool)
    if cut is None:
        on[:,1]=False
    elif cut>0:
        pieces[cut:,1]=1
    start=tr.Trajectory(np.zeros(pieces.shape),pieces,on,0.,0.,pen,edge.means,0)
    return tr.fit(edge,pen,search=False,start=start).theta


def active_scores(theta,edge):
    return tr.log_density(theta,edge)[edge.w>0]


def session(data):
    samples,laps=spatial_samples(data)
    if samples is None:
        return dict(status="ineligible",reason="fewer than 32 eligible laps",laps=laps)
    lap,_,_,_,window,role=samples
    u,good=residual_ranks(samples)
    if u is None:
        return dict(status="ineligible",reason="fewer than 12 variable, finite cell traces",laps=laps)
    ids=data["cell_ids"][good]
    subsets=screen(u,window,role)
    best=None
    for trio in subsets:
        for root in trio:
            order=[root]+[v for v in trio if v!=root]
            train,val,test=edge_sets(u,window,role,order)
            none,stable=path(train,None),path(train,0)
            baseline=max(tr.score(none,val),tr.score(stable,val))
            fits=[path(train,cut) for cut in CUTS]
            gains=[float(tr.score(theta,val)-baseline) for theta in fits]
            idx=int(np.argmax(gains))
            if best is None or gains[idx]>best[0]:
                best=(gains[idx],order,CUTS[idx],gains,none,stable,fits[idx],test)
    gain,order,cut,profile,none,stable,changed,test=best
    testc=active_scores(changed,test)
    delta0=testc-active_scores(none,test)
    delta_p=testc-active_scores(stable,test)
    lap_test=lap[role==2]
    assert len(lap_test)==len(delta0)
    per_lap=[dict(lap=int(laps[ll]),samples=int((lap_test==ll).sum()),
                  gain_add=float(delta0[lap_test==ll].mean()),gain_p=float(delta_p[lap_test==ll].mean()))
             for ll in np.unique(lap_test)]
    first=int(np.flatnonzero(window==cut)[0])
    return dict(status="fit",cells=ids[order].astype(int).tolist(),n_cells=len(ids),
                scanned_subsets=len(list(combinations(range(len(ids)),3))),retained_subsets=len(subsets),
                laps=laps,boundary=int(cut),ordinal=int(lap[first]),lap_boundary=int(laps[lap[first]]),
                allowed_ordinals=[int(lap[np.flatnonzero(window==k)[0]]) for k in CUTS],
                validation_profile=profile,slope=changed[:,1].tolist(),persistent_slope=float(stable[0,1]),
                validation_gain=gain,gain_add=float(np.mean([v["gain_add"] for v in per_lap])),
                gain_p=float(np.mean([v["gain_p"] for v in per_lap])),per_lap=per_lap)


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("input",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    with np.load(a.input,allow_pickle=False) as dataset:
        if set(dataset.files)!={"position","speed","trial","fluor","cell_ids"}:
            raise ValueError("Unexpected field in blind input")
        result=session(dataset)
    result["recording"]=a.input.stem
    a.output.parent.mkdir(parents=True,exist_ok=True)
    temp=a.output.with_suffix(".tmp");temp.write_text(json.dumps(result,allow_nan=False)+"\n");temp.replace(a.output)
    print(a.input.stem,result["status"],flush=True)


if __name__=="__main__":
    main()
