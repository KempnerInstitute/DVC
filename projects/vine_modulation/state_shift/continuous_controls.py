"""First-order tuning comparator and independent planted controls for the blind vine search."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from reward_fit import CUTS, session, spatial_samples

def place_fields(data):
    samples,laps=spatial_samples(data)
    if samples is None:
        return dict(status="ineligible",laps=laps)
    lap,pos,speed,y,window,role=samples
    train=role==0
    y=y[:,np.isfinite(y).all(axis=0)&(y[train].std(axis=0)>1.e-8)]
    if y.shape[1]<12:
        return dict(status="ineligible",laps=laps)
    scale=np.maximum(y[train].std(axis=0),1.e-6)
    y=(y-y[train].mean(axis=0))/scale
    v=np.clip((speed-speed[train].mean())/max(speed[train].std(),.05),-4.,4.)
    nuisance=np.column_stack((np.ones(len(v)),v,v*v))
    x=np.maximum(0.,1.-np.abs(pos[:,None]-np.arange(0,21,2)[None,:])/2.)
    # Remove the same per-window intercept and speed terms from tuning basis and fluorescence.
    for t in range(8):
        ix=window==t; fit=ix&train; n=nuisance[fit]
        transform=np.linalg.solve(n.T@n+np.diag([1e-8,.3,.3]),n.T)
        x[ix]-=nuisance[ix]@(transform@x[fit])
        y[ix]-=nuisance[ix]@(transform@y[fit])
    def error(cut):
        pred=np.zeros_like(y)
        for ix in ([np.ones(len(y),bool)] if cut==0 else [window<cut,window>=cut]):
            fit=ix&train
            xx=x[fit]
            beta=np.linalg.solve(xx.T@xx+2.*np.eye(x.shape[1]),xx.T@y[fit])
            pred[ix]=x[ix]@beta
        return (y-pred)**2
    old=error(0)
    var=np.maximum(old[train].mean(axis=0),.01)
    scores=[((old-error(k))/(2*var)).mean(axis=1) for k in CUTS]
    val_gains=[float(ll[role==1].mean()) for ll in scores]
    best=int(np.argmax(val_gains));cut=CUTS[best]
    test_laps=np.unique(lap[role==2])
    heldout=float(np.mean([scores[best][lap==i].mean() for i in test_laps]))
    ordinal=int(lap[window==cut][0])
    return dict(status="fit",gain=heldout,ordinal=ordinal,lap=laps[ordinal],n_laps=len(laps),
                validation=val_gains,cut=int(cut))

CASES=("pair_only","persistent","step035","step085")
def population(case,rep):
    rng=np.random.default_rng(419221+rep)
    n_laps,n_pos,n_cells=64,20,50
    seed=rng.normal(size=(n_laps,n_pos,n_cells))
    for j in range(1,n_pos):
        seed[:,j]=.4*seed[:,j-1]+np.sqrt(1-.4**2)*seed[:,j]
    cut=int(rng.integers(2,7))
    window=np.repeat(np.arange(8),8)[:,None]
    t=np.broadcast_to(window,(n_laps,n_pos))
    shifted=t>=cut
    # The two lower pair transforms are independent of the root, with a time-varying upper baseline.
    beta={"pair_only":0.,"persistent":.55,"step035":.35,"step085":.85}[case]
    beta=beta*(np.where(shifted,1.,-1.) if case.startswith("step") else 1.)
    rho=np.tanh(.28*np.sin(t*np.pi/4)+beta*seed[:,:,0])
    signal=seed.copy()
    signal[:,:,2]=rho*seed[:,:,1]+np.sqrt(1-rho*rho)*seed[:,:,2]
    # Additional moving Gaussian pairs are disjoint from the planted trio.
    for i in range(3,n_cells-1,2):
        r=.62*np.sin((t+i)*np.pi/4)
        signal[:,:,i+1]=r*seed[:,:,i]+np.sqrt(1-r*r)*seed[:,:,i+1]
    pos=(np.arange(n_pos)+.5)*22.5
    centers=rng.uniform(0,450,size=n_cells)
    field=.8*np.exp(-.5*((pos[:,None]-centers)/55.)**2)
    signal+=field[None,:,:]
    original=dict(trial=np.repeat(np.arange(n_laps),n_pos),position=np.tile(pos,n_laps),
                  speed=np.full(n_laps*n_pos,25.),cell_ids=np.arange(n_cells),
                  fluor=signal.reshape(-1,n_cells))
    return original,cut

def synthetic(args):
    case,rep=args
    original,cut=population(case,rep)
    fit=session(original)
    if fit["status"]!="fit":
        raise RuntimeError("Synthetic session ineligible")
    ga=[v["gain_add"] for v in fit["per_lap"]];gp=[v["gain_p"] for v in fit["per_lap"]]
    def lower(v):
        return np.mean(v)-1.96*np.std(v,ddof=1)/np.sqrt(len(v))
    return dict(case=case,replicate=rep,seed=419221+rep,true_cut=cut,boundary=fit["boundary"],
                selected=fit["cells"],correct=set(fit["cells"])=={0,1,2},gain_p=fit["gain_p"],gain_add=fit["gain_add"],
                supported=bool(fit["validation_gain"]>0 and min(lower(ga),lower(gp))>0))

def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,allow_nan=False)+"\n");tmp.replace(path)

if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("mode",choices=["fields","sim"]);parser.add_argument("directory",type=Path);parser.add_argument("output",type=Path)
    parser.add_argument("--shard",type=int,default=0);parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    if args.mode=="fields":
        out={}
        for path in sorted(args.directory.glob("*.npz")):
            with np.load(path,allow_pickle=False) as src:
                out[path.stem]=place_fields(src)
        if len(out)!=22:
            raise ValueError("Missing original sessions")
    else:
        tasks=[(c,j) for j in range(20) for c in CASES]
        with ProcessPoolExecutor(args.workers) as pool:
            out=list(pool.map(synthetic,tasks[args.shard::args.shards]))
    write(args.output,out)
