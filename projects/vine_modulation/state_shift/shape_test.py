"""A conditional shape reversal with all pair distributions matched across the sign change."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from dvc_package.modulation import cvine, trajectory as tr
from reward_fit import path, CUTS
from binary import write

SHAPES=("linear","quadratic")
CASES=("pairs","persistent","reversal")

def lower(difference):
    # Independent observations, equal-weight fixed windows.
    return float(difference.mean()-1.96*np.sqrt((difference.var(axis=1,ddof=1)/difference.shape[1]).sum())/len(difference))

def qprob(theta,edge):
    eta=np.einsum("tnk,tk->tn",edge.design,theta)
    rho=np.tanh(np.clip(eta,-cvine.ETA_MAX,cvine.ETA_MAX))
    return .25+np.arcsin(rho)/(2*np.pi)

def edges(samples):
    low=cvine.fit(samples[0],order=[0,1,2],states=["ind","gaussian","frank","clayton","gumbel","clayton180","gumbel180"],
                  max_order=2,max_depth=1)
    out={}
    for shape in SHAPES:
        es=[]
        for s in samples:
            x,y,f=tr.edge_inputs(low,s,1,0,[(shape,(0,))])
            es.append(tr.edge_data(x,y,f,centre=True if not es else es[0].means))
        out[shape]=es
    return out

def vine(es):
    paths={k:[path(es[k][0],cut) for cut in [None,0,*CUTS]] for k in SHAPES}
    def choose(indices):
        return max(((k,i) for k in SHAPES for i in indices),key=lambda a:tr.score(paths[a[0]][a[1]],es[a[0]][1]))
    nul=(SHAPES[0],0); persistent=choose([0,1]); dynamic=choose(range(2,7))
    def ll(which,role):
        k,j=which;return tr.log_density(paths[k][j],es[k][role])
    ok=(ll(dynamic,1)-ll(persistent,1)).mean()>0 and min(lower(ll(dynamic,2)-ll(v,2)) for v in [nul,persistent])>0
    def probs(which):
        k,j=which;return qprob(paths[k][j],es[k][2])
    return dict(cut=CUTS[dynamic[1]-2],shape=dynamic[0],supported=bool(ok),
                log_gain=float((ll(dynamic,2)-ll(persistent,2)).mean())),probs(dynamic),probs(persistent)

def moments(es,shapes):
    best=None
    for shape in shapes:
        scores=[e.xy*e.f[:,:,0] for e in es[shape]]
        train,val,test=scores
        mean=train.mean()
        var=max(train.var(),1.e-9)
        p=mean if ((val-mean)**2).mean()<(val**2).mean() else 0.
        for cut in CUTS:
            step=np.where(np.arange(8)[:,None]<cut,train[:cut].mean(),train[cut:].mean())
            gain=((val-p)**2-(val-step)**2).mean()/var
            if best is None or gain>best[0]:
                test_gain=(test-p)**2-(test-step)**2
                test0=test**2-(test-step)**2
                best=(gain,cut,shape,min(lower(test_gain),lower(test0)))
    gain,cut,shape,low=best
    return dict(cut=cut,supported=bool(gain>0 and low>0),shape=shape)

def event_regression(es):
    best=None
    for shape in SHAPES:
        train,val,test=es[shape]
        fs=[e.f[:,:,0] for e in (train,val,test)]
        events=[((e.x>0)&(e.y>0)).astype(float) for e in (train,val,test)]
        means=events[0].mean(axis=1,keepdims=True)
        responses=events[0]-means
        # Each window has its own fitted intercept. Ridge stabilizes each modulation coefficient.
        for cut in CUTS:
            coefficients=np.zeros((8,1))
            for s in [slice(0,cut),slice(cut,None)]:
                f=fs[0][s]
                coefficients[s]=np.sum(f*responses[s])/(np.sum(f*f)+1.)
            pred=np.clip(means+coefficients*fs[1],.001,.999)
            loss=((events[1]-pred)**2).mean()
            if best is None or loss<best[0]:
                best=(loss,np.clip(means+coefficients*fs[2],.001,.999))
    return best[1]

def replicate(args):
    n,case,rep=args;seed=6109301+10000*n+rep
    rng=np.random.default_rng(seed)
    cut=int(rng.choice(list(CUTS)))
    samples=[]
    for role in range(3):
        group=[]
        for t in range(8):
            z,x,noise=rng.normal(size=(3,n))
            even=4*ndtr(abs(z))-3
            g=0. if case=="pairs" else (.9 if case=="persistent" or t>=cut else -.9)
            rho=np.tanh(.25*np.sin(np.pi*t/4)+g*even)
            y=rho*x+np.sqrt(1-rho*rho)*noise
            group.append(ndtr(np.column_stack((z,x,y))))
        samples.append(group)
    es=edges(samples)
    v,prob,stable=vine(es)
    simple=moments(es,["linear"]);aware=moments(es,SHAPES)
    pred=event_regression(es)
    edge=es["linear"][2]
    events=(edge.x>0)&(edge.y>0)
    brier=(events-prob)**2
    return dict(n=n,case=case,rep=rep,seed=seed,cut=cut,vine=v,linear=simple,aware=aware,
                brier_gain_p=float(np.mean((events-stable)**2-brier)),
                brier_gain_regression=float(np.mean((events-pred)**2-brier)))

if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__);p.add_argument("output",type=Path)
    p.add_argument("--shard",type=int,default=0);p.add_argument("--shards",type=int,default=1);p.add_argument("--workers",type=int,default=1)
    a=p.parse_args();tasks=[(n,c,r) for n in (100,300) for r in range(40) for c in CASES]
    with ProcessPoolExecutor(a.workers) as pool:
        out=list(pool.map(replicate,tasks[a.shard::a.shards]))
    write(a.output,out)
