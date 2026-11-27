"""Post hoc diagnosis of binary change recovery on fresh, matched simulations.

The oracle knows the nuisance law and the input pair. The profiled estimator estimates
both. Neither has access to the planted boundary or coefficient.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import expit

import binary as b

PAIRS=list(combinations(range(6),2))

def profiles(rec,target,y,base):
    ids,a,lin,_,_=base
    other=rec.pop-rec.observed(target)-a.sum(axis=1)
    other=np.clip((other-other[rec.train].mean())/max(other[rec.train].std(),1.e-6),-5,5)
    x=np.column_stack((np.ones(len(y)),a,other,np.r_[0,y[:-1]]))
    feats=np.column_stack([a[:,i]*a[:,j] for i,j in PAIRS]).astype(float)
    prob=expit(lin)
    for t in range(b.WINDOWS):
        ix=rec.window==t
        train=ix&rec.train
        weight=(prob[train]*(1-prob[train]))[:,None]
        xt=x[train].T*weight.T
        # Training Fisher projection of each pair product onto the additive covariates.
        coef=np.linalg.solve(xt@x[train]+1.e-5*np.eye(x.shape[1]),xt@feats[train])
        feats[ix]-=x[ix]@coef
    return feats

def nominate(rec,y,lin,features):
    mu=expit(lin)
    scores=[];info=[]
    for t in range(b.WINDOWS):
        ix=rec.train&(rec.window==t)
        f=features[ix]
        scores.append((y[ix]-mu[ix])@f)
        info.append((mu[ix]*(1-mu[ix]))@(f*f))
    s=np.cumsum(scores,axis=0);v=np.cumsum(info,axis=0)
    contrast=[]
    for cut in b.CUTS:
        s1,v1=s[cut-1],v[cut-1]
        s2,v2=s[-1]-s1,v[-1]-v1
        contrast.append(np.abs(s1/np.maximum(v1,1.e-8)-s2/np.maximum(v2,1.e-8))/
                        np.sqrt(1/np.maximum(v1,1.e-8)+1/np.maximum(v2,1.e-8)))
    rank=np.argsort(-np.max(contrast,axis=0),kind="stable")[:4].tolist()
    best=int(np.argmax(abs(s[-1])/np.sqrt(np.maximum(v[-1],1.e-8))))
    if best not in rank:
        rank.append(best)
    return rank

def likelihood_rows(rec,y,lin,feature,ids):
    # The same signed grid and weak prior as the primary estimator.
    yy=y[rec.train];l=lin[rec.train];f=feature[rec.train]
    window=rec.window[rec.train]
    train_scores=[]
    # Holding a pair product at exactly zero gives no change in likelihood at any eta.
    for t in range(b.WINDOWS):
        ix=(window==t)&(f!=0)
        trial=l[ix,None]+f[ix,None]*b.ETA
        train_scores.append(-np.logaddexp(0,(1-2*yy[ix,None])*trial).sum(axis=0))
    prefix=np.vstack((np.zeros(len(b.ETA)),np.cumsum(train_scores,axis=0)))
    prior=.5*(b.ETA/2.5)**2
    k0=int(np.argmax(prefix[-1]-prior))
    best=None
    for cut in b.CUTS:
        left=prefix[cut]-prior;right=prefix[-1]-prefix[cut]-prior
        a,bb=int(np.argmax(left)),int(np.argmax(right))
        val=left[a]+right[bb]
        if best is None or val>best[0]:
            best=(val,int(cut),a,bb)
    _,cut,a,bb=best
    old=np.logaddexp(0,(1-2*y)*lin)
    def loggain(coef):
        return old-np.logaddexp(0,(1-2*y)*(lin+feature*coef))
    return dict(pair=ids,cut=cut,p=loggain(b.ETA[k0]),c=loggain(np.where(rec.window<cut,b.ETA[a],b.ETA[bb])))

def evaluate(rec,rows):
    val=rec.role==1
    persistent=max(rows,key=lambda r:r["p"][val].sum())["p"]
    if persistent[val].sum()<=0:
        persistent=np.zeros(len(val))
    chosen=max(rows,key=lambda r:r["c"][val].sum())
    dyn=chosen["c"]
    a=b.estimate(b.cluster_scores(rec,dyn))
    p=b.estimate(b.cluster_scores(rec,dyn-persistent))
    return dict(pair=chosen["pair"],boundary=chosen["cut"],positive=bool(dyn[val].sum()>persistent[val].sum() and
                min(a["lo"],p["lo"])>0), mean_add=a["mean"],mean_persist=p["mean"])

def task(args):
    index,kind,rep=args
    rec=b.CACHE["rec"]
    target=int(rec.targets[index])
    if b.CACHE.get("target")!=target:
        b.CACHE["target"]=target
        b.CACHE["base"]=b.baseline(rec,target,rec.observed(target))
    base=b.CACHE["base"]
    ids,a,lin,lag,_=base
    def support(pair):
        code=4*rec.window+a[:,pair[0]]+2*a[:,pair[1]]
        return np.bincount(code[rec.train],minlength=32).min()
    pair=max(PAIRS,key=support)
    actual=sorted([int(ids[i]) for i in pair])
    seed=2702001+index*1000+rep
    cut=int(np.random.default_rng(seed+444444).choice(b.CUTS))
    theta=np.full(b.WINDOWS,0. if kind=="additive" else 1.)
    if kind.startswith("step"):
        theta[cut:]+=float(kind[4:])
    sim=b.generate(base,rec,pair,theta,seed)
    nuisance=lin+lag*(np.r_[0,sim[:-1]]-np.r_[0,rec.observed(target)[:-1]])
    oracle=evaluate(rec,[likelihood_rows(rec,sim,nuisance,a[:,pair[0]]*a[:,pair[1]],actual)])
    learned=b.baseline(rec,target,sim)
    inputs,_,pred,_,_=learned
    features=profiles(rec,target,sim,learned)
    rank=nominate(rec,sim,pred,features)
    rows=[likelihood_rows(rec,sim,pred,features[:,i],sorted(int(inputs[j]) for j in PAIRS[i])) for i in rank]
    return dict(template=index,condition=kind,replicate=rep,seed=seed,cut=cut,plant=actual,
                in_pool=all(k in inputs[:6] for k in actual),oracle=oracle,profile=evaluate(rec,rows))

if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("data");parser.add_argument("output",type=Path)
    parser.add_argument("--shard",type=int,default=0);parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    tasks=[(i,c,j) for i in b.TEMPLATES for j in range(40) for c in b.CONDITIONS]
    with ProcessPoolExecutor(args.workers,initializer=b.initialize,initargs=(args.data,)) as pool:
        out=list(pool.map(task,tasks[args.shard::args.shards],chunksize=2))
    b.write(args.output,out)
    print("Finished",len(out),"matched comparisons",flush=True)
