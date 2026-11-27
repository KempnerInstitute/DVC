"""One unknown step in a binary vine edge on Lynn's recorded CA1 inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import expit, logit
from scipy.stats import norm

from dvc_package.modulation import binary_pooled, binary_tables

WINDOWS = 8
CUTS = np.arange(2, 7)
ETA = np.array([-4., -3., -2., -1.5, -1., -0.5, 0., 0.5, 1., 1.5, 2., 3., 4.])
ZERO = int(np.flatnonzero(ETA == 0)[0])
TEMPLATES = (0, 5, 10, 15)
CONDITIONS = ("additive", "persistent", "step1.5", "step3")
CACHE = {}


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False) + "\n")
    temp.replace(path)


def split(length):
    window = np.empty(length, int)
    role = np.full(length, -1, int)
    chunk = np.empty(length, int)
    for t, indices in enumerate(np.array_split(np.arange(length), WINDOWS)):
        for c, ix in enumerate(np.array_split(indices, 24)):
            window[ix] = t
            chunk[ix] = 24*t + c
            role[ix[16:-16]] = (0, 1, 0, 2)[c % 4]
    role[0] = -1
    return window, role, chunk


class Recording:
    def __init__(self, path):
        self.x = loadmat(path, variable_names=["X"])["X"].astype(np.int32).tocsr()
        self.x.eliminate_zeros()
        assert not len(self.x.data) or np.all(self.x.data == 1)
        self.window, self.role, self.chunk = split(self.x.shape[1])
        self.train = self.role == 0
        self.rate = (self.x @ self.train.astype(int)) / self.train.sum()
        self.pop = np.asarray(self.x.sum(axis=0)).ravel()
        eligible = np.flatnonzero((self.rate > .03) & (self.rate < .12))
        self.targets = eligible[np.lexsort((eligible, -self.rate[eligible]))][:16]
        assert len(self.targets) == 16

    def observed(self, target):
        return self.x.getrow(target).toarray().ravel()

    def inputs(self, y, target):
        centers = (self.x @ (self.train * y)) / self.train.sum() - self.rate * y[self.train].mean()
        valid = np.flatnonzero((centers > 0) & (np.arange(len(centers)) != target))
        parents = valid[np.lexsort((valid, -centers[valid]))][:16]
        if len(parents) != 16:
            raise ValueError("Insufficient training inputs")
        return parents, self.x[parents].toarray().T


def logistic(x, y, center, penalty):
    b = center.copy()
    for _ in range(35):
        lin = x @ b
        p = expit(lin)
        grad = x.T @ (p-y) + penalty * (b-center)
        if np.max(np.abs(grad)) < 1.e-5:
            break
        h = x.T @ ((p * (1 - p))[:, None] * x)
        h.flat[::len(b)+1] += penalty
        step = np.linalg.solve(h, grad)
        old = np.logaddexp(0, (1-2*y)*lin).sum() + .5*np.dot(penalty, (b-center)**2)
        for j in range(18):
            trial = b - step * 2.**(-j)
            value = np.logaddexp(0, (1-2*y)*(x@trial)).sum() + .5*np.dot(penalty, (trial-center)**2)
            if value <= old + 1.e-10:
                b = trial
                break
        else:
            if np.max(np.abs(grad)) > 1.e-3:
                raise RuntimeError("Additive forecast failed to converge")
            break
    if np.max(np.abs(x.T@(expit(x@b)-y)+penalty*(b-center))) > .002:
        raise RuntimeError("Unresolved additive gradient")
    return b


def baseline(rec, target, y):
    ids, a = rec.inputs(y, target)
    pop = rec.pop - rec.observed(target) - a.sum(axis=1)
    pm, ps = pop[rec.train].mean(), pop[rec.train].std()
    pop = np.clip((pop-pm)/max(ps, 1.e-6), -5, 5)
    lag = np.r_[0, y[:-1]]
    x = np.column_stack((np.ones(len(y)), a, pop, lag))
    center = np.zeros(x.shape[1])
    center[0] = logit(np.clip(y[rec.train].mean(), .001, .999))
    global_b = logistic(x[rec.train], y[rec.train], center, np.full(len(center), 2.))
    forecast = np.empty(len(y))
    lag_weight = np.empty(len(y))
    for t in range(WINDOWS):
        where = rec.window == t
        train = where & rec.train
        penalty = np.full(len(center), 12.)
        penalty[0] = 3.
        beta = logistic(x[train], y[train], global_b, penalty)
        forecast[where] = x[where] @ beta
        lag_weight[where] = beta[-1]
    return ids, a, forecast, lag_weight, x @ global_b


def exact_screen(rec, y, a):
    candidates = []
    for i, j in combinations(range(6), 2):
        ab = a[:, i] + 2*a[:, j]
        index = rec.window * 8 + ab + 4*y
        counts = np.bincount(index[rec.train], minlength=8*WINDOWS).reshape(WINDOWS, 8)
        s, v, _ = binary_pooled.scan_rows(counts[None])
        z = np.divide(abs(s[CUTS-1]), np.sqrt(v[CUTS-1]), out=np.zeros(len(CUTS)), where=v[CUTS-1]>1.e-10)
        smooth = counts + .5
        w = 1/(1/smooth).sum(axis=1)
        steady = abs(np.sum(w*(np.log(smooth) @ binary_tables.PARITY)))/np.sqrt(w.sum())
        cut = int(CUTS[z.argmax()])
        candidates.append((i, j, cut, float(z.max()), float(steady), counts))
    ranked = sorted(candidates, key=lambda c: -c[3])[:4]
    stable = max(candidates, key=lambda c: c[4])
    if not any(c[:2] == stable[:2] for c in ranked):
        ranked.append(stable)
    return ranked


def adjustments(counts):
    base = (counts+.5)/(counts.sum(axis=1,keepdims=True)+4.)
    probs = binary_tables.at_eta(np.broadcast_to(base[:, None], (len(base),len(ETA),8)),
                                 np.broadcast_to(ETA, (len(base),len(ETA))))
    odds = np.log(probs[:, :, 4:]/probs[:, :, :4])
    return odds - odds[:, ZERO:ZERO+1, :]


def fit_pair(rec, y, a, lin, cand, ids):
    i,j,cut,_,_,counts = cand
    delta = adjustments(counts)
    ab = a[:,i]+2*a[:,j]
    code = rec.window*4 + ab
    lookup = delta.transpose(0,2,1).reshape(-1,len(ETA))
    scores = np.zeros((WINDOWS,len(ETA)))
    for t in range(WINDOWS):
        ix = (rec.window==t) & rec.train
        pred = lin[ix,None] + lookup[code[ix]]
        scores[t] = -np.logaddexp(0., (1-2*y[ix,None])*pred).sum(axis=0)
    prior = .5*(ETA/2.5)**2
    k0 = int((scores.sum(axis=0)-prior).argmax())
    k1 = int((scores[:cut].sum(axis=0)-prior).argmax())
    k2 = int((scores[cut:].sum(axis=0)-prior).argmax())
    out = {}
    base_ll = -np.logaddexp(0.,(1-2*y)*lin)
    for name,idx in (("p",k0),("c",np.where(rec.window<cut,k1,k2))):
        pred = lin + lookup[code,idx]
        out[name] = -np.logaddexp(0.,(1-2*y)*pred)-base_ll
    q = counts[:,:4]+counts[:,4:]+1.
    overall = q.sum(axis=0)/q.sum()
    q = q/q.sum(axis=1,keepdims=True)
    out.update(pair=sorted([int(ids[i]),int(ids[j])]), cut=cut, eta=[float(ETA[k]) for k in (k0,k1,k2)],
               weights=np.minimum(5.,overall[ab]/q[rec.window,ab]))
    return out


def cluster_scores(rec, value, weights=None):
    ix = rec.role==2
    weights = np.ones(ix.sum()) if weights is None else weights[ix]
    k = rec.chunk[ix]
    sizes=np.bincount(k,weights=weights,minlength=192)
    totals=np.bincount(k,weights=weights*value[ix],minlength=192)
    keep=sizes>0
    assert keep.sum()==48
    return totals[keep]/sizes[keep]*1000/np.log(2)


def estimate(blocks):
    v=np.asarray(blocks).reshape(WINDOWS,-1)
    mean=float(v.mean())
    se=float(np.sqrt(np.sum(v.var(axis=1,ddof=1)/v.shape[1]))/WINDOWS)
    p=float(norm.sf(mean/se)) if se>1.e-12 else (0. if mean>0 else 1.)
    return dict(mean=mean,se=se,lo=mean-1.96*se,hi=mean+1.96*se,p=p)


def fit(rec,target,y, base=None):
    ids,a,lin,_,static = baseline(rec,target,y) if base is None else base
    ranked = exact_screen(rec,y,a)
    rows = [fit_pair(rec,y,a,lin,c,ids) for c in ranked]
    val=rec.role==1
    stable=max(rows, key=lambda r:r["p"][val].sum())
    dynamic=max(rows, key=lambda r:r["c"][val].sum())
    # A persistent family includes the additive forecast. Choose its pair (or zero) on validation.
    best_p = stable["p"] if stable["p"][val].sum()>0 else np.zeros(len(y))
    cg=dynamic["c"]
    val_ok=bool(cg[val].sum()>max(0., best_p[val].sum()))
    block=cluster_scores(rec,cg)
    gain=cluster_scores(rec,cg-best_p)
    a_est,p_est=estimate(block),estimate(gain)
    weight_blocks=cluster_scores(rec,cg-best_p,dynamic["weights"])
    ans=dict(target=int(target),parents=ids.tolist(),pair=dynamic["pair"],persistent_pair=stable["pair"],boundary=dynamic["cut"],
             eta=dynamic["eta"],validation_support=val_ok,against_additive=a_est,against_persistent=p_est,standardized=estimate(weight_blocks),
             positive=bool(val_ok and min(p_est["lo"],a_est["lo"])>0),blocks_additive=block.tolist(),blocks_persistent=gain.tolist(),
             weighted_blocks=weight_blocks.tolist(),blocks_static_to_dynamic=cluster_scores(rec,-np.logaddexp(0.,(1-2*y)*lin)+np.logaddexp(0.,(1-2*y)*static)).tolist(),
             screened=[sorted([int(ids[c[0]]),int(ids[c[1]])]) for c in ranked])
    return ans


def generate(base, rec, pair, theta, seed):
    ids,a,lin,lagcoef,_=base
    prev=np.r_[0,rec.observed(CACHE["target"])[:-1]]
    z=lin-lagcoef*prev+theta[rec.window]*a[:,pair[0]]*a[:,pair[1]]
    p0,p1=expit(z),expit(z+lagcoef)
    u=np.random.default_rng(seed).random(len(z))
    if (p1>=p0).all():
        fix=(u<p0)|(u>=p1)
        last=np.maximum.accumulate(np.where(fix,np.arange(len(z)),-1))
        return ((u<p0)[np.maximum(last,0)] & (last>=0)).astype(np.int32)
    y=np.zeros(len(z),np.int32)
    previous=0
    for i in range(len(y)):
        previous=int(u[i] < (p1[i] if previous else p0[i]))
        y[i]=previous
    return y


def run(task):
    mode, index, kind, rep = task
    rec=CACHE["rec"]
    target=int(rec.targets[index])
    if CACHE.get("target")!=target:
        CACHE["target"]=target
        CACHE["base"]=baseline(rec,target,rec.observed(target))
    base=CACHE["base"]
    if mode=="real":
        return fit(rec,target,rec.observed(target),base)
    ids,a,_,_,_=base
    def support(pair):
        code=4*rec.window+a[:,pair[0]]+2*a[:,pair[1]]
        return np.bincount(code[rec.train],minlength=32).min()
    pair=max(combinations(range(6),2),key=support)
    planted=sorted([int(ids[j]) for j in pair])
    # Use matched uniforms and boundaries across all four laws for each template and replicate.
    seed=702001 + index*1000 + rep
    cut=int(np.random.default_rng(seed+444444).choice(CUTS))
    theta=np.full(WINDOWS,0. if kind=="additive" else 1.)
    if kind.startswith("step"):
        theta[cut:]+=float(kind[4:])
    sim=generate(base,rec,pair,theta,seed)
    ans=fit(rec,target,sim)
    return dict(condition=kind,template=index,replicate=rep,seed=seed,plant=planted,cut=cut,chosen=ans["pair"],boundary=ans["boundary"],
                in_pool=all(k in ans["parents"][:6] for k in planted),screened=planted in ans["screened"],positive=ans["positive"],
                mean_add=ans["against_additive"]["mean"],mean_persist=ans["against_persistent"]["mean"],rate=float(sim.mean()))


def initialize(path):
    CACHE["rec"]=Recording(path)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("data");parser.add_argument("output",type=Path)
    parser.add_argument("mode",choices=("real","simulate"));parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1);parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    if args.mode=="real":
        tasks=[("real",i,"",0) for i in range(16)]
    else:
        tasks=[("simulate",i,c,j) for i in TEMPLATES for j in range(40) for c in CONDITIONS]
    tasks=tasks[args.shard::args.shards]
    with ProcessPoolExecutor(args.workers,initializer=initialize,initargs=(args.data,)) as pool:
        results=list(pool.map(run,tasks,chunksize=2))
    write(args.output,results)
    print(args.mode,args.shard,len(results),"completed",flush=True)


if __name__=="__main__":
    main()
