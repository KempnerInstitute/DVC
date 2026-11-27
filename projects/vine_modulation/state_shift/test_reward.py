"""Regression checks for splitting laps, train-fitted margins, and temporal vine likelihood."""
import numpy as np
from scipy.special import ndtr
from reward_fit import CUTS, active_scores, edge_sets, path, residual_ranks, spatial_samples
from dvc_package.modulation import trajectory as tr

def test_blind_roles_and_margins():
    rng=np.random.default_rng(114)
    lap=np.repeat(np.arange(48),20)
    pos=np.tile(np.arange(20)*22.5+5,48)
    f=rng.normal(size=(len(pos),16))
    sample,ids=spatial_samples(dict(trial=lap,position=pos,speed=np.full(len(lap),12.),fluor=f))
    assert len(ids)==48
    laps,_,_,y,windows,roles=sample
    assert all(len(set(roles[laps==k]))==1 for k in ids)
    assert all(set(roles[windows==t])=={0,1,2} for t in range(8))
    u,_=residual_ranks(sample)
    y[roles==2]+=1e5
    altered,_=residual_ranks(sample)
    np.testing.assert_array_equal(u[roles!=2],altered[roles!=2])

def test_known_native_edge_step():
    rng=np.random.default_rng(331)
    window=np.repeat(np.arange(8),480)
    roles=np.tile(np.repeat([0,1,2],[240,120,120]),8)
    root,x,noise=rng.normal(size=(3,len(window)))
    rho=np.tanh(.85*np.where(window<4,-1.,1.)*root)
    u=ndtr(np.column_stack([root,x,rho*x+np.sqrt(1-rho**2)*noise]))
    train,val,test=edge_sets(u,window,roles,[0,1,2])
    fits=[path(train,k) for k in CUTS]
    best=int(np.argmax([tr.score(m,val) for m in fits]))
    assert CUTS[best]==4
    assert tr.score(fits[best],test)-tr.score(path(train,0),test)>.1
    assert len(active_scores(fits[best],test))==(roles==2).sum()
