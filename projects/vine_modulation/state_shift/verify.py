"""Reproduce representative raw decisions and verify source and cohort identities."""
import argparse
import platform
from pathlib import Path
import numpy as np
import scipy
import h5py

import binary
import binary_profile
import continuous_controls
import reward_fit
import shape_test
from dvc_package.modulation import trajectory as tr
from summarize import read

def equal(a,b):
    if isinstance(a,dict):
        return set(a)==set(b) and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):
        return bool(np.isclose(a,b,atol=1.e-7,rtol=1.e-7))
    return a==b

def check(q,record):
    out=q/"output"
    binary.initialize(record)
    primary=binary.run(("simulate",0,"step3",0))
    saved=sum((read(p) for p in out.glob("binary_sim_*.json")),[])
    assert equal(primary,next(v for v in saved if (v["condition"],v["template"],v["replicate"])==("step3",0,0)))
    profile=binary_profile.task((0,"step3",0))
    diag=sum((read(p) for p in out.glob("profile_*.json")),[])
    assert equal(profile,next(v for v in diag if (v["condition"],v["template"],v["replicate"])==("step3",0,0)))
    ctr=continuous_controls.synthetic(("step085",0))
    saved=sum((read(p) for p in out.glob("continuous_controls_*.json")),[])
    assert equal(ctr,next(v for v in saved if (v["case"],v["replicate"])==("step085",0)))
    name="sub-m11_ses-05"
    with np.load(q/"aligned"/(name+".npz"),allow_pickle=False) as d:
        real=reward_fit.session(d)
    real["recording"]=name
    assert equal(real,read(out/"reward"/(name+".json")))
    shape=shape_test.replicate((100,"reversal",0))
    saved=sum((read(p) for p in out.glob("shape_*.json")),[])
    assert equal(shape,next(v for v in saved if (v["n"],v["case"],v["rep"])==(100,"reversal",0)))
    # Independent numeric quadrature for the event probability at three correlations.
    from scipy.integrate import quad
    from scipy.special import ndtr
    rho=np.array([-.65,0.,.65])
    feature=np.zeros((1,1))
    e=tr.edge_data([np.full(1,.5)]*3,[np.full(1,.5)]*3,[feature]*3)
    theta=np.column_stack((np.arctanh(rho),np.zeros(3)))
    want=np.array([quad(lambda x:np.exp(-.5*x*x)/np.sqrt(2*np.pi)*ndtr(v*x/np.sqrt(1-v*v)),0,np.inf)[0] for v in rho])
    np.testing.assert_allclose(shape_test.qprob(theta,e).ravel(),want,atol=1.e-9)
    return dict(binary_replay=True,profile_replay=True,planted_population_replay=True,blinded_session_replay=True,
                shape_replay=True,quadrant_integral=True,absolute_tolerance=1.e-7,
                python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,h5py=h5py.__version__,
                machine=platform.machine(),matrix_sha256="909bc6dde01529b84c99d4959f93a2dbff1c6f3968aec6b8aa91707e4cbaa949")

if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__);p.add_argument("study",type=Path);p.add_argument("matrix",type=Path);p.add_argument("receipt",type=Path)
    a=p.parse_args()
    import hashlib
    sha=hashlib.sha256(a.matrix.read_bytes()).hexdigest()
    result=check(a.study,a.matrix);assert sha==result["matrix_sha256"];binary.write(a.receipt,result)
