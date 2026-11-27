"""Numerical checks for the conditional odds readout and the temporally separated splits."""
import numpy as np
from scipy.special import expit

from binary import CUTS, ETA, ZERO, adjustments, exact_screen, logistic, split


def test_models_move_by_the_requested_log_odds_contrast():
    counts = np.array([[240, 12, 21, 9, 18, 10, 5, 7], [250, 9, 5, 1, 8, 1, 3, 0]])
    d = adjustments(counts)
    np.testing.assert_allclose(d[:, ZERO], 0, atol=1e-12)
    np.testing.assert_allclose(d[:,:,3]-d[:,:,2]-d[:,:,1]+d[:,:,0], np.tile(ETA,(2,1)), atol=2e-8)


def test_split_separates_chronological_roles_and_matches_window_support():
    w,r,c = split(70338)
    for window in range(8):
        assert [len(set(c[(w==window)&(r==k)])) for k in range(3)]==[12,6,6]
    different = np.flatnonzero(r[1:] != r[:-1])
    assert np.all((r[different]==-1)|(r[different+1]==-1))


def test_score_equations_and_step_screen():
    rng=np.random.default_rng(89218)
    n=20000
    a=rng.integers(0,2,size=(n,6))
    w,role,_=split(n)
    p=expit(-2+a[:,0]+.3*a[:,1]+(w>=4)*3*a[:,0]*a[:,1])
    y=(rng.random(n)<p).astype(int)
    x=np.column_stack([np.ones(n),a[:,:2]])
    fitted=logistic(x,y,np.zeros(3),np.ones(3))
    np.testing.assert_allclose(x.T@(expit(x@fitted)-y)+fitted,0,atol=1e-4)
    rec=type("Record",(),{"window":w,"train":role==0})()
    ranked=exact_screen(rec,y,a)
    item=next(t for t in ranked if t[:2]==(0,1))
    assert item[2]==4 and item[2] in CUTS
