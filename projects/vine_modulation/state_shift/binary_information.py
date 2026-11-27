"""Expected evidence in the binary simulated design, integrating the target's previous state."""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.special import expit, xlogy
from scipy.optimize import brentq
import binary as b

def information(rec,index):
    target=int(rec.targets[index]);y=rec.observed(target)
    ids,a,lin,lag,_=b.baseline(rec,target,y)
    def min_count(pair):
        code=4*rec.window+a[:,pair[0]]+2*a[:,pair[1]]
        return np.bincount(code[rec.train],minlength=32).min()
    i,j=max(combinations(range(6),2),key=min_count)
    joint=(a[:,i]*a[:,j]).astype(bool)
    offset=lin-lag*np.r_[0,y[:-1]]
    out=[]
    for cut in b.CUTS:
        for change in (1.5,3.):
            theta=1.+change*(rec.window>=cut)
            x=offset+theta*joint
            p0,p1=expit(x),expit(x+lag)
            prev=np.zeros(len(y))
            for k in range(1,len(y)):
                prev[k]=p0[k-1]+(p1[k-1]-p0[k-1])*prev[k-1]
            test=(rec.role==2)&joint
            w=prev[test];l=offset[test];g=lag[test]
            # Best constant for the recorded test design under the known generating probabilities.
            def score(c):
                return np.sum((1-w)*(expit(l+c)-p0[test])+w*(expit(l+g+c)-p1[test]))
            c=brentq(score,0.,5.)
            def kl(p,q):
                return xlogy(p,p/q)+xlogy(1-p,(1-p)/(1-q))
            expected=(1-w)*kl(p0[test],expit(l+c))+w*kl(p1[test],expit(l+g+c))
            before=test&(rec.window<cut);after=test&(rec.window>=cut)
            marginal=p0*(1-prev)+p1*prev
            out.append(dict(target=target,cut=int(cut),jump=change,coactive=int(test.sum()),
                            test_n=int((rec.role==2).sum()),before=int(before.sum()),after=int(after.sum()),
                            prob_before=float(marginal[before].mean()),prob_after=float(marginal[after].mean()),
                            after_failures=float(np.sum(1-marginal[after])),expected_total_bits=float(expected.sum()/np.log(2)),
                            expected_bits_1000=float(1000*expected.sum()/(rec.role==2).sum()/np.log(2))))
    return out

if __name__=="__main__":
    ap=argparse.ArgumentParser(__doc__);ap.add_argument("data");ap.add_argument("output",type=Path);a=ap.parse_args()
    rec=b.Recording(a.data)
    b.write(a.output,[row for i in b.TEMPLATES for row in information(rec,i)])
