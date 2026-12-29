#!/usr/bin/env python3
"""Test: the identity holds iff every trajectory is internally connected."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import common as pc
OUT=Path(__file__).resolve().parent.parent/"results"
OUT.mkdir(parents=True,exist_ok=True)
J,_=pc.load(); J=np.asarray(J,float); n=len(J)
def densify(J,m):
    T=J.shape[1]; t=np.linspace(0,T-1,(T-1)*m+1); idx=np.arange(T)
    out=np.zeros((J.shape[0],len(t),J.shape[2]))
    for i in range(J.shape[0]):
        for d in range(J.shape[2]): out[i,:,d]=np.interp(t,idx,J[i,:,d])
    return out
def conn_frac(Z,eps):
    c=0
    for i in range(n):
        pr=cKDTree(Z[i]).query_pairs(eps,output_type="ndarray")
        W=csr_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(Z[i].shape[0],)*2); W=W+W.T
        c+= (connected_components(W,directed=False)[0]==1)
    return c/n
def identity_err(Z,eps,K=10,reps=30):
    ENDP=Z[:,-1]; rng=np.random.default_rng(0); errs=[]
    for _ in range(reps):
        sel=list(rng.choice(n,K,replace=False)); pts=Z[sel].reshape(-1,7); tree=cKDTree(pts)
        ec=float((tree.query(ENDP)[0]<=eps).sum())
        pr=tree.query_pairs(eps,output_type="ndarray")
        W=csr_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(len(pts),)*2); W=W+W.T
        _,lab=connected_components(W,directed=False)
        ok=sum(bool({lab[j] for j in tree.query_ball_point(Z[i,0],eps)} & {lab[j] for j in tree.query_ball_point(Z[i,-1],eps)}) for i in range(n))
        errs.append(abs(ok-ec))
    return np.mean(errs)
print(f"{'config':>18} {'connectivity':>8} {'identity error':>10}")
rows=[]
# different interpolation factors
for m in (1,2,4,8):
    Jd=densify(J,m) if m>1 else J
    flat=Jd.reshape(-1,7); Z=(Jd-flat.mean(0))/flat.std(0)
    cf=conn_frac(Z,0.5); er=identity_err(Z,0.5)
    print(f"{'interp x'+str(m):>18} {cf*100:7.0f}% {er:10.3f}")
    rows.append(dict(config=f"interp{m}",conn=float(cf),err=float(er)))
# different noise levels
rng=np.random.default_rng(1)
Jd=densify(J,8)
for sigma in (0.0,0.005,0.01,0.02,0.03,0.05,0.1):
    Jn=Jd+rng.normal(0,sigma,Jd.shape)
    flat=Jn.reshape(-1,7); Z=(Jn-flat.mean(0))/flat.std(0)
    cf=conn_frac(Z,0.5); er=identity_err(Z,0.5)
    print(f"{'σ='+str(sigma):>18} {cf*100:7.0f}% {er:10.3f}")
    rows.append(dict(config=f"noise{sigma}",conn=float(cf),err=float(er)))
json.dump(rows,open(OUT/"identity_condition.json","w"),indent=2)
