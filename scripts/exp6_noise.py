#!/usr/bin/env python3
"""Noise robustness: do the main conclusions survive Gaussian noise?"""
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
Jd=densify(J,8)
print(f"{'sigma':>6} {'routable':>6} {'endpoint cov':>9} {'diff':>7} {'cov WS':>8} {'giant WS':>8} {'rho(cov,giant)':>13}")
rows=[]
rng=np.random.default_rng(0)
for sigma in (0.0,0.01,0.03,0.10,0.30):
    Jn=Jd+rng.normal(0,sigma,Jd.shape)
    flat=Jn.reshape(-1,7); Z=(Jn-flat.mean(0))/flat.std(0); ALLP=Z.reshape(-1,7); ENDP=Z[:,-1]
    data=[]
    for K in (5,10,20):
        for _ in range(25):
            sel=list(rng.choice(n,K,replace=False)); pts=Z[sel].reshape(-1,7); tree=cKDTree(pts)
            ec=float((tree.query(ENDP)[0]<=0.5).sum())
            pr=tree.query_pairs(0.5,output_type="ndarray")
            W=csr_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(len(pts),)*2); W=W+W.T
            _,lab=connected_components(W,directed=False)
            ok=sum(bool({lab[j] for j in tree.query_ball_point(Z[i,0],0.5)} & {lab[j] for j in tree.query_ball_point(Z[i,-1],0.5)}) for i in range(n))
            d,_=tree.query(ALLP); cov=float((d<=0.5).mean())
            data.append(dict(K=K,rout=ok,ec=ec,cov=cov,giant=float(np.bincount(lab).max()/len(pts))))
    K=np.array([r["K"] for r in data]); y=np.array([r["rout"] for r in data],float)
    ec=np.array([r["ec"] for r in data],float); c=np.array([r["cov"] for r in data]); g=np.array([r["giant"] for r in data])
    def ws(p):
        a=b=0
        for k in sorted(set(K)):
            m=K==k
            if m.sum()>1: a+=m.sum()*np.cov(p[m],y[m])[0,1]; b+=m.sum()
        W=a/b; T=np.cov(p,y)[0,1]
        return W/T if abs(T)>1e-12 else float("nan")
    diff=abs(y-ec).mean()
    print(f"{sigma:6.2f} {y.mean():6.1f} {ec.mean():9.1f} {diff:7.3f} {ws(c)*100:7.1f}% {ws(g)*100:7.1f}% {np.corrcoef(c,g)[0,1]:+13.3f}")
    rows.append(dict(sigma=sigma,rout=float(y.mean()),endcov=float(ec.mean()),diff=float(diff),
                     ws_cov=float(ws(c)),ws_giant=float(ws(g)),rho_cg=float(np.corrcoef(c,g)[0,1])))
json.dump(rows,open(OUT/"noise_test.json","w"),indent=2)
