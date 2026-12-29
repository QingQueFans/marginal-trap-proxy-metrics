#!/usr/bin/env python3
"""Selection regret of a proxy: how far from the optimum is selection by the proxy?"""
from __future__ import annotations
import json, sys, itertools
from pathlib import Path
import numpy as np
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
Jd=densify(J,8); flat=Jd.reshape(-1,7); Z=(Jd-flat.mean(0))/flat.std(0)
ENDP=Z[:,-1]; ALLP=Z.reshape(-1,7); EPS=0.5
cover=[set(np.where(cKDTree(Z[i]).query(ENDP)[0]<=EPS)[0]) for i in range(n)]
def fcov(S):
    u=set()
    for i in S: u|=cover[i]
    return len(u)
def fpoint(S):
    pts=Z[list(S)].reshape(-1,7); return float((cKDTree(pts).query(ALLP)[0]<=EPS).mean())
def greedy(K,score):
    S=[]
    for _ in range(K):
        best,bs=None,-1e9
        for c in range(n):
            if c in S: continue
            s=score(S+[c])
            if s>bs: best,bs=c,s
        S.append(best)
    return S
print(f"{'K':>3} {'method':>10} {'routable':>5} {'regret':>6} {'regret%':>7}")
rows=[]
for K in (3,4,5):
    # exhaustive optimum
    bestv=max(fcov(c) for c in itertools.combinations(range(n),K))
    methods={
      "random (mean)": None,
      "point-coverage greedy": fpoint,
      "endpoint-coverage greedy": fcov,
    }
    rng=np.random.default_rng(0)
    rv=np.mean([fcov(list(rng.choice(n,K,replace=False))) for _ in range(200)])
    print(f"{K:3d} {'random (mean)':>10} {rv:5.1f} {bestv-rv:6.1f} {(bestv-rv)/bestv*100:6.1f}%")
    rows.append(dict(K=K,method="random",val=float(rv),regret=float(bestv-rv)))
    for name,sc in methods.items():
        if sc is None: continue
        S=greedy(K,sc); v=fcov(S)
        print(f"{K:3d} {name:>10} {v:5.1f} {bestv-v:6.1f} {(bestv-v)/bestv*100:6.1f}%")
        rows.append(dict(K=K,method=name,val=float(v),regret=float(bestv-v)))
    print(f"{K:3d} {'exhaustive optimum':>10} {bestv:5.1f}      0    0.0%\n")
json.dump(rows,open(OUT/"regret.json","w"),indent=2)
