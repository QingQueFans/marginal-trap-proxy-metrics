#!/usr/bin/env python3
"""Operating threshold of the giant-component fraction: given a required routability >= r, how large must the giant-component fraction be?"""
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
J,_=pc.load(); J=np.asarray(J,float)
flat=J.reshape(-1,7); Z=(J-flat.mean(0))/flat.std(0); n=len(Z)

def metrics(sel,eps):
    pts=Z[sel].reshape(-1,7); m=len(pts)
    tree=cKDTree(pts); pr=tree.query_pairs(eps,output_type="ndarray")
    W=csr_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(m,m))
    _,lab=connected_components(W+W.T,directed=False)
    sizes=np.bincount(lab); giant=sizes.max()/m
    # start component (all demonstrations share the same start, so use the first one)
    st=tree.query_ball_point(Z[0,0],eps)
    cstart=lab[st[0]] if st else -1
    # fraction of endpoints that fall in the start component
    ok=0; ep_in=0
    for i in range(n):
        lb={lab[j] for j in tree.query_ball_point(Z[i,-1],eps)}
        if cstart in lb: ep_in+=1
        la={lab[j] for j in tree.query_ball_point(Z[i,0],eps)}
        if la & lb: ok+=1
    cover=float((cKDTree(pts).query(Z.reshape(-1,7))[0]<=eps).mean())
    return dict(giant=float(giant), start_frac=float(ep_in/n), rout=ok, cov=cover)

rng=np.random.default_rng(0); rows=[]
for eps in (0.4,0.5,0.6):
    for K in (5,8,10,15,20,30,40):
        for _ in range(40):
            r=metrics(list(rng.choice(n,K,replace=False)),eps); r.update(eps=eps,K=K); rows.append(r)
json.dump(rows,open(OUT/"giant_threshold.json","w"),indent=2)
print(f"{'eps':>4} {'target':>5} {'best tau':>7} {'hit rate':>7} {'coverage':>7} {'F1':>6}")
for eps in (0.4,0.5,0.6):
    sub=[r for r in rows if r["eps"]==eps]
    g=np.array([r["giant"] for r in sub]); y=np.array([r["rout"] for r in sub])/n
    for target in (0.80,0.90):
        pos=y>=target
        if pos.sum()<5: continue
        best=None
        for tau in np.arange(0.3,0.99,0.01):
            pred=g>=tau
            tp=(pred&pos).sum(); fp=(pred&~pos).sum()
            if tp+fp==0: continue
            prec=tp/(tp+fp); rec=tp/pos.sum()
            f1=2*prec*rec/max(prec+rec,1e-9)
            if best is None or f1>best[0]: best=(f1,tau,prec,rec)
        print(f"{eps:4.1f} {target*100:4.0f}% {best[1]:7.2f} {best[2]*100:6.1f}% {best[3]*100:6.1f}% {best[0]:6.3f}")
