#!/usr/bin/env python3
"""Decomposition for general query sets: routability = P(both anchors in the giant component) + P(both anchors in the same non-giant component)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
OUT=Path(__file__).resolve().parent.parent/"results"
OUT.mkdir(parents=True,exist_ok=True)
import common as pc
J,_=pc.load(); J=np.asarray(J,float)
flat=J.reshape(-1,7); Z=(J-flat.mean(0))/flat.std(0); n=len(Z)
rng=np.random.default_rng(3)
Q_rp=[(Z[rng.integers(n),rng.integers(52)],Z[rng.integers(n),rng.integers(52)]) for _ in range(64)]

def decompose(sel,eps,Q):
    pts=Z[sel].reshape(-1,7); m=len(pts)
    tree=cKDTree(pts); pr=tree.query_pairs(eps,output_type="ndarray")
    W=csr_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(m,m))
    _,lab=connected_components(W+W.T,directed=False)
    sizes=np.bincount(lab); gid=int(np.argmax(sizes))
    def comps(p):
        s=tree.query_ball_point(p,eps)
        return {lab[j] for j in s}
    both_giant=0; same_non=0; rout=0
    for a,b in Q:
        ca,cb=comps(a),comps(b)
        ok=bool(ca&cb); rout+=ok
        if gid in ca and gid in cb: both_giant+=1
        elif ok: same_non+=1
    Qn=len(Q)
    return dict(both_giant=both_giant/Qn, same_non=same_non/Qn, rout=rout/Qn,
                giant=float(sizes[gid]/m), ncomp=int(len(sizes)))

print(f"{'eps':>4} {'K':>3} {'routable':>8} {'P(same giant)':>10} {'P(same non-giant)':>12} {'identity err':>9} {'components':>7}")
rows=[]
for eps in (0.5,0.6):
    for K in (5,10,20,30):
        acc=[]
        for _ in range(12):
            d=decompose(list(rng.choice(n,K,replace=False)),eps,Q_rp); acc.append(d)
        m=lambda k: np.mean([a[k] for a in acc])
        err=abs(m("rout")-(m("both_giant")+m("same_non")))
        print(f"{eps:4.1f} {K:3d} {m('rout'):8.3f} {m('both_giant'):10.3f} {m('same_non'):12.3f} {err:9.4f} {m('ncomp'):7.1f}")
        rows.append(dict(eps=eps,K=K,rout=float(m("rout")),both_giant=float(m("both_giant")),
                         same_non=float(m("same_non")),giant=float(m("giant"))))
import json
json.dump(rows,open(OUT/"bound_general.json","w"),indent=2)
