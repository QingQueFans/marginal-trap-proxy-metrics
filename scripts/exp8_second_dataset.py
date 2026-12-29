#!/usr/bin/env python3
"""Verification of Theorem 2 on the second dataset."""
from __future__ import annotations
import json, sys
from pathlib import Path
import h5py, numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
OUT=Path(__file__).resolve().parent.parent/"results"
OUT.mkdir(parents=True,exist_ok=True)
H5=str(Path(__file__).resolve().parent.parent/"data"/"joint_trajectory_dataset.hdf5")
with h5py.File(H5,"r") as h:
    keys=sorted(h["data"].keys(), key=lambda s:int(s.split("_")[1]))
    J=np.stack([h["data"][k]["trajectory"][()] for k in keys])
flat=J.reshape(-1,7); Z=(J-flat.mean(0))/flat.std(0); n=len(Z)
rng=np.random.default_rng(5)
Q=[(Z[rng.integers(n),rng.integers(16)],Z[rng.integers(n),rng.integers(16)]) for _ in range(64)]
def dec(sel,eps):
    pts=Z[sel].reshape(-1,7); m=len(pts)
    tree=cKDTree(pts); pr=tree.query_pairs(eps,output_type="ndarray")
    W=csr_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(m,m))
    _,lab=connected_components(W+W.T,directed=False)
    gid=int(np.argmax(np.bincount(lab)))
    bg=sn=rt=0
    for a,b in Q:
        ca={lab[j] for j in tree.query_ball_point(a,eps)}
        cb={lab[j] for j in tree.query_ball_point(b,eps)}
        ok=bool(ca&cb); rt+=ok
        if gid in ca and gid in cb: bg+=1
        elif ok: sn+=1
    return bg/len(Q), sn/len(Q), rt/len(Q)
print(f"{'eps':>4} {'K':>3} {'routable':>8} {'P(same giant)':>10} {'P(same non-giant)':>12} {'error':>8}")
rows=[]
for eps in (3.0,4.0):
    for K in (10,20,30,40):
        acc=[dec(list(rng.choice(n,K,replace=False)),eps) for _ in range(10)]
        m=np.mean(acc,axis=0)
        print(f"{eps:4.1f} {K:3d} {m[2]:8.3f} {m[0]:10.3f} {m[1]:12.3f} {abs(m[2]-m[0]-m[1]):8.4f}")
        rows.append(dict(eps=eps,K=K,rout=float(m[2]),both_giant=float(m[0]),same_non=float(m[1])))
json.dump(rows,open(OUT/"theorem2_second.json","w"),indent=2)
