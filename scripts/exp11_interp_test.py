#!/usr/bin/env python3
"""Interpolated trajectories: how connectivity and routability change."""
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
J,_=pc.load(); J=np.asarray(J,float); n=len(J)
def densify(J,m):
    if m==1: return J
    T=J.shape[1]; t=np.linspace(0,T-1,(T-1)*m+1); idx=np.arange(T)
    out=np.zeros((J.shape[0],len(t),J.shape[2]))
    for i in range(J.shape[0]):
        for d in range(J.shape[2]):
            out[i,:,d]=np.interp(t,idx,J[i,:,d])
    return out
def nc(P,eps):
    pr=cKDTree(P).query_pairs(eps,output_type="ndarray")
    W=csr_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(len(P),len(P))); W=W+W.T
    return connected_components(W,directed=False)[0]
res=[]
for m in (1,2,4,8):
    Jd=densify(J,m); flat=Jd.reshape(-1,7); Z=(Jd-flat.mean(0))/flat.std(0)
    sp=np.median(np.linalg.norm(np.diff(Z,axis=1),axis=2))
    row={"m":m,"spacing":float(sp)}
    for eps in (0.5,0.8):
        conn=sum(1 for i in range(n) if nc(Z[i],eps)==1)
        row[f"conn_{eps}"]=float(conn/n)
        print(f"interp x{m}: frame spacing {sp:.3f}  trajectory connectivity @eps={eps}: {conn/n*100:5.0f}%")
    res.append(row)
json.dump(res,open(OUT/"interp_test.json","w"),indent=2)
