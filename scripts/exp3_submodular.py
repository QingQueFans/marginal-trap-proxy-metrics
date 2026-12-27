#!/usr/bin/env python3
"""忠实图上次模性是否成立？端点覆盖率是覆盖函数，应当次模"""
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
ENDP=Z[:,-1]; EPS=0.5
# 端点覆盖函数：f(S) = 被 S 中某条示教端点 ε 覆盖的端点数
def f(S):
    if not S: return 0.0
    pts=Z[list(S)].reshape(-1,7)
    d,_=cKDTree(pts).query(ENDP)
    return float((d<=EPS).sum())
rng=np.random.default_rng(0)
viol=0; tot=0
for _ in range(400):
    S=set(rng.choice(n,rng.integers(1,6),replace=False).tolist())
    A=set(rng.choice([x for x in range(n) if x not in S],rng.integers(1,4),replace=False).tolist())
    e=rng.choice(list(S))
    marg_S=f(S|{e})-f(S); marg_SA=f(S|A|{e})-f(S|A)
    tot+=1
    if marg_SA > marg_S+1e-9: viol+=1
print(f"端点覆盖函数的次模性违反: {viol}/{tot} ({viol/tot*100:.1f}%)")

# 贪心 vs 穷举最优（K 小）
def greedy_ep(K):
    S=[]
    for _ in range(K):
        best,bv=None,-1
        for c in range(n):
            if c in S: continue
            v=f(S+[c])
            if v>bv: best,bv=c,v
        S.append(best)
    return S
print(f"\n{'K':>3} {'贪心':>6} {'穷举最优':>9} {'比值':>7}")
res=[]
for K in (2,3,4):
    g=f(greedy_ep(K))
    bestv=-1
    for comb in itertools.combinations(range(n),K):
        v=f(comb)
        if v>bestv: bestv=v
    print(f"{K:3d} {g:6.0f} {bestv:9.0f} {g/max(bestv,1):7.3f}")
    res.append(dict(K=K,greedy=g,opt=bestv,ratio=g/max(bestv,1)))
json.dump(res,open(OUT/"submodular_faithful.json","w"),indent=2)
