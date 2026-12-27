#!/usr/bin/env python3
"""Table IV: Theorem 3 verification on arbitrary point pairs (120 queries).

NOTE: the numbers in results/table4_consistent.json were produced with a
different sampling realization (the exact script is not preserved).  This
script reproduces the same verification; values differ in the 3rd decimal.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as pc

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

J, _ = pc.load(); J = np.asarray(J, float); n = len(J)
flat = J.reshape(-1, 7); Z = (J - flat.mean(0)) / flat.std(0)

rng = np.random.default_rng(7)
Q = [(Z[rng.integers(n), rng.integers(52)], Z[rng.integers(n), rng.integers(52)])
     for _ in range(120)]

def analyse(sel, eps):
    pts = Z[sel].reshape(-1, 7); m = len(pts)
    tree = cKDTree(pts); pr = tree.query_pairs(eps, output_type="ndarray")
    W = csr_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(m, m))
    _, lab = connected_components(W + W.T, directed=False)
    g = float(np.bincount(lab).max() / m)
    anchors = []; rout = 0
    for a, b in Q:
        ca = {lab[j] for j in tree.query_ball_point(a, eps)}
        cb = {lab[j] for j in tree.query_ball_point(b, eps)}
        rout += bool(ca & cb)
        anchors += [ca, cb]
    cnt = {}
    for c in anchors:
        if len(c) == 1:
            k = next(iter(c)); cnt[k] = cnt.get(k, 0) + 1
    tot = len(anchors)
    pi = np.array(list(cnt.values())) / tot if cnt else np.array([0.0])
    return dict(rout=rout / len(Q), simpson=float((pi ** 2).sum()),
                pimax=float(pi.max()), g=g)

rows = []
print(f"{'eps':>4} {'K':>3} {'Rout':>7} {'Σπ²':>7} {'πmax':>7} {'g':>7}")
for eps in (0.5, 0.6):
    for K in (5, 10, 30):
        acc = [analyse(list(rng.choice(n, K, replace=False)), eps) for _ in range(15)]
        r = {k: float(np.mean([a[k] for a in acc])) for k in ("rout", "simpson", "pimax", "g")}
        r.update(eps=eps, K=K)
        rows.append(r)
        print(f"{eps:4.1f} {K:3d} {r['rout']:7.3f} {r['simpson']:7.3f} {r['pimax']:7.3f} {r['g']:7.3f}")

json.dump(rows, open(OUT / "table4_reproduced.json", "w"), indent=2)
print("-> results/table4_reproduced.json")
