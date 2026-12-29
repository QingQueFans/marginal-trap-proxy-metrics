#!/usr/bin/env python3
"""Table V: negative within-stratum correlation between point coverage and giant-component fraction (150 subsets per level, eps=0.5)."""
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

def metrics(sel, eps=0.5):
    pts = Z[sel].reshape(-1, 7); m = len(pts)
    tree = cKDTree(pts); pr = tree.query_pairs(eps, output_type="ndarray")
    W = csr_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(m, m))
    _, lab = connected_components(W + W.T, directed=False)
    giant = float(np.bincount(lab).max() / m)
    cov = float((cKDTree(pts).query(Z.reshape(-1, 7))[0] <= eps).mean())
    return cov, giant

rng = np.random.default_rng(0)
rows = []
for K in (5, 8, 10, 15, 20):
    for _ in range(150):
        c, g = metrics(list(rng.choice(n, K, replace=False)))
        rows.append(dict(K=K, cov=float(c), giant=float(g)))

json.dump(rows, open(OUT / "antiproxy.json", "w"), indent=2)
print(f"{'K':>4} {'ρ(cov,giant)':>14}")
for K in (5, 8, 10, 15, 20):
    c = [r["cov"] for r in rows if r["K"] == K]
    g = [r["giant"] for r in rows if r["K"] == K]
    print(f"{K:4d} {np.corrcoef(c, g)[0, 1]:+14.3f}")
