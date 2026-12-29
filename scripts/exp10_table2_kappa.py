#!/usr/bin/env python3
"""Table II: discriminability index kappa versus K (summarized from giant_threshold.json)."""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "results"
rows = json.load(open(OUT / "giant_threshold.json"))
rows = [r for r in rows if abs(r["eps"] - 0.5) < 1e-9]

print(f"{'K':>4} {'Mean':>6} {'sd':>7} {'κ':>8} {'State':>15}")
for K in (5, 10, 15, 20, 40):
    y = np.array([r["rout"] for r in rows if r["K"] == K], float)
    sd = y.std()                     # population sd (ddof=0)
    kap = sd / 48.0 * 100
    print(f"{K:4d} {y.mean():6.1f} {sd:7.2f} {kap:7.1f}% "
          f"{'discriminable' if kap >= 10 else 'saturated':>15}")
