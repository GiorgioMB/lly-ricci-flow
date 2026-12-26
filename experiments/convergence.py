#!/usr/bin/env python3
"""Convergence runs from random geodesic starts far from the limit.

Writes results/convergence.json.  Usage:  python experiments/convergence.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llyflow import graphs as gr
from llyflow.curvature import SimpleWalk, central_jacobian, distances, edge_distances, spectral_gap
from llyflow.flow import fitted_rate, hilbert, random_geodesic, trajectory
from verify_certificates import load, verify

STEP = 0.05


def certified(g, q):
    r = verify(load(next((ROOT / "certificates").glob(f"B_{g:02d}_{q}.json*"))))
    return np.array([float(a + b) / 2 for a, b in zip(r["L"], r["H"])])


def by_flow(G):
    """The limit, computed from another start and polished by a very long run."""
    return trajectory(G, np.ones(G.m), 250, h=0.1, every=2500)[1][-1]


RUNS = [  # label, graph, limit, description, T
    ("C5", gr.cycle(5), np.ones(5), "uniform", 30),
    ("C6", gr.cycle(6), np.ones(6), "uniform (interface)", 15),
    ("C7", gr.cycle(7), np.ones(7), "uniform", 60),
    ("C8+leaf", gr.cycle_with_leaves(8), None, "Perron metric", 80),
    ("S3,3", gr.sun(3, 3), None, "Bai's metric", 50),
    ("S4,4", gr.sun(4, 4), None, "Bai's metric", 45),
    ("S6,3", gr.sun(6, 3), None, "Bai's metric (interface)", 25),
    ("B12,2", gr.broom(12, 2), certified(12, 2), "certified metric", 80),
    ("B4,2", gr.broom(4, 2), certified(4, 2), "certified metric (interface)", 30),
    ("B6,2", gr.broom(6, 2), certified(6, 2), "certified metric (interface)", 60),
]


def run(label, G, limit, kind, T, rng):
    limit = by_flow(G) if limit is None else limit
    starts = [random_geodesic(G, rng, 2.5) for _ in range(20)]
    w0 = max(starts, key=lambda w: hilbert(w, limit))
    ts, ws = trajectory(G, w0, T, h=STEP)
    geodesic = all(np.all(edge_distances(G, distances(G, w)) >= w * (1 - 1e-12)) for w in ws)
    d = [hilbert(w, limit) for w in ws]
    k = round(1 / STEP)
    walk = SimpleWalk(G)
    kappa = walk.K(limit) / limit
    return {"graph": label, "limit": kind, "d0": d[0], "dT": d[-1], "T": T,
            "fitted_rate": fitted_rate(ts[::k], d[::k]),
            "predicted_rate": spectral_gap(central_jacobian(walk, limit)),
            "monotone": bool(np.all(np.diff(d) <= 1e-13)), "stays_geodesic": geodesic,
            "kappa": float(kappa.mean()), "einstein_residual": float(np.ptp(kappa))}


if __name__ == "__main__":
    rng = np.random.default_rng(20261226)
    rows = []
    print("graph     d_H(w0)   d_H(w(T))    T   fitted  predicted  monotone geodesic")
    for args in RUNS:
        r = run(*args, rng)
        rows.append(r)
        print(f"{r['graph']:9s} {r['d0']:6.2f}   {r['dT']:.1e}  {r['T']:4d}   {r['fitted_rate']:.4f}  "
              f"{r['predicted_rate']:.4f}     {r['monotone']}    {r['stays_geodesic']}")
    (ROOT / "results" / "convergence.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="ascii")
