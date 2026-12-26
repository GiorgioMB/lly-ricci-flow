#!/usr/bin/env python3
"""Numerical checks of statements proved in the paper.  None of them is part of a proof.

Writes results/checks.json.  Usage:  python experiments/checks.py
"""
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llyflow import graphs as gr
from llyflow.curvature import (SimpleWalk, calK, calK_lp, distances, edge_distances,
                               pendant_triangle_formula, sun_formula, tree_matrix, windows)
from llyflow.flow import random_geodesic

RESULTS = {}


def report(name, **values):
    RESULTS[name] = values
    print(f"{name}: " + ", ".join(f"{k} = {v}" for k, v in values.items()))


def closure(G, w):
    return edge_distances(G, distances(G, w))


def two_routes(rng):
    """Transport at idleness 1/2 against the limit-free linear program."""
    fam = [gr.cycle(5), gr.cycle(6), gr.sun(5, 3), gr.broom(6, 2), gr.complete(4), gr.bowtie(),
           gr.wheel(5), gr.petersen(), gr.random_connected(8, .45, 1)]
    err = max(np.abs(calK(G, w) - calK_lp(G, w)).max()
              for G in fam for w in (random_geodesic(G, rng) for _ in range(10)))
    report("transport vs linear program", graphs=len(fam), max_error=f"{err:.0e}")


def superadditivity(rng):
    """Lengthen an edge until it ties with a competing path; compare calK along the path."""
    fam = [gr.complete(4), gr.k4_minus_edge(), gr.bowtie(), gr.wheel(5), gr.triangle_with_leaf(),
           gr.petersen(), gr.random_connected(8, .45, 1)]
    n, worst = 0, np.inf
    for G in fam:
        walk = SimpleWalk(G)
        for _ in range(20):
            base = random_geodesic(G, rng)
            for e, (x, y) in enumerate(G.edges):
                w = base.copy()
                w[e] = 1e9
                w[e] = distances(G, w)[x, y]
                if w[e] > 1e8:                       # bridge: no competing path
                    continue
                k = walk.calK(w)
                for P in G.simple_paths(x, y):
                    es = G.path_edges(P)
                    if es != [e] and w[es].sum() < w[e] * (1 + 1e-12):
                        n, worst = n + 1, min(worst, k[e] - k[es].sum())
    report("superadditivity at the boundary", pairs=n, minimum=f"{worst:.0e}")


def cooperativity(rng, pairs=1000):
    """K_e(v) <= K_e(u) for u <= v in the cone with u_e = v_e, for three random walks."""
    fam = [gr.triangle_with_leaf(), gr.cycle(4), gr.complete(4), gr.bowtie(), gr.wheel(5)]
    for kind in ("simple", "inverse", "weight"):
        bad = 0
        for i in range(pairs):
            G = fam[i % len(fam)]
            e = int(rng.integers(G.m))
            u = random_geodesic(G, rng)
            bump = np.exp(rng.uniform(-1.5, 1.5, G.m)) * (rng.random(G.m) < .5)
            bump[e] = 0
            v = closure(G, u + bump)                 # still >= u, with v_e = u_e
            ku, kv = (calK_lp(G, z, kind, 1e-10, [e])[0] for z in (u, v))
            bad += kv > ku + 1e-8
        report(f"cooperativity, {kind} walk", pairs=pairs, failures=bad)
    # For the length-dependent walks it already fails on the triangle (edges 01, 02, 12).
    T = gr.Graph(3, [(0, 1), (0, 2), (1, 2)])
    for kind, u, v in (("inverse", (1, 1, 2), (1, 2, 2)), ("weight", (1, 2, 3), (1, 3, 3))):
        ku, kv = (calK_lp(T, np.array(z, float), kind, 1e-10, [0])[0] for z in (u, v))
        report(f"counterexample on the triangle, {kind} walk", u=u, v=v,
               K_e_u=round(ku, 10), K_e_v=round(kv, 10))


def cooperativity_extended(rng, pairs=1000):
    """The same with v arbitrary, for calK and the simple walk."""
    fam = [gr.complete(4), gr.bowtie(), gr.wheel(5), gr.cycle_with_leaves(5, (0, 2))]
    bad = off = 0
    for i in range(pairs):
        G = fam[i % len(fam)]
        walk, e, u = SimpleWalk(G), int(rng.integers(G.m)), random_geodesic(G, rng)
        bump = np.exp(rng.uniform(-1.5, 2.5, G.m)) * (rng.random(G.m) < .5)
        bump[e] = 0
        v = u + bump
        off += bool(np.any(closure(G, v) < v - 1e-12))
        bad += walk.calK(v)[e] > walk.calK(u)[e] + 1e-12
    report("cooperativity, v arbitrary", pairs=pairs, v_not_geodesic=off, failures=bad)


def curvature_bound(rng):
    fam = [gr.complete(4), gr.bowtie(), gr.wheel(5), gr.cycle_with_leaves(5, (0, 2)), gr.Graph(2, [(0, 1)])]
    top = {G.name or "K2": round(float(max((calK(G, w) / closure(G, w)).max()
           for w in (np.exp(rng.uniform(-2, 2, G.m)) for _ in range(500)))), 6) for G in fam}
    report("largest curvature (bound 2)", **top)


def formulas(rng):
    err = max(np.abs(calK(G, w) - sun_formula(g, d, w)).max()
              for g in range(3, 9) for d in (2, 3, 4) for G in [gr.sun(g, d)]
              for w in (random_geodesic(G, rng) for _ in range(60)))
    report("curvature of suns", weightings=18 * 60, max_error=f"{err:.0e}")
    G, walk = gr.cycle(4), SimpleWalk(gr.cycle(4))
    err = max(np.abs(walk.calK(w) - (1.5 * w - .5 * np.roll(w, 2))).max()
              for w in (random_geodesic(G, rng) for _ in range(3000)))
    report("formula on C4", weightings=3000, max_error=f"{err:.0e}")
    G = gr.triangle_with_leaf()
    walk = SimpleWalk(G)
    err = max(np.abs(walk.calK(w) - pendant_triangle_formula(w)).max()
              for w in (random_geodesic(G, rng) for _ in range(3000)))
    report("formula on the pendant triangle", weightings=3000, max_error=f"{err:.0e}")


def final_classes(rng, g=6):
    """Digraphs of the 2^6 balanced/wrap patterns on C_6, and the cells at the uniform metric."""
    def arcs(j, wrap):
        near = {(j - 1) % g, j, (j + 1) % g}
        return set(range(g)) - near if wrap else near - {j}

    def finals(pattern):
        reach = []
        for j in range(g):
            seen, todo = {j}, [j]
            while todo:
                i = todo.pop()
                for f in arcs(i, pattern[i]) - seen:
                    seen.add(f)
                    todo.append(f)
            reach.append(seen)
        return {frozenset(r) for j, r in enumerate(reach) if all(j in reach[i] for i in r)}

    patterns = list(product((0, 1), repeat=g))
    cells = {tuple((windows(g, a) > a.sum() / 2).astype(int))
             for a in (1 + 1e-3 * rng.standard_normal(g) for _ in range(5000))}
    report("patterns on C6", patterns=len(patterns),
           with_one_final_class=sum(len(finals(p)) == 1 for p in patterns), open_cells=len(cells),
           reducible_cells=sum(finals(p) != {frozenset(range(g))} for p in cells))


def example_c8():
    G = gr.cycle_with_leaves(8)
    ev, V = np.linalg.eigh(tree_matrix(G))
    w = np.abs(V[:, -1])
    w /= w.sum()
    report("C8 with a leaf", cycle=[round(float(t), 4) for t in w[:8]], leaf=round(float(w[8]), 4),
           max_window_ratio=round(float(max(windows(8, w[:8])) / w[:8].sum()), 4),
           kappa=round(float(-ev[-1]), 5), gap=round(float(ev[-1] - ev[-2]), 4),
           einstein_residual=f"{np.abs(calK(G, w) / w + ev[-1]).max():.0e}")


def forman_limit():
    ev, V = np.linalg.eigh(tree_matrix(gr.triangle_with_leaf()))
    w = np.abs(V[:, -1])
    report("Perron vector of R_G, pendant triangle", w=[round(float(t), 4) for t in w / w.sum()])


if __name__ == "__main__":
    rng = np.random.default_rng(20261226)
    for check in (two_routes, superadditivity, cooperativity, cooperativity_extended,
                  curvature_bound, formulas, final_classes):
        check(rng)
    example_c8()
    forman_limit()
    (ROOT / "results" / "checks.json").write_text(json.dumps(RESULTS, indent=1, default=lambda t: t.item()) + "\n", encoding="ascii")
