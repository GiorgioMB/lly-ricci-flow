#!/usr/bin/env python3
"""Checks of statements about the flow from arbitrary initial data and near interfaces.

1. Ratios.  For every positive initial weighting, geodesic or not, each ratio
   w_e / d_w(x, y) >= 1 is non-increasing.  (On a shortest path every edge is geodesic, so
   superadditivity gives (log d_w)' >= -kappa_e = (log w_e)'.)  Hence no edge ever becomes
   longer than a competing path, and the flow exists for all time without surgery.  The
   same holds for the discrete flow w -> (1 - h kappa) w with 0 < h <= 1, and for walks
   whose transition probabilities depend on the lengths.
2. Order gap.  Phi_t(v) - Phi_t(u) >= exp(-2t) (v - u) for u <= v in the geodesic cone.
3. C_6.  The explicit solution; it converges like t exp(-3t/2).
4. Shadowing.  The metric closure of a trajectory stays between v and prod_e R_e(0) v, where v is
   the geodesic flow started from the metric closure of w(0) and R_e are the ratios of 1.
5. Attraction.  If the Einstein metric is unique and strictly geodesic, trajectories from
   non-geodesic starts become geodesic in finite time and converge to it.

Writes results/extensions.json.  Usage:  python experiments/extensions.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llyflow import graphs as gr
from llyflow.curvature import SimpleWalk, calK_lp, distances, edge_distances
from llyflow.flow import hilbert, random_geodesic, ratios, rk4_step, trajectory

FAMILY = [gr.triangle_with_leaf(), gr.cycle(4), gr.cycle(5), gr.cycle(6), gr.complete(4),
          gr.k4_minus_edge(), gr.bowtie(), gr.wheel(5), gr.petersen(), gr.broom(6, 2),
          gr.random_connected(8, .45, 2)]


def wild(G, rng, spread=2.5):
    return np.exp(rng.uniform(-spread, spread, G.m))


def ratios_continuous(rng, starts=6, T=8.0, h=0.02):
    worst, bad0, bad1 = 0.0, 0, 0
    for G in FAMILY:
        walk = SimpleWalk(G)
        for _ in range(starts):
            w = wild(G, rng)
            r = ratios(G, w)
            bad0 += int((r > 1 + 1e-9).sum())
            for _ in range(round(T / h)):
                w = rk4_step(lambda v: -walk.K(v), w, h)
                w, old = w / w.sum(), r
                r = ratios(G, w)
                worst = max(worst, float((r - old).max()))
            bad1 += int((r > 1 + 1e-9).sum())
    return {"starts": starts * len(FAMILY), "largest_increase": worst,
            "non_geodesic_edges_at_0": bad0, "at_T": bad1}


def ratios_discrete(rng, steps=60):
    worst, count = 0.0, 0
    for G in FAMILY:
        for idleness in ((0, 1), (1, 4), (1, 2), (3, 4)):
            walk = SimpleWalk(G, *idleness)
            for h in (0.3, 1.0):
                w = wild(G, rng)
                r = ratios(G, w)
                for _ in range(steps):
                    D = distances(G, w)
                    new = w * (1 - h * (1 - walk.transport(D) / edge_distances(G, D)))
                    if new.min() <= 1e-13 * new.max():      # an edge collapsed (kappa = 1/h)
                        break
                    w, old, count = new / new.sum(), r, count + 1
                    r = ratios(G, w)
                    worst = max(worst, float(((r - old) / old).max()))
    return {"steps": count, "largest_relative_increase": worst}


def ratios_other_walks(rng, starts=2, steps=60, h=0.05):
    out = {}
    for kind in ("inverse", "weight"):
        worst = 0.0
        for G in (gr.triangle_with_leaf(), gr.cycle(5), gr.k4_minus_edge(), gr.bowtie()):
            for _ in range(starts):
                w = wild(G, rng, 2.0)
                r = ratios(G, w)
                for _ in range(steps):
                    w = rk4_step(lambda v: -calK_lp(G, v, kind, 1e-10) * ratios(G, v), w, h)
                    w, old = w / w.sum(), r
                    r = ratios(G, w)
                    worst = max(worst, float((r - old).max()))
        out[kind] = {"largest_increase": worst}
    return out


def order_gap(rng, pairs=8, T=2.0, h=0.02):
    least = np.inf
    for G in (gr.triangle_with_leaf(), gr.cycle(5), gr.complete(4), gr.bowtie(), gr.wheel(5), gr.broom(5, 2)):
        walk = SimpleWalk(G)
        for _ in range(pairs):
            u = random_geodesic(G, rng)
            v = u + rng.random() * random_geodesic(G, rng)      # the cone is convex
            gap = v - u
            for n in range(1, round(T / h) + 1):
                u, v = (rk4_step(lambda z: -walk.K(z), z, h) for z in (u, v))
                least = min(least, float(((v - u) / (np.exp(-2 * n * h) * gap)).min()))
    return {"smallest_ratio_to_the_bound": least}


def c6_solution(w0, t):
    """Antipodal differences decay like exp(-3t/2); pair sums carry a factor t."""
    w0 = np.asarray(w0, float)
    anti, s = w0 - np.roll(w0, 3), (w0 + np.roll(w0, 3))[:3]
    beta = np.abs(np.roll(anti, 1) + anti + np.roll(anti, -1))[:3]        # |T_j - T_{j+3}|
    q = np.exp(-1.5 * t)
    total = s.sum() - beta.sum() / 3 * (1 - q)
    pairs = total / 3 + q * (s - s.mean() - t / 2 * (beta - beta.mean()))
    return (np.concatenate([pairs, pairs]) + q * anti) / 2


def c6_check(rng, h=0.005, T=6.0):
    G, err = gr.cycle(6), 0.0
    walk = SimpleWalk(G)
    for _ in range(3):
        w0 = random_geodesic(G, rng)
        w = w0.copy()
        for n in range(1, round(T / h) + 1):
            w = rk4_step(lambda v: -walk.K(v), w, h)
            if n % 100 == 0:
                err = max(err, float(np.abs(w - c6_solution(w0, n * h)).max()))
    return {"max_error_against_integration": err}


def closure(G, w):
    return edge_distances(G, distances(G, w))


def shadowing(rng, starts=4, T=5.0, h=0.02):
    low, high = np.inf, 0.0
    for G in FAMILY:
        walk = SimpleWalk(G)
        for _ in range(starts):
            w = wild(G, rng)
            v, factor = closure(G, w), float(np.prod(ratios(G, w)))
            for _ in range(round(T / h)):
                w, v = (rk4_step(lambda z: -walk.K(z), z, h) for z in (w, v))
                q = closure(G, w) / v
                low, high = min(low, float(q.min())), max(high, float(q.max()) / factor)
    return {"smallest_quotient": low, "largest_quotient_over_factor": high}


def attraction(rng, starts=4, h=0.05):
    out = {}
    for G, T in ((gr.cycle(5), 40), (gr.cycle(6), 25), (gr.sun(4, 3), 60), (gr.broom(4, 2), 45),
                 (gr.broom(6, 2), 80), (gr.cycle_with_leaves(8), 110)):
        limit = trajectory(G, np.ones(G.m), 250, h=0.1, every=2500)[1][-1]
        walk, last, bad, worst = SimpleWalk(G), 0.0, 0, 0.0
        for _ in range(starts):
            w = wild(G, rng, 3.0)
            bad += int((ratios(G, w) > 1 + 1e-9).sum())
            for n in range(1, round(T / h) + 1):
                w = rk4_step(lambda z: -walk.K(z), w, h)
                w = w / w.sum()
                if ratios(G, w).max() > 1 + 1e-9:
                    last = max(last, n * h)
            worst = max(worst, hilbert(w, limit))
        out[G.name] = {"non_geodesic_edges_at_0": bad, "geodesic_after": round(last, 2),
                       "distance_to_limit": f"{worst:.0e}"}
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(20261226)
    out = {}
    for f in (ratios_continuous, ratios_discrete, ratios_other_walks, order_gap, c6_check,
              shadowing, attraction):
        out[f.__name__] = f(rng)
        print(f"{f.__name__}: {out[f.__name__]}")
    (ROOT / "results" / "extensions.json").write_text(json.dumps(out, indent=1) + "\n", encoding="ascii")
