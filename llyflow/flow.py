"""Integration of the flow w' = -K(w) and the Hilbert metric."""
from __future__ import annotations

import numpy as np

from .curvature import SimpleWalk, distances, edge_distances


def hilbert(u, v):
    r = np.log(np.asarray(u, float)) - np.log(np.asarray(v, float))
    return float(r.max() - r.min())


def rk4_step(f, w, h):
    k1 = f(w)
    k2 = f(w + h / 2 * k1)
    k3 = f(w + h / 2 * k2)
    k4 = f(w + h * k3)
    return w + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def trajectory(G, w0, T, h=0.05, field=None, every=1):
    """Projective trajectory: times and normalized lengths.

    The unnormalized flow is integrated and rescaled to total length one after each
    step.  The flow is homogeneous of degree one, so this is the normalized flow.
    ``field`` is the vector field; the default is -K for the simple random walk.
    """
    if field is None:
        walk = SimpleWalk(G)
        field = lambda w: -walk.K(w)
    w = np.asarray(w0, float) / np.sum(w0)
    ts, ws = [0.0], [w]
    for n in range(1, round(T / h) + 1):
        w = rk4_step(field, w, h)
        w = w / w.sum()
        if n % every == 0:
            ts.append(n * h)
            ws.append(w)
    return np.array(ts), np.array(ws)


def ratios(G, w):
    """w_e / d_w(x, y) >= 1 for every edge; equal to 1 iff the edge is geodesic."""
    return np.asarray(w, float) / edge_distances(G, distances(G, w))


def random_geodesic(G, rng, spread=1.5):
    """Metric closure of a log-uniform random weighting: a point of the geodesic cone."""
    w = np.exp(rng.uniform(-spread, spread, G.m))
    return edge_distances(G, distances(G, w))


def fitted_rate(ts, ds, floor=1e-12, count=8):
    """Least-squares exponential rate over the last ``count`` values above ``floor``."""
    ok = [i for i, d in enumerate(ds) if d > floor]
    i = ok[-count:]
    return -float(np.polyfit(np.asarray(ts)[i], np.log(np.asarray(ds)[i]), 1)[0])
