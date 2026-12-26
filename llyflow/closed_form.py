"""The Einstein metric of a cycle with trees attached at a single vertex, in closed form.

The graph must have the cycle edges c_1, ..., c_g first, in this order, with g >= 6 and all trees
attached at vertex 0.  With lambda = -kappa and mu + 1/mu = 2 (1 + lambda), the cycle lengths are
mu^(j-1) + mu^(g-j), the lengths off the cycle solve a linear system, and lambda is the zero of one
scalar function.
"""
from __future__ import annotations

import numpy as np

from .curvature import tree_matrix


def _pieces(G, g):
    R = tree_matrix(G)
    D = G.deg[0]
    M = R[g:, g:]
    b = np.array([2 / D if 0 in e else 0.0 for e in G.edges[g:]])
    return R, M, b, D


def _state(G, g, lam):
    """The scalar function at lambda, the argument of its maximum, and the lengths."""
    _, M, b, D = _pieces(G, g)
    t = np.linalg.solve(lam * np.eye(len(M)) - M, b)
    H = t[b > 0].sum()
    mu = 1 + lam + np.sqrt((1 + lam) ** 2 - 1)
    j = np.arange(1, g + 1)
    a = mu ** (j - 1.0 - (g - 1)) + mu ** (1.0 - j)          # scaled by mu^-(g-1)
    r = a[1] / a[0]
    excess = 2 + 2 * r - (1 - r) / lam                         # (2 T_1 - L) / a_1
    value = lam + (1 - r) / 2 - H / D + max(0.0, excess) / D
    return value, excess, np.concatenate([a, a[0] * t])


def single_vertex_metric(G, g):
    """Returns (kappa, lengths of total 1, unbalanced?)."""
    R, M, _, _ = _pieces(G, g)
    lo = max(0.0, float(np.linalg.eigvals(M).real.max()))
    hi = float(np.linalg.eigvals(R).real.max())
    a, b = lo + 1e-13 * max(1.0, lo), hi
    for _ in range(200):
        c = (a + b) / 2
        if _state(G, g, c)[0] < 0:
            a = c
        else:
            b = c
    _, excess, w = _state(G, g, b)
    return -b, w / w.sum(), excess > 1e-9
