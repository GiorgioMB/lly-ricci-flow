"""Lin--Lu--Yau and Ollivier curvature of a weighted graph.

``calK(G, w)`` is the vector kappa_w(e) * d_w(x, y) and ``K(G, w)`` the vector
kappa_w(e) * w_e that drives the flow.  They agree on the geodesic cone.

Two independent routes are implemented.

* ``calK`` solves the optimal transport problem at idleness 1/2, where
  kappa_LLY = 2 kappa_{1/2} (Lemma 2.1 of the paper; for the simple walk also
  Loisel--Romon, Axioms 3 (2014), 119--139, Proposition 2).  For the simple walk
  all masses are multiples of 1/(2 lcm(d_x, d_y)), so this is an assignment
  problem.  The solver has no feasibility tolerance: the result is exact up to
  rounding, also at points where two linear pieces of the flow meet.
* ``calK_lp`` solves the limit-free linear program of the paper with HiGHS.  Its
  default feasibility tolerance is 1e-7.  Close to an interface between linear
  pieces it can return the value of the wrong piece, which is harmless for a
  single value but falsifies convergence rates (see experiments/lp_tolerance.py).
"""
from __future__ import annotations

from math import lcm

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog


def distances(G, w):
    """Shortest-path metric d_w (Floyd--Warshall)."""
    D = np.full((G.n, G.n), np.inf)
    np.fill_diagonal(D, 0.0)
    for (x, y), we in zip(G.edges, w):
        D[x, y] = D[y, x] = we
    for k in range(G.n):
        np.minimum(D, D[:, k, None] + D[None, k, :], out=D)
    return D


def edge_distances(G, D):
    return np.array([D[x, y] for x, y in G.edges])


def is_geodesic(G, w, tol=1e-12):
    w = np.asarray(w, float)
    return bool(np.all(edge_distances(G, distances(G, w)) >= w * (1 - tol)))


def _units(G, x, y, num, den):
    """Expand mu_x and mu_y at idleness num/den into atoms of equal mass."""
    dx, dy = G.deg[x], G.deg[y]
    N = den * lcm(dx, dy)

    def atoms(z, dz):
        lazy = N * num // den
        return [z] * lazy + [u for u in G.adj[z] for _ in range((N - lazy) // dz)]

    return N, atoms(x, dx), atoms(y, dy)


class SimpleWalk:
    """Curvature for the (lazy) simple random walk, at a fixed rational idleness."""

    def __init__(self, G, num=1, den=2):
        self.G, self.alpha = G, num / den
        self._e = [_units(G, x, y, num, den) for x, y in G.edges]
        self._ix = [np.ix_(a, b) for _, a, b in self._e]

    def transport(self, D):
        """The vector of Wasserstein distances W(mu_x, mu_y) over the edges."""
        out = np.empty(self.G.m)
        for i, (N, _, _) in enumerate(self._e):
            C = D[self._ix[i]]
            r, c = linear_sum_assignment(C)
            out[i] = C[r, c].sum() / N
        return out

    def ollivier(self, w):
        """(1 - W/d) * d, i.e. Ollivier curvature times distance."""
        D = distances(self.G, w)
        return edge_distances(self.G, D) - self.transport(D)

    def calK(self, w):
        """LLY curvature times distance.  Needs idleness >= 1/2."""
        assert self.alpha >= 0.5
        return self.ollivier(w) / (1 - self.alpha)

    def K(self, w):
        """LLY curvature times length: the right-hand side of the flow is -K."""
        w = np.asarray(w, float)
        D = distances(self.G, w)
        d = edge_distances(self.G, D)
        return (d - self.transport(D)) / (1 - self.alpha) * (w / d)


def calK(G, w):
    return SimpleWalk(G).calK(w)


def K(G, w):
    return SimpleWalk(G).K(w)


def kernel(G, w, kind):
    """Transition probabilities p_w(x, .): 'simple', 'inverse' (1/w) or 'weight' (w)."""
    P = np.zeros((G.n, G.n))
    f = {"simple": lambda t: 1.0, "inverse": lambda t: 1.0 / t, "weight": lambda t: t}[kind]
    for (x, y), we in zip(G.edges, w):
        P[x, y] = P[y, x] = f(we)
    return P / P.sum(axis=1, keepdims=True)


def calK_lp(G, w, kind="simple", tol=None, edges=None):
    """The limit-free linear program of the paper, for any of the three walks."""
    D, P = distances(G, w), kernel(G, w, kind)
    opt = {} if tol is None else {
        "primal_feasibility_tolerance": tol, "dual_feasibility_tolerance": tol}
    out = []
    for i in range(G.m) if edges is None else edges:
        x, y = G.edges[i]
        S = G.ball(x, y)
        c = P[x, S] - P[y, S]
        c[S.index(x)] -= 1.0
        c[S.index(y)] += 1.0
        A, b = [], []
        for i1, a in enumerate(S):
            for i2, s in enumerate(S):
                if i1 != i2:
                    row = np.zeros(len(S))
                    row[i1], row[i2] = 1.0, -1.0
                    A.append(row)
                    b.append(D[a, s])
        bounds = [(None, None)] * len(S)
        bounds[S.index(x)] = (0.0, 0.0)
        bounds[S.index(y)] = (D[x, y], D[x, y])
        r = linprog(c, A_ub=np.array(A), b_ub=b, bounds=bounds, method="highs", options=opt)
        if not r.success:
            raise RuntimeError(r.message)
        out.append(r.fun)
    return np.array(out)


# ---- closed formulas proved in the paper ---------------------------------

def tree_matrix(G):
    """The Ricci matrix R_G: the local tree formula, on any graph."""
    R = np.zeros((G.m, G.m))
    for i, (x, y) in enumerate(G.edges):
        R[i, i] = -(1 / G.deg[x] + 1 / G.deg[y])
        for z in (x, y):
            for u in G.adj[z]:
                j = G.index[z, u]
                if j != i:
                    R[i, j] += 1 / G.deg[z]
    return R


def windows(g, a):
    """The three-edge windows T_1, ..., T_g of a cycle weighting a."""
    a = np.asarray(a, float)
    return np.roll(a, 1) + a + np.roll(a, -1)


def sun_formula(g, d, w):
    """Curvature-length vector of S_{g,d} on the geodesic cone."""
    w = np.asarray(w, float)
    a, leaves = w[:g], w[g:].reshape(g, d - 2) if d > 2 else np.zeros((g, 0))
    B, T, L = leaves.sum(axis=1), windows(g, a), a.sum()
    Dj = np.zeros(g) if g == 3 else np.minimum(T, L - T)
    cyc = (3 * a - Dj - B - np.roll(B, -1)) / d          # c_j = v_{j-1} v_j
    # vertex v_i lies on c_i (index i-1) and c_{i+1} (index i)
    S = np.roll(a, 1) + a + B
    return np.concatenate([cyc, ((1 + 2 / d) * leaves - S[:, None] / d).ravel()])


def pendant_triangle_formula(w):
    a, b, c, l = w
    return np.array([4 * a / 3 - c / 6 - l / 3, 1.5 * b, 4 * c / 3 - a / 6 - l / 3,
                     4 * l / 3 - (a + c) / 3])


def central_jacobian(walk, w, h=1e-4):
    """Central difference quotient of -K at w; exact up to rounding, as K is piecewise linear.

    The step is h times the coordinate, since edges far from a defect are exponentially short.

    Inside a linear piece this is the matrix A of the flow.  At the symmetric interface
    points of the paper (C_6, S_{6,d}, B_{4,q}, B_{6,q}) it is the mean of the adjacent
    pieces.  There the flow reads D = min(p, p') = (p + p')/2 - |p - p'|/2 with p - p'
    antisymmetric under an involution.  The antisymmetric part evolves linearly on its own
    and enters the symmetric part only as the forcing |p - p'|, so the convergence rate is
    the spectral gap of this mean matrix (up to a factor t if two rates coincide).
    """
    w = np.asarray(w, float)
    return np.column_stack([(walk.K(w - h * d) - walk.K(w + h * d)) / (2 * h * d.sum()) for d in np.diag(w)])


def spectral_gap(A):
    ev = np.sort(np.linalg.eigvals(A).real)[::-1]
    return float(ev[0] - ev[1])
