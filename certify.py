#!/usr/bin/env python3
"""Propose certificates for Einstein metrics on B_{g,q}, then verify them exactly.

Nothing here is trusted.  Floating point finds the active transport plan, the
active shortest paths and the Perron vector; ``verify_certificates.verify`` then
checks the result in rational arithmetic and has the last word.

Usage:  python certify.py G Q [-o FILE]      e.g.  python certify.py 12 2
"""
import argparse
import gzip
import json
from fractions import Fraction as Q
from math import lcm
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import verify_certificates as exact
from llyflow.curvature import distances, tree_matrix
from llyflow.graphs import broom

DIGITS, DELTA, TOL = 60, Q(1, 10 ** 45), 1e-9


def perron(A):
    """Top eigenvalue and positive eigenvector of an irreducible Metzler matrix."""
    vals, vecs = np.linalg.eig(A)
    i = int(np.argmax(vals.real))
    return float(vals[i].real), np.abs(vecs[:, i].real)


# ---- one edge ----------------------------------------------------------------------

def shortest_paths(G, S, w):
    """For a != b in S: (length, path), with the same path in both directions."""
    out = {}
    for a in S:
        for b in S:
            if a < b:
                P = [(sum(w[i] for i in G.path_edges(p)), p) for p in G.simple_paths(a, b)]
                best = min(t for t, _ in P)
                t, p = min((q for q in P if q[0] <= best + TOL), key=lambda q: q[1])
                out[a, b], out[b, a] = (t, p), (t, p[::-1])
    return out


def edge_certificate(G, e, w, D):
    """An optimal plan at idleness 1/2 (the multipliers) and a potential (the forms)."""
    x, y = G.edges[e]
    dx, dy, S = G.deg[x], G.deg[y], G.ball(x, y)
    n = lcm(dx, dy)
    src = [x] * n + [u for u in G.adj[x] for _ in range(n // dx)]
    dst = [y] * n + [u for u in G.adj[y] for _ in range(n // dy)]
    r, c = linear_sum_assignment(D[np.ix_(src, dst)])
    lam = {}
    for i, j in zip(r, c):
        a, b = dst[j], src[i]
        if a != b and (a, b) != (y, x):
            lam[a, b] = lam.get((a, b), 0) + Q(1, n)

    short = shortest_paths(G, S, w)
    form = lambda p: {i: Q(1) for i in G.path_edges(p)}
    # bound[a, b] = (value, form):  f(a) - f(b) <= value.  Mass moves along tight pairs.
    bound = {ab: (t, form(p)) for ab, (t, p) in short.items()}
    tight = {(a, b): form(short[a, b][1]) for a, b in lam}
    tight[y, x] = {e: Q(1)}
    for (a, b), ell in tight.items():
        bound[b, a] = (-sum(w[i] for i in ell), {i: -q for i, q in ell.items()})
    for k in S:
        for a in S:
            for b in S:
                if len({a, b, k}) == 3:
                    t = bound[a, k][0] + bound[k, b][0]
                    if t < bound[a, b][0] - TOL:
                        bound[a, b] = (t, exact.add(dict(bound[a, k][1]), bound[k, b][1]))

    f, val = {x: {}}, {x: 0.0}

    def spread(s):
        """Propagate the potential exactly along tight pairs."""
        for (a, b), ell in tight.items():
            for new, old, sign in ((a, b, 1), (b, a, -1)):
                if old == s and new not in f:
                    f[new] = exact.add(dict(f[s]), ell, sign)
                    val[new] = float(sum(q * w[i] for i, q in f[new].items()))
                    spread(new)

    spread(x)
    for s in S:
        if s not in f:   # a component without mass exchange: take the middle of its range
            hi = min(((val[t] + bound[s, t][0], t) for t in f))
            lo = max(((val[t] - bound[t, s][0], t) for t in f))
            up = exact.add(dict(f[hi[1]]), bound[s, hi[1]][1])
            dn = exact.add(dict(f[lo[1]]), bound[lo[1], s][1], -1)
            mid = up if hi[0] - lo[0] < TOL else {
                i: (up.get(i, 0) + dn.get(i, 0)) / 2 for i in {*up, *dn}}
            f[s] = {i: q for i, q in mid.items() if q}
            val[s] = float(sum(q * w[i] for i, q in f[s].items()))
            spread(s)
    return {"f": f, "dual": [(a, b, q, short[a, b][1]) for (a, b), q in sorted(lam.items())]}


def transport(G, e, cert, sigma):
    """The image of a certificate for edge e under an automorphism."""
    x, y = G.edges[e]
    act = [G.index[sigma[a], sigma[b]] for a, b in G.edges]
    e2 = act[e]
    f = {sigma[s]: {act[i]: q for i, q in d.items()} for s, d in cert["f"].items()}
    dual = [(sigma[a], sigma[b], q, [sigma[v] for v in p]) for a, b, q, p in cert["dual"]]
    if G.edges[e2] != (sigma[x], sigma[y]):          # orientation reversed: f -> w_e - f
        f = {s: exact.add({e2: Q(1)}, d, -1) for s, d in f.items()}
        dual = [(b, a, q, p[::-1]) for a, b, q, p in dual]
    return e2, {"f": f, "dual": dual}


def propose(G, w, sigma=None):
    D, certs = distances(G, w), {}
    for e in range(G.m):
        if e not in certs:
            certs[e] = edge_certificate(G, e, w, D)
            if sigma is not None:
                e2, image = transport(G, e, certs[e], sigma)
                certs.setdefault(e2, image)
    return [certs[e] for e in range(G.m)]


# ---- the Perron vector to high precision ----------------------------------------------

def polish(rows, w, lam, k):
    """Newton steps with a double-precision Jacobian and exact residuals."""
    m, one = len(rows), 10 ** DIGITS
    A = np.zeros((m, m))
    for i, r in enumerate(rows):
        for j, q in r.items():
            A[i, j] = float(q)
    w = w / w[k]
    J = A - lam * np.eye(m)
    J[:, k] = -w                                     # unknowns: w_i (i != k) and lambda
    W, lamx = [Q(round(t * 1e15), 10 ** 15) for t in w], Q(round(lam * 1e15), 10 ** 15)
    W[k] = Q(1)
    for _ in range(6):
        res = [float(sum(q * W[j] for j, q in r.items()) - lamx * W[i]) for i, r in enumerate(rows)]
        step = np.linalg.solve(J, res)
        W = [Q(round((W[i] - Q(step[i])) * one), one) if i != k else Q(1) for i in range(m)]
        lamx = Q(round((lamx - Q(step[k])) * one), one)
    # u = (t - M)^{-1} 1 with lambda_1(M) < t < lambda_1(A):  u > 0 and (Mu)_i / u_i < t.
    # (The Perron vector of M would do only if M is irreducible, which can fail.)
    keep = [i for i in range(m) if i != k]
    M = A[np.ix_(keep, keep)]
    t = (np.linalg.eigvals(M).real.max() + lam) / 2
    u = np.zeros(m)
    u[keep] = np.linalg.solve(t * np.eye(m - 1) - M, np.ones(m - 1))
    return {"k": k, "digits": DIGITS, "delta": str(DELTA), "v": [str(int(t * one)) for t in W],
            "u": [str(round(t / u.max() * 1e12) * 10 ** (DIGITS - 12)) for t in u]}


def dense(rows):
    A = np.zeros((len(rows), len(rows)))
    for i, r in enumerate(rows):
        for j, q in r.items():
            A[i, j] = float(q)
    return A


def reflection(g, q):
    """The reflection of B_{g,q} fixing v_0, h and the leaves."""
    return [-i % g for i in range(g)] + list(range(g, g + 1 + q))


def assemble(g, q, w, sigma=None):
    """The certificate read off at the point w, with the Perron data of its matrix A."""
    G = broom(g, q)
    certs = propose(G, w / w.sum(), sigma)
    out = {"g": g, "q": q, "edges": [
        {"f": {str(s): {str(i): str(c) for i, c in sorted(d.items())} for s, d in sorted(ce["f"].items())},
         "dual": [[a, b, str(c), p] for a, b, c, p in ce["dual"]]} for ce in certs]}
    if sigma:
        out["sigma"] = sigma
    checker = exact.Graph(G.n, G.edges)
    rows = [exact.check_edge(checker, e, ce)[0] for e, ce in enumerate(out["edges"])]
    lam, v = perron(dense(rows))
    out["perron"] = polish(rows, v, lam, k=0)
    return out, rows, v


def certify(g, q, max_rounds=20):
    """Policy iteration from the Perron vector of R_G.  Returns (certificate, info)."""
    # The reflection forces ties exactly when v_0 and its antipode are close: g = 4, 6.
    sigma = reflection(g, q) if g in (4, 6) else None
    w, why = perron(tree_matrix(broom(g, q)))[1], None
    for rounds in range(1, max_rounds + 1):
        cert, _, w = assemble(g, q, w, sigma)
        try:
            return cert, {**exact.verify(cert), "rounds": rounds}
        except exact.Reject as err:
            why = err
    raise RuntimeError(f"B_{g},{q}: no certificate in {max_rounds} rounds ({why})")


def save(cert, path):
    text = json.dumps(cert, separators=(",", ":"))
    path = Path(path)
    if path.suffix == ".gz":
        with open(path, "wb") as raw, gzip.GzipFile("", "wb", 9, raw, mtime=0) as fh:
            fh.write(text.encode("ascii"))           # no name or time stamp: reproducible bytes
    else:
        path.write_text(text + "\n", encoding="ascii")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("g", type=int)
    ap.add_argument("q", type=int)
    ap.add_argument("-o", "--output", help="write the certificate (.json or .json.gz)")
    a = ap.parse_args()
    cert, info = certify(a.g, a.q)
    lo, hi = info["kappa"]
    print(f"B_{a.g},{a.q}: Einstein constant {float(lo):+.12f} (width {float(hi - lo):.0e}), "
          f"{info['mode']}, {info['inequalities']} inequalities, {info['ties']} symmetric ties, "
          f"round {info['rounds']}")
    if a.output:
        save(cert, a.output)
