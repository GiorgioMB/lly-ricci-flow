#!/usr/bin/env python3
"""Exact verifier for the certified Einstein metrics on the graphs B_{g,q}.

This is an independent check of results that the paper proves without a computer: the
classification of Einstein metrics on unicyclic graphs and the closed form for trees
attached at one vertex.  The file uses only the Python standard library and exact
rational arithmetic, it rebuilds the graph from (g, q), and it takes nothing else in a
certificate for granted.

What is proved for a graph G when ``verify`` returns
----------------------------------------------------
Fix an edge e = xy, S = N[x] u N[y], and write the objective of the limit-free
formula as  sum_s c_s f(s).  A certificate supplies

  (a) linear forms f_e(s) in w with f_e(x) = 0 and f_e(y) = w_e;
  (b) lambda_ab >= 0 with c_s + sum_b lambda_sb - sum_a lambda_as = 0 for every
      s not in {x, y};  put mu_y = c_y + sum_b lambda_yb - sum_a lambda_ay;
  (c) an a--b path P_ab for each lambda_ab > 0, such that, identically in w,
      l_e(w) := sum_s c_s f_e(s) = mu_y w_e - sum lambda_ab len_w(P_ab).

Let (Aw)_e = -l_e(w).  By (b), (c) and weak duality, K_e(w) >= l_e(w) for EVERY w
in the geodesic cone.  Conversely K_e(w) <= l_e(w) wherever f_e is admissible,
i.e. wherever  len_w(P) >= f_e(a) - f_e(b)  for all a, b in S and all paths P.

The verifier checks (a)-(c), that A is irreducible, and that these inequalities
hold at the Perron vector w* of A.  Hence K(w*) = -A w* = -lambda_1(A) w*, so w* is
an Einstein metric.  It also checks that w* is strictly geodesic.

  mode "interior":  every inequality that is not an identity is strict at w*.
      Then the flow is linear, w' = Aw, near w*.
  mode "interface": some inequalities are equalities at w*, and each of them is
      forced by an automorphism of G.  The certificate names an automorphism
      sigma; the verifier checks that A commutes with it, so w* is invariant, and
      accepts a tie only if its linear form vanishes on invariant vectors.

In both modes w* is the only Einstein metric, up to scaling.  Let v in the cone be
Einstein.  It has the same constant kappa (Theorem B of the paper), so
(A + kappa) v >= -K(v) + kappa v = 0; pairing with the positive left Perron vector of
A gives (A + kappa) v = 0, and v is a multiple of w*.  An Einstein metric outside the
cone would have a metric closure in the cone, hence proportional to w*; since w* is
strictly geodesic, the two agree.

The Perron vector is enclosed as follows.  For v > 0, Collatz--Wielandt gives
lo <= lambda_1(A) <= hi.  Delete index k: M = A without row and column k, c = the
rest of column k.  If lambda_1(M) < lo then (t - M)^{-1} >= 0 for t >= lo, so with
w*_k = 1:  (hi - M) L <= c implies L <= w*, and (lo - M) H >= c implies w* <= H.

Usage:  python verify_certificates.py [files or directories]   (default: certificates/)
"""
import gzip
import json
import sys
import time
from fractions import Fraction as Q
from pathlib import Path


class Reject(Exception):
    """The certificate does not prove the claim."""


def require(condition, message):
    if not condition:
        raise Reject(message)


# ---- linear forms on R^E, stored as {edge index: coefficient} ----------------

def add(form, other, factor=1):
    for i, q in other.items():
        t = form.get(i, 0) + factor * q
        if t:
            form[i] = t
        else:
            form.pop(i, None)
    return form


def read_form(d, m):
    out = {int(i): Q(q) for i, q in d.items()}
    require(all(0 <= i < m for i in out), "edge index out of range")
    return {i: q for i, q in out.items() if q}


# ---- graphs --------------------------------------------------------------------

def broom_edges(g, q):
    """c_1..c_g with c_j = v_{j-1} v_j, then v_0 h, then the q leaves at h."""
    return ([(j - 1, j % g) for j in range(1, g + 1)] + [(0, g)]
            + [(g, g + 1 + i) for i in range(q)])


class Graph:
    def __init__(self, n, edges):
        self.n, self.edges, self.m = n, edges, len(edges)
        self.adj, self.index = [[] for _ in range(n)], {}
        for i, (x, y) in enumerate(edges):
            require(x != y and (x, y) not in self.index, "graph is not simple")
            self.index[x, y] = self.index[y, x] = i
            self.adj[x].append(y)
            self.adj[y].append(x)
        self._paths = {}

    def length(self, path):
        """The linear form len_w(path); also checks that this is a simple path."""
        require(len(set(path)) == len(path) >= 2, "path is not simple")
        steps = list(zip(path, path[1:]))
        require(all(s in self.index for s in steps), "path uses a non-edge")
        return {self.index[s]: Q(1) for s in steps}

    def paths(self, a, b):
        """Length forms of all simple a--b paths."""
        if (a, b) not in self._paths:
            found, path = [], [a]

            def grow(v):
                if v == b:
                    found.append(self.length(path))
                    return
                for u in self.adj[v]:
                    if u not in path:
                        path.append(u)
                        grow(u)
                        path.pop()

            grow(a)
            self._paths[a, b] = found
        return self._paths[a, b]


# ---- the checks ------------------------------------------------------------------

def check_edge(G, e, cert):
    """Check (a)-(c) for one edge.  Returns the row of A and the inequalities."""
    x, y = G.edges[e]
    dx, dy = len(G.adj[x]), len(G.adj[y])
    S = sorted({x, y, *G.adj[x], *G.adj[y]})
    c = {s: Q(s in G.adj[x], dx) - Q(s in G.adj[y], dy) for s in S}
    c[x] -= 1
    c[y] += 1

    f = {int(s): read_form(d, G.m) for s, d in cert["f"].items()}
    require(sorted(f) == S, f"edge {e}: potential not given exactly on S")
    require(f[x] == {} and f[y] == {e: 1}, f"edge {e}: (a) fails")

    net = dict(c)
    dual = {}
    for a, b, value, path in cert["dual"]:
        value = Q(value)
        require(a in f and b in f and a != b and value > 0, f"edge {e}: bad multiplier")
        require(path[0] == a and path[-1] == b, f"edge {e}: path has wrong endpoints")
        net[a] += value
        net[b] -= value
        add(dual, G.length(path), -value)
    require(all(net[s] == 0 for s in S if s not in (x, y)), f"edge {e}: (b) fails")
    add(dual, {e: net[y]})

    primal = {}
    for s in S:
        add(primal, f[s], c[s])
    require(primal == dual, f"edge {e}: (c) fails")

    ineqs = []
    for a in S:
        for b in S:
            if a != b:
                for length in G.paths(a, b):
                    form = add(add(dict(length), f[a], -1), f[b])
                    if form:
                        ineqs.append(form)
    return {i: -q for i, q in primal.items()}, ineqs


def check_irreducible(rows):
    m = len(rows)
    for arcs in ([[j for j in rows[i] if j != i] for i in range(m)],
                 [[i for i in range(m) if i != j and j in rows[i]] for j in range(m)]):
        seen, todo = {0}, [0]
        while todo:
            for j in arcs[todo.pop()]:
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
        require(len(seen) == m, "A is reducible")


def enclose_perron(rows, data):
    """Rational bounds lo <= lambda_1(A) <= hi and L <= w* <= H with w*_k = 1."""
    m, k = len(rows), data["k"]
    scale = Q(1, 10 ** data["digits"])
    v = [Q(int(t)) * scale for t in data["v"]]
    u = [Q(int(t)) * scale for t in data["u"]]
    delta = Q(data["delta"])
    require(len(v) == len(u) == m and 0 <= k < m and v[k] == 1, "bad Perron data")
    others = [i for i in range(m) if i != k]
    require(min(v) > 0 and all(u[i] > 0 for i in others) and u[k] == 0 and delta > 0,
            "Perron data not positive")

    def quotient(vec, i, skip=None):
        return sum(q * vec[j] for j, q in rows[i].items() if j != skip) / vec[i]

    ratios = [quotient(v, i) for i in range(m)]
    lo, hi = min(ratios), max(ratios)
    require(max(quotient(u, i, k) for i in others) < lo, "lambda_1(M) < lo not shown")

    L = [v[i] - delta * u[i] for i in range(m)]
    H = [v[i] + delta * u[i] for i in range(m)]
    require(min(L) > 0, "lower bound not positive")
    for i in others:
        ci = rows[i].get(k, 0)
        ml = sum(q * L[j] for j, q in rows[i].items() if j != k)
        mh = sum(q * H[j] for j, q in rows[i].items() if j != k)
        require(hi * L[i] - ml <= ci, "lower enclosure fails")
        require(lo * H[i] - mh >= ci, "upper enclosure fails")
    return lo, hi, L, H


def lower_bound(form, L, H):
    return sum(q * (L[i] if q > 0 else H[i]) for i, q in form.items())


def check_symmetry(G, sigma, rows):
    """sigma is an automorphism and A commutes with it.  Returns the edge action."""
    require(sorted(sigma) == list(range(G.n)), "sigma is not a permutation")
    act = []
    for x, y in G.edges:
        require((sigma[x], sigma[y]) in G.index, "sigma is not an automorphism")
        act.append(G.index[sigma[x], sigma[y]])
    require(all(rows[act[i]] == {act[j]: q for j, q in rows[i].items()} for i in range(G.m)),
            "A does not commute with sigma")
    return act


def orbit_sum(form, act):
    """Average of a form over the group generated by act, up to a positive factor."""
    out, orbit = {}, form
    while True:
        add(out, orbit)
        orbit = {act[i]: q for i, q in orbit.items()}
        if orbit == form:
            return out


def verify(cert):
    """Raise Reject unless the certificate proves the claim; return a summary."""
    g, q = cert["g"], cert["q"]
    require(isinstance(g, int) and isinstance(q, int) and g >= 4 and q >= 1, "bad (g, q)")
    G = Graph(g + 1 + q, broom_edges(g, q))
    require(len(cert["edges"]) == G.m, "one certificate per edge is needed")

    rows, ineqs = [], []
    for e, ce in enumerate(cert["edges"]):
        row, more = check_edge(G, e, ce)
        rows.append(row)
        ineqs += more
    # A is Metzler by construction; this is only a consistency check.
    require(all(v > 0 for i, r in enumerate(rows) for j, v in r.items() if i != j), "not Metzler")
    check_irreducible(rows)
    lo, hi, L, H = enclose_perron(rows, cert["perron"])

    act = check_symmetry(G, cert["sigma"], rows) if cert.get("sigma") else None
    ties = 0
    for form in ineqs:
        if act is not None and not orbit_sum(form, act):
            ties += 1
        else:
            require(lower_bound(form, L, H) > 0, "an admissibility inequality fails at w*")
    strict = 0
    for e, (x, y) in enumerate(G.edges):
        for length in G.paths(x, y):
            if length != {e: 1}:
                strict += 1
                require(lower_bound(add(dict(length), {e: -1}), L, H) > 0,
                        "w* is not strictly geodesic")

    # Unbalanced: the window c_g, c_1, c_2 around v_0 v_1 is longer than half the cycle.
    window = {i: Q(1 if i in (g - 1, 0, 1) else -1) for i in range(g)}
    require(lower_bound(window, L, H) > 0, "w* is balanced")
    ratio = [sum(b[i] for i in (g - 1, 0, 1)) / sum(b[:g]) for b in (L, H)]
    return {"g": g, "q": q, "mode": "interface" if ties else "interior",
            "kappa": (-hi, -lo), "inequalities": len(ineqs) + strict, "ties": ties,
            "window_ratio": sum(ratio) / 2, "L": L, "H": H, "rows": rows}


# ---- the bound state on the infinite line ------------------------------------------

def verify_lambda_inf(cert):
    """lambda_inf >= bound > phi - 3/2 for one q.

    lambda_inf is the top of the spectrum of the self-adjoint operator R_inf on the
    line with the broom attached at vertex 0, so it is at least the top eigenvalue of
    any finite principal submatrix, hence at least min (Nv)_i / v_i for any v > 0.
    """
    q, half, v = cert["q"], cert["half_window"], [Q(int(t)) for t in cert["v"]]
    # line edges (i, i+1), -half <= i < half; then the edge 0h and q leaves at h
    ends = [(i, i + 1) for i in range(-half, half)] + [(0, "h")] + [("h", ("leaf", i)) for i in range(q)]
    deg = {0: 3, "h": q + 1, **{("leaf", i): 1 for i in range(q)}}
    require(len(v) == len(ends) and min(v) > 0, "bad vector")
    best = None
    for i, (x, y) in enumerate(ends):
        total = -(Q(1, deg.get(x, 2)) + Q(1, deg.get(y, 2))) * v[i]
        for z in (x, y):
            for j, other in enumerate(ends):
                if j != i and z in other:
                    total += Q(1, deg.get(z, 2)) * v[j]
        best = total / v[i] if best is None else min(best, total / v[i])
    bound = Q(cert["bound"])
    require(best >= bound, "Collatz--Wielandt bound fails")
    require((2 * bound + 2) ** 2 > 5, "bound does not exceed phi - 3/2")
    return {"q": q, "bound": bound}


# ---- command line --------------------------------------------------------------------

def load(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="ascii") as fh:
        return json.load(fh)


def main(args):
    roots = [Path(a) for a in args] or [Path(__file__).resolve().parent / "certificates"]
    files = [f for r in roots for f in (sorted(r.glob("*.json*")) if r.is_dir() else [r])]
    if not files:
        print("no certificates found")
        return 1
    bad, start = 0, time.time()
    for f in files:
        try:
            cert = load(f)
            if cert.get("kind") == "lambda_inf":
                r = verify_lambda_inf(cert)
                print(f"OK    {f.name}: q={r['q']}, lambda_inf >= {float(r['bound']):.6f} > phi - 3/2")
            else:
                r = verify(cert)
                lo, hi = r["kappa"]
                print(f"OK    {f.name}: kappa = {float(lo):+.12f} (width {float(hi - lo):.0e}), "
                      f"{r['mode']}, {r['inequalities']} inequalities, {r['ties']} symmetric ties")
        except (Reject, KeyError, ValueError, TypeError, IndexError, ZeroDivisionError) as err:
            bad += 1
            print(f"FAIL  {f.name}: {type(err).__name__}: {err}")
    print(f"{len(files) - bad} of {len(files)} certificates verified in {time.time() - start:.0f} s")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
