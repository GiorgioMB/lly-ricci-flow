"""Finite simple graphs with a fixed edge order, and the families of the paper."""
from __future__ import annotations

import random
from itertools import combinations


class Graph:
    """A finite simple graph.  ``edges[i] = (x, y)`` fixes the order of R^E."""

    def __init__(self, n, edges, name=""):
        self.n = n
        self.edges = [tuple(e) for e in edges]
        self.name = name
        self.m = len(self.edges)
        self.adj = [[] for _ in range(n)]
        self.index = {}
        for i, (x, y) in enumerate(self.edges):
            if x == y or (x, y) in self.index:
                raise ValueError(f"not a simple graph: edge {(x, y)}")
            self.index[x, y] = self.index[y, x] = i
            self.adj[x].append(y)
            self.adj[y].append(x)
        self.deg = [len(a) for a in self.adj]

    def ball(self, x, y):
        """S = N[x] u N[y], in increasing order."""
        return sorted({x, y, *self.adj[x], *self.adj[y]})

    def simple_paths(self, a, b):
        """All simple a--b paths, as vertex lists."""
        out, path, used = [], [a], {a}

        def grow(v):
            if v == b:
                out.append(list(path))
                return
            for u in self.adj[v]:
                if u not in used:
                    used.add(u)
                    path.append(u)
                    grow(u)
                    path.pop()
                    used.discard(u)

        grow(a)
        return out

    def path_edges(self, path):
        return [self.index[u, v] for u, v in zip(path, path[1:])]

    def is_connected(self):
        seen, todo = {0}, [0]
        while todo:
            for u in self.adj[todo.pop()]:
                if u not in seen:
                    seen.add(u)
                    todo.append(u)
        return len(seen) == self.n


def cycle_edges(g):
    """c_1, ..., c_g with c_j = v_{j-1} v_j (indices modulo g)."""
    return [(j - 1, j % g) for j in range(1, g + 1)]


def cycle(g):
    return Graph(g, cycle_edges(g), f"C{g}")


def sun(g, d):
    """S_{g,d}: C_g with d-2 pendant leaves at every cycle vertex."""
    edges, n = cycle_edges(g), g
    for v in range(g):
        for _ in range(d - 2):
            edges.append((v, n))
            n += 1
    return Graph(n, edges, f"S_{g}_{d}")


def cycle_with_leaves(g, at=(0,)):
    edges, n = cycle_edges(g), g
    for v in at:
        edges.append((v, n))
        n += 1
    return Graph(n, edges, f"C{g}+leaves{tuple(at)}")


def broom(g, q):
    """B_{g,q}: C_g, a vertex h joined to v_0, and q leaves at h."""
    h = g
    edges = cycle_edges(g) + [(0, h)] + [(h, g + 1 + i) for i in range(q)]
    return Graph(g + 1 + q, edges, f"B_{g}_{q}")


def triangle_with_leaf():
    """Edge order 01, 12, 02, 03, as in the theorem on the pendant triangle."""
    return Graph(4, [(0, 1), (1, 2), (0, 2), (0, 3)], "triangle+leaf")


def complete(n):
    return Graph(n, list(combinations(range(n), 2)), f"K{n}")


def k4_minus_edge():
    return Graph(4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)], "K4-e")


def bowtie():
    return Graph(5, [(0, 1), (0, 2), (1, 2), (0, 3), (0, 4), (3, 4)], "bowtie")


def wheel(k):
    """W_k: a hub joined to every vertex of C_k."""
    return Graph(k + 1, cycle_edges(k) + [(v, k) for v in range(k)], f"W{k}")


def circulant(n, steps):
    """The graph on Z/n with x ~ x + s and x ~ x - s for every step s."""
    edges = {tuple(sorted((x, (x + s) % n))) for x in range(n) for s in steps}
    return Graph(n, sorted(edges), f"Z/{n}{tuple(steps)}")


def petersen():
    e = [(i, (i + 1) % 5) for i in range(5)]
    e += [(i, i + 5) for i in range(5)]
    e += [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    return Graph(10, e, "Petersen")


def random_connected(n, p, seed):
    rng = random.Random(seed)
    while True:
        g = Graph(n, [e for e in combinations(range(n), 2) if rng.random() < p], f"G({n},{p})")
        if g.m and g.is_connected():
            return g
