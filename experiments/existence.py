#!/usr/bin/env python3
"""Checks of the existence and uniqueness theorems on random graphs.

1. General graphs with at most 7 vertices.  All partitions of the vertex set are tested for
   lumpability, and Einstein metrics are sought by iterating w -> w + T(w) from two random starts.
2. Graphs without an Einstein metric: the edges that collapse are the edges inside the classes of
   a lumpable partition.
3. Unicyclic graphs: existence, uniqueness, and whether the metric is strictly geodesic.
4. The closed form for trees attached at one vertex of a cycle.
5. The circulant graph on Z/23 with steps 1 and 5, where the Einstein metric is not unique.

Writes results/existence.json.  Usage:  python experiments/existence.py
"""
import json
import random
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llyflow.closed_form import single_vertex_metric
from llyflow.curvature import SimpleWalk, calK, distances, edge_distances
from llyflow.flow import hilbert
from llyflow.graphs import Graph, cycle_edges, random_connected


# ---- lumpable partitions --------------------------------------------------------------

def partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in partitions(rest):
        yield [[first]] + p
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]


def is_connected(G, block):
    block = set(block)
    seen, todo = {min(block)}, [min(block)]
    while todo:
        for u in G.adj[todo.pop()]:
            if u in block and u not in seen:
                seen.add(u)
                todo.append(u)
    return seen == block


def is_lumpable(G, partition):
    label = {v: i for i, block in enumerate(partition) for v in block}

    def profile(x):
        c = Counter(label[u] for u in G.adj[x])
        return {i: Fraction(k, G.deg[x]) for i, k in c.items()}

    return all(profile(x) == profile(block[0]) for block in partition for x in block)


def lumpable_partitions(G):
    """All nontrivial connected lumpable partitions."""
    return [p for p in partitions(list(range(G.n)))
            if 1 < len(p) < G.n and all(is_connected(G, b) for b in p) and is_lumpable(G, p)]


# ---- Einstein metrics by iteration --------------------------------------------------------

def iterate(G, w, steps=6000, floor=1e-12):
    """Iterate w -> w + T(w) in the geodesic cone.  Returns (lengths, T(w)/w)."""
    walk = SimpleWalk(G)
    transport = lambda v: walk.transport(distances(G, v))
    w = edge_distances(G, distances(G, w))
    w = w / w.sum()
    for k in range(steps):
        v = w + transport(w)
        v /= v.sum()
        done = v.min() < floor or (k % 50 == 0 and np.abs(np.log(v / w)).max() < 1e-14)
        w = v
        if done:                                   # an edge has collapsed, or w is a fixed point
            break
    return w, transport(w) / w


def einstein(G, rng):
    """'none', 'unique' or 'several', judged from two random starts, and one limit."""
    (w, r), (w2, _) = (iterate(G, np.exp(rng.uniform(-1.5, 1.5, G.m))) for _ in range(2))
    if w.min() < 1e-9 or np.ptp(r) > 1e-7:
        return "none", w
    return ("unique" if hilbert(w, w2) < 1e-6 else "several"), w


def cycle_with_trees(g, roots, vertices):
    """C_g with random trees at the given cycle vertices, using at least len(roots) new vertices."""
    edges, n, inside = cycle_edges(g), g, list(roots)
    for i in range(vertices):
        edges.append((roots[i] if i < len(roots) else random.choice(inside), n))
        inside.append(n)
        n += 1
    return Graph(n, edges)


def cycle_slack(G, w, g):
    """The least excess of a complementary arc over a cycle edge, relative to the cycle length."""
    L = w[:g].sum()
    return float((L - 2 * w[:g]).min() / L)


def general_graphs(rng, per_size=60):
    table = Counter()
    for n in (4, 5, 6, 7):
        for _ in range(per_size):
            G = random_connected(n, random.choice([.3, .45, .6, .75]), random.randrange(10 ** 9))
            lump = "lumpable" if lumpable_partitions(G) else "not lumpable"
            size = "|E|<=2|V|-3" if G.m <= 2 * n - 3 else "|E|>2|V|-3"
            table[f"{lump}, {size}: {einstein(G, rng)[0]}"] += 1
    return dict(sorted(table.items()))


def collapsed_edges(G, w):
    """The edges below the largest gap between consecutive lengths on a logarithmic scale."""
    s = np.maximum(np.sort(w), 1e-300)
    cut = s[int(np.argmax(np.log(s[1:] / s[:-1])))]
    return [e for e in range(G.m) if w[e] <= cut]


def collapse_is_lumpable(G, w):
    collapsed, label = collapsed_edges(G, w), list(range(G.n))
    for e in collapsed:
        a, b = (label[v] for v in G.edges[e])
        label = [a if x == b else x for x in label]
    classes = [[v for v in range(G.n) if label[v] == c] for c in sorted(set(label))]
    inside = [e for e, (x, y) in enumerate(G.edges) if label[x] == label[y]]
    return 1 < len(classes) < G.n and is_lumpable(G, classes) and inside == collapsed


def collapse(rng, graphs=60):
    seen = good = 0
    while seen < graphs:
        G = random_connected(random.randint(4, 7), random.choice([.3, .45, .6, .75]), random.randrange(10 ** 9))
        if einstein(G, rng)[0] == "none":
            seen += 1
            w, _ = iterate(G, np.exp(rng.uniform(-1, 1, G.m)), steps=20000, floor=1e-200)
            good += collapse_is_lumpable(G, w)
    return {"graphs": seen, "collapse along a lumpable partition": good}


def unicyclic_graphs(rng, per_case=12):
    out = {}
    for g in (3, 4, 5, 6, 7):
        for k in range(1, min(g, 4) + 1):
            kinds, slack = Counter(), 1.0
            for _ in range(per_case):
                G = cycle_with_trees(g, random.sample(range(g), k), random.randint(k, k + 5))
                kind, w = einstein(G, rng)
                kinds[kind] += 1
                slack = min(slack, cycle_slack(G, w, g))
            out[f"g={g}, k={k}"] = {"einstein": dict(kinds), "smallest_slack": round(slack, 6) + 0.0}
    return out


def closed_form(trials=400):
    worst, balanced = 0.0, 0
    for _ in range(trials):
        g = random.randint(6, 25)
        G = cycle_with_trees(g, [0], random.randint(1, 12))
        kappa, w, unbalanced = single_vertex_metric(G, g)
        worst = max(worst, float(np.abs(calK(G, w) - kappa * w).max()))
        balanced += not unbalanced
    return {"graphs": trials, "balanced": balanced, "unbalanced": trials - balanced,
            "largest_error": f"{worst:.0e}"}


def circulant():
    """Lengths 1 on the edges x, x+1 and b on the edges x, x+5 of Z/23."""
    N = 23
    G = Graph(N, sorted({tuple(sorted((i, (i + s) % N))) for i in range(N) for s in (1, 5)}))
    out = {}
    for b in (1.0, 1.25, 1.5, 1.6):
        w = np.array([1.0 if (y - x) % N in (1, N - 1) else b for x, y in G.edges])
        assert np.allclose(edge_distances(G, distances(G, w)), w)
        out[str(b)] = round(float(np.abs(calK(G, w)).max()), 12)
    return out


if __name__ == "__main__":
    random.seed(5)
    rng = np.random.default_rng(5)
    results = {}
    experiments = {
        "general graphs": lambda: general_graphs(rng), "collapse": lambda: collapse(rng),
        "unicyclic graphs": lambda: unicyclic_graphs(rng), "closed form": closed_form,
        "circulant: largest |K|": circulant}
    for name, f in experiments.items():
        results[name] = f()
        print(name)
        for key, value in results[name].items():
            print(f"   {key}: {value}")
    (ROOT / "results" / "existence.json").write_text(json.dumps(results, indent=1) + "\n", encoding="ascii")
