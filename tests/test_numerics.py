"""Fast checks of the floating-point code and of the stored results."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from llyflow import graphs as gr
from llyflow.curvature import (SimpleWalk, calK, calK_lp, central_jacobian, distances, edge_distances,
                               pendant_triangle_formula, spectral_gap, sun_formula, tree_matrix)
from llyflow.flow import hilbert, random_geodesic, ratios, rk4_step, trajectory

GRAPHS = [gr.cycle(4), gr.cycle(6), gr.complete(4), gr.bowtie(), gr.wheel(5), gr.broom(6, 2),
          gr.triangle_with_leaf(), gr.petersen()]


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("G", GRAPHS, ids=lambda G: G.name)
def test_transport_agrees_with_linear_program(G, rng):
    for _ in range(3):
        w = np.exp(rng.uniform(-1.5, 1.5, G.m))
        assert np.allclose(calK(G, w), calK_lp(G, w), atol=1e-9)


def least_matching(cost):
    """The least cost of a perfect matching, in integers, by dynamic programming over subsets."""
    best = {0: 0}
    for row in cost:
        new = {}
        for used, value in best.items():
            for j, c in enumerate(row):
                if not used >> j & 1:
                    key = used | 1 << j
                    new[key] = min(new.get(key, value + c), value + c)
        best = new
    return best[(1 << len(cost)) - 1]


@pytest.mark.parametrize("G", [gr.cycle(6), gr.complete(4), gr.petersen(), gr.circulant(23, (1, 5))],
                         ids=lambda G: G.name)
def test_transport_is_exact_for_integer_lengths(G, rng):
    """On a d-regular graph mu_x has mass d/(2d) at x and 1/(2d) at each neighbour."""
    d, w = G.deg[0], rng.integers(1, 20, G.m)
    D = distances(G, w)
    for W, (x, y) in zip(SimpleWalk(G).transport(D), G.edges):
        cost = [[int(D[a, b]) for b in [y] * d + G.adj[y]] for a in [x] * d + G.adj[x]]
        assert W == least_matching(cost) / (2 * d)


def test_complete_graph_has_constant_curvature(rng):
    for n in (3, 4, 5):
        G = gr.complete(n)
        w = np.exp(rng.uniform(-1, 1, G.m))
        assert np.allclose(SimpleWalk(G).K(w) / w, n / (n - 1))


def test_closed_formulas(rng):
    for g, d in ((3, 3), (4, 2), (5, 2), (6, 3), (7, 4)):
        G = gr.sun(g, d)
        w = random_geodesic(G, rng)
        assert np.allclose(calK(G, w), sun_formula(g, d, w))
    G = gr.triangle_with_leaf()
    w = random_geodesic(G, rng)
    assert np.allclose(calK(G, w), pendant_triangle_formula(w))


def test_tree_formula(rng):
    T = gr.Graph(7, [(0, 1), (1, 2), (1, 3), (3, 4), (3, 5), (5, 6)])
    w = np.exp(rng.uniform(-1, 1, T.m))
    assert np.allclose(calK(T, w), -tree_matrix(T) @ w)


@pytest.mark.parametrize("G", GRAPHS, ids=lambda G: G.name)
def test_geodesic_edges_stay_geodesic(G, rng):
    walk, w = SimpleWalk(G), random_geodesic(G, rng)
    for _ in range(100):
        w = rk4_step(lambda v: -walk.K(v), w, 0.05)
        assert np.all(ratios(G, w) <= 1 + 1e-12)


def test_c6_rate_is_three_halves(rng):
    from extensions import c6_solution
    G = gr.cycle(6)
    w0 = random_geodesic(G, rng)
    walk, w = SimpleWalk(G), w0.copy()
    for _ in range(400):
        w = rk4_step(lambda v: -walk.K(v), w, 0.01)
    assert np.allclose(w, c6_solution(w0, 4.0), atol=1e-8)
    assert abs(spectral_gap(central_jacobian(walk, np.ones(6))) - 1.5) < 1e-8


def test_pendant_triangle_collapses():
    _, ws = trajectory(gr.triangle_with_leaf(), [1, 1.2, .6, .5], 40, h=0.05, every=800)
    rho = (np.sqrt(33) - 1) / 4
    assert np.allclose(ws[-1], np.array([1, 0, 1, rho]) / (2 + rho), atol=1e-9)


def test_stored_sweep_is_complete_and_einstein():
    for q in (2, 3, 4):
        rows = [json.loads(t) for t in (ROOT / "results" / f"sweep_q{q}.jsonl").read_text().splitlines()]
        assert [r["g"] for r in rows] == list(range(4, 61))
        for r in rows:
            assert r["mode"] == ("interface" if r["g"] in (4, 6) else "interior")
            assert r["window_einstein"] > .5 and float(r["transport_residual"]) < 1e-12


@pytest.mark.parametrize("g,q", [(4, 2), (6, 3), (9, 4)])
def test_flow_finds_the_certified_metric(g, q, rng):
    """Independent of the certificates: integrate the flow and compare."""
    from convergence import certified
    G = gr.broom(g, q)
    end = trajectory(G, random_geodesic(G, rng), 100, h=0.1, every=1000)[1][-1]
    assert hilbert(end, certified(g, q)) < 1e-9
    k = SimpleWalk(G).K(end) / end
    assert np.ptp(k) < 1e-9
