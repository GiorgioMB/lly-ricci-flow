"""Existence, uniqueness, the unicyclic classification, and the closed form."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from existence import (circulant, collapse_is_lumpable, cycle_slack, cycle_with_trees, einstein, iterate,
                       lumpable_partitions)
from llyflow import graphs as gr
from llyflow.closed_form import single_vertex_metric
from llyflow.curvature import calK


@pytest.fixture
def rng():
    random.seed(1)
    return np.random.default_rng(1)


def test_lumpable_partitions():
    assert lumpable_partitions(gr.triangle_with_leaf()) == [[[0], [1, 2], [3]]]
    assert len(lumpable_partitions(gr.cycle(4))) == 2
    assert lumpable_partitions(gr.complete(4))
    for G in (gr.cycle(5), gr.cycle(6), gr.sun(3, 3), gr.sun(4, 3), gr.broom(4, 2),
              gr.Graph(6, [(0, 1), (1, 2), (1, 3), (3, 4), (3, 5)])):
        assert not lumpable_partitions(G)


def test_no_lumpable_partition_gives_a_unique_metric(rng):
    found = 0
    while found < 12:
        G = gr.random_connected(random.randint(4, 6), .5, random.randrange(10 ** 6))
        if not lumpable_partitions(G):
            found += 1
            assert einstein(G, rng)[0] == "unique"


@pytest.mark.parametrize("g,k", [(3, 1), (3, 2), (3, 3), (4, 1), (4, 2), (5, 1), (6, 3)])
def test_unicyclic_classification(g, k, rng):
    for _ in range(3):
        G = cycle_with_trees(g, random.sample(range(g), k), random.randint(k, k + 3))
        kind, w = einstein(G, rng)
        assert kind == ("none" if (g, k) == (3, 1) else "unique")
        if kind == "unique":
            slack = cycle_slack(G, w, g)
            assert abs(slack) < 1e-9 if (g, k) == (3, 2) else slack > 1e-3


def test_only_the_opposite_edge_collapses(rng):
    G = cycle_with_trees(3, [0], 4)
    w, _ = iterate(G, np.ones(G.m))
    assert G.edges[1] == (1, 2) and w[1] < 1e-11 and np.delete(w, 1).min() > 1e-4
    assert collapse_is_lumpable(G, w)


def test_closed_form_agrees_with_the_certificates():
    for q in (2, 3, 4):
        for line in (ROOT / "results" / f"sweep_q{q}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["g"] >= 6:
                kappa, _, unbalanced = single_vertex_metric(gr.broom(r["g"], q), r["g"])
                assert unbalanced and abs(kappa - float(r["kappa"])) < 1e-13


def test_closed_form_on_random_trees(rng):
    kinds = set()
    for _ in range(60):
        g = random.randint(6, 20)
        G = cycle_with_trees(g, [0], random.randint(1, 10))
        kappa, w, unbalanced = single_vertex_metric(G, g)
        kinds.add(unbalanced)
        assert np.abs(calK(G, w) - kappa * w).max() < 1e-13
    assert kinds == {True, False}


def test_spanning_tree_condition_is_needed():
    """Two edge-disjoint spanning trees, no lumpable partition, and a family of Einstein metrics."""
    values = circulant()
    assert values["1.0"] == values["1.25"] == values["1.5"] == 0 < values["1.6"]
