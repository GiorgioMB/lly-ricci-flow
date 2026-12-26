"""The verifier must accept the shipped certificates and reject corrupted ones."""
import copy
import subprocess
import sys
from fractions import Fraction as Q
from pathlib import Path

import pytest

import verify_certificates as v

ROOT = Path(__file__).resolve().parents[1]
CERTS = ROOT / "certificates"


@pytest.fixture(params=["B_12_2.json", "B_06_2.json.gz", "B_04_3.json.gz"])
def cert(request):
    return v.load(CERTS / request.param)


def rejected(cert):
    try:
        v.verify(cert)
    except v.Reject as err:
        return str(err)
    return None


def test_accepts(cert):
    r = v.verify(cert)
    assert r["mode"] == ("interior" if cert["g"] == 12 else "interface")
    assert r["kappa"][1] - r["kappa"][0] < Q(1, 10 ** 40)


def test_verifier_needs_only_the_standard_library():
    """Runs isolated from site-packages, so numpy and the proposer are unavailable."""
    code = subprocess.run([sys.executable, "-I", "-S", str(ROOT / "verify_certificates.py"),
                           str(CERTS / "B_12_2.json")], capture_output=True, text=True)
    assert code.returncode == 0 and "1 of 1 certificates verified" in code.stdout


def test_wrong_graph(cert):
    bad = copy.deepcopy(cert)
    bad["q"] += 1
    assert rejected(bad)
    bad = copy.deepcopy(cert)
    bad["g"] += 1
    assert rejected(bad)


def test_corrupted_multiplier(cert):
    for e in range(len(cert["edges"])):
        bad = copy.deepcopy(cert)
        bad["edges"][e]["dual"][0][2] = str(Q(bad["edges"][e]["dual"][0][2]) + Q(1, 7))
        assert rejected(bad), e


def test_negative_multiplier(cert):
    bad = copy.deepcopy(cert)
    bad["edges"][0]["dual"][0][2] = "-1/2"
    assert "bad multiplier" in rejected(bad)


def test_corrupted_potential(cert):
    for e, ce in enumerate(cert["edges"]):
        x, y = v.broom_edges(cert["g"], cert["q"])[e]
        for s in ce["f"]:
            bad = copy.deepcopy(cert)
            form = bad["edges"][e]["f"][s]
            form["0"] = str(Q(form.get("0", 0)) + 1)
            assert rejected(bad), (e, s)


def test_dropped_edge(cert):
    bad = copy.deepcopy(cert)
    bad["edges"].pop()
    assert rejected(bad)


def test_fake_path(cert):
    bad = copy.deepcopy(cert)
    path = bad["edges"][0]["dual"][0][3]
    bad["edges"][0]["dual"][0][3] = [path[0], path[-1]] if len(path) > 2 else path + path
    assert rejected(bad)


def test_corrupted_perron_vector(cert):
    one = 10 ** cert["perron"]["digits"]
    for i in range(len(cert["edges"])):
        bad = copy.deepcopy(cert)
        bad["perron"]["v"][i] = str(int(bad["perron"]["v"][i]) + one // 10 ** 6)
        assert rejected(bad), i


def test_ties_need_a_symmetry():
    """Without the automorphism the interface metrics must not be certified."""
    bad = v.load(CERTS / "B_06_2.json.gz")
    del bad["sigma"]
    assert "admissibility" in rejected(bad)
    bad = v.load(CERTS / "B_06_2.json.gz")
    bad["sigma"][0], bad["sigma"][1] = bad["sigma"][1], bad["sigma"][0]
    assert "automorphism" in rejected(bad)


def test_perron_metric_of_bai_is_rejected():
    """At the uniform weighting of B_{12,2} every window is balanced, so the certificate
    read off there has A = R_G and w* = Bai's Perron metric.  Everything is consistent;
    it must fail only because that metric is unbalanced, hence outside the validity cone."""
    np = pytest.importorskip("numpy")
    from certify import assemble, dense
    from llyflow.curvature import tree_matrix
    from llyflow.graphs import broom
    G = broom(12, 2)
    cert, rows, _ = assemble(12, 2, np.ones(G.m))
    assert np.allclose(dense(rows), tree_matrix(G))
    assert rejected(cert) == "an admissibility inequality fails at w*"


def test_lambda_inf():
    for q in (2, 3, 4):
        c = v.load(CERTS / f"lambda_inf_q{q}.json")
        assert v.verify_lambda_inf(c)["bound"] > Q(1181, 10000)
        c["bound"] = str(Q(c["bound"]) + Q(1, 10 ** 5))
        with pytest.raises(v.Reject):
            v.verify_lambda_inf(c)
