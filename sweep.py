#!/usr/bin/env python3
"""Certify the Einstein metrics on B_{g,q} for all 4 <= g <= 60 and q = 2, 3, 4.

Writes one certificate per graph to certificates/ and one line per graph to
results/sweep_q{2,3,4}.jsonl.  Usage:  python sweep.py [--gmax 60] [--q 2 3 4]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from certify import certify, dense, perron, save
from llyflow.curvature import SimpleWalk, calK, central_jacobian, spectral_gap, tree_matrix, windows
from llyflow.graphs import broom

ROOT = Path(__file__).resolve().parent


def record(g, q, info):
    G = broom(g, q)
    w = np.array([float(a + b) / 2 for a, b in zip(info["L"], info["H"])])
    lo, hi = info["kappa"]
    p = perron(tree_matrix(G))[1][:g]
    # independent floating-point check, by optimal transport, that w is Einstein
    residual = np.abs(calK(G, w) / w - float(lo)).max()
    return {
        "g": g, "q": q, "mode": info["mode"], "kappa": f"{float(lo):.15f}",
        "kappa_width": f"{float(hi - lo):.0e}",
        "window_einstein": round(float(max(windows(g, w[:g])) / w[:g].sum()), 6),
        "window_perron": round(float(max(windows(g, p)) / p.sum()), 6),
        # convergence rate (floating point); at an interface see central_jacobian
        "gap": round(spectral_gap(dense(info["rows"]) if info["mode"] == "interior"
                                  else central_jacobian(SimpleWalk(G), w)), 6),
        "inequalities": info["inequalities"], "symmetric_ties": info["ties"],
        "rounds": info["rounds"], "transport_residual": f"{residual:.0e}"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gmin", type=int, default=4)
    ap.add_argument("--gmax", type=int, default=60)
    ap.add_argument("--q", type=int, nargs="+", default=[2, 3, 4])
    a = ap.parse_args()
    for q in a.q:
        lines, start = [], time.time()
        for g in range(a.gmin, a.gmax + 1):
            cert, info = certify(g, q)
            # B_{12,2} is kept uncompressed so that it can be read directly
            save(cert, ROOT / "certificates" / (f"B_{g:02d}_{q}.json" + ("" if (g, q) == (12, 2) else ".gz")))
            lines.append(record(g, q, info))
        out = ROOT / "results" / f"sweep_q{q}.jsonl"
        kept = [json.loads(t) for t in out.read_text().splitlines()] if out.exists() else []
        table = {r["g"]: r for r in kept + lines}         # a partial run keeps the other rows
        out.write_text("".join(json.dumps(table[g]) + "\n" for g in sorted(table)), encoding="ascii")
        worst = max(float(r["transport_residual"]) for r in lines)
        print(f"q={q}: {len(lines)} graphs certified, g = {a.gmin}..{a.gmax}, "
              f"rounds <= {max(r['rounds'] for r in lines)}, transport residual <= {worst:.0e}, "
              f"{time.time() - start:.0f} s")
