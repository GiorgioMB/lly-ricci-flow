#!/usr/bin/env python3
"""Why the flow is not integrated with a linear-programming solver.

At the uniform metric on C_6 every edge lies on an interface between linear pieces.
Once the distance to the limit is below the feasibility tolerance of the LP solver, the
solver returns the value of a wrong piece, and the trajectory follows that piece: the
curve of d_H bends at the tolerance and continues with the false rate 1/2.  The true
rate is 3/2.  Usage:  python experiments/lp_tolerance.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llyflow.curvature import calK_lp
from llyflow.flow import fitted_rate, hilbert, random_geodesic, trajectory
from llyflow.graphs import cycle

if __name__ == "__main__":
    G = cycle(6)
    w0 = random_geodesic(G, np.random.default_rng(3))
    for name, field in (("transport, no tolerance", None),
                        ("HiGHS, default tolerance 1e-7", lambda w: -calK_lp(G, w)),
                        ("HiGHS, tolerance 1e-10", lambda w: -calK_lp(G, w, tol=1e-10))):
        ts, ws = trajectory(G, w0, 22, h=0.1, field=field, every=10)
        d = [hilbert(w, np.ones(6)) for w in ws]
        print(f"{name:30s} rate on 5..10: {fitted_rate(ts[:11], d[:11], count=6):.2f}   "
              f"rate on 17..22: {fitted_rate(ts, d, 1e-16, 6):.2f}   d_H(22) = {d[-1]:.0e}")
