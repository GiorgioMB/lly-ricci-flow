#!/usr/bin/env python3
"""Lower bounds for the defect strength lambda_inf of the brooms, q = 2, 3, 4.

lambda_inf is the top of the spectrum of the infinite-line operator with the broom at
one vertex.  A positive vector on a window of 80 line edges gives an exact lower bound
(Collatz--Wielandt); it is checked by verify_certificates.verify_lambda_inf.
"""
import json
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

from certify import perron
from verify_certificates import verify_lambda_inf

HALF = 40


def window_matrix(q, half=HALF):
    ends = [(i, i + 1) for i in range(-half, half)] + [(0, "h")] + [("h", ("l", i)) for i in range(q)]
    deg = {0: 3, "h": q + 1, **{("l", i): 1 for i in range(q)}}
    N = np.zeros((len(ends),) * 2)
    for i, (x, y) in enumerate(ends):
        N[i, i] = -(1 / deg.get(x, 2) + 1 / deg.get(y, 2))
        for z in (x, y):
            for j, other in enumerate(ends):
                if j != i and z in other:
                    N[i, j] += 1 / deg.get(z, 2)
    return N


def closed_form(q):
    """lambda_inf from the decaying solution w(c_j) ~ mu^{-j} on both half-lines."""
    def defect(lam):
        mu = (1 + lam) + np.sqrt((1 + lam) ** 2 - 1)            # mu + 1/mu = 2 (1 + lambda)
        h = 3 * (lam + 5 / 6 - 1 / 3 - 1 / (2 * mu))            # w_h, with w(c_1) = 1
        leaf = h / ((q + 1) * (lam + 1) + 2 - q)
        return (lam + 1 / 3 + 1 / (q + 1)) * h - 2 / 3 - q / (q + 1) * leaf
    a, b = 1e-9, 1.0
    for _ in range(200):
        c = (a + b) / 2
        a, b = (c, b) if defect(c) < 0 else (a, c)
    return a


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "certificates"
    for q in (2, 3, 4):
        N = window_matrix(q)
        lam, v = perron(N)
        for _ in range(2000):        # N + 2I >= 0: no cancellation, so small entries stay accurate
            v = N @ v + 2 * v
            v /= v.max()
        cert = {"kind": "lambda_inf", "q": q, "half_window": HALF,
                "bound": str(Q(int(lam * 10 ** 6), 10 ** 6)),
                "v": [str(int(t * 10 ** 25)) for t in v]}
        r = verify_lambda_inf(cert)
        (out / f"lambda_inf_q{q}.json").write_text(json.dumps(cert, separators=(",", ":")) + "\n", encoding="ascii")
        print(f"q={q}: lambda_inf >= {float(r['bound']):.6f} (exact);  closed form {closed_form(q):.9f}")
