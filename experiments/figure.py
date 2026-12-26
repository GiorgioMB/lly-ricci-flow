#!/usr/bin/env python3
"""Figure 1 of the paper.  Usage:  python experiments/figure.py [output.pdf]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from convergence import by_flow, certified
from llyflow import graphs as gr
from llyflow.flow import hilbert, random_geodesic, trajectory

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "axes.titlesize": 9, "legend.fontsize": 7.5, "axes.linewidth": 0.8})


def main(out):
    rng = np.random.default_rng(20261226)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.5))
    runs = [(gr.cycle(6), np.ones(6), "k-", r"$C_6$ (interface point)"),
            (gr.cycle_with_leaves(8), None, "k--", r"$C_8$ + leaf (balanced)"),
            (gr.sun(6, 3), None, "k-.", r"$S_{6,3}$ (interface point)"),
            (gr.broom(12, 2), certified(12, 2), "k:", r"$B_{12,2}$ (beyond threshold)")]
    for G, lim, style, label in runs:
        lim = by_flow(G) if lim is None else lim
        w0 = max((random_geodesic(G, rng, 2.5) for _ in range(20)), key=lambda w: hilbert(w, lim))
        ts, ws = trajectory(G, w0, 40, h=0.05, every=5)
        d = np.array([hilbert(w, lim) for w in ws])
        keep = d > 1e-12                              # above rounding error
        a.semilogy(ts[keep], d[keep], style, lw=1.2, label=label)
    a.set(xlim=(0, 40), ylim=(1e-12, 1e10), xlabel="$t$", ylabel=r"$d_{\mathrm{H}}(w(t),w_\infty)$",
          title="(a) convergence from far geodesic starts")
    a.set_yticks([1e2, 1e-1, 1e-4, 1e-7, 1e-10])
    a.minorticks_off()
    a.legend(frameon=False, loc="upper right")

    ts, ws = trajectory(gr.triangle_with_leaf(), [1, 1.2, 0.6, 0.5], 12, h=0.02)
    rho = (np.sqrt(33) - 1) / 4
    for y in (0, 1 / (2 + rho), rho / (2 + rho)):
        b.axhline(y, color="0.75", lw=0.8)
    for i, style, name in ((0, "k-", "01"), (1, "-", "12"), (2, "k--", "02"), (3, "k-.", "03")):
        b.plot(ts, ws[:, i], style, lw=1.2, label=rf"$\hat w_{{{name}}}$", **({"color": "0.5"} if i == 1 else {}))
    b.set(xlim=(0, 12), ylim=(-0.02, 0.5), xlabel="$t$", ylabel="normalized length",
          title="(b) triangle with a leaf: collapse")
    b.legend(frameon=False, ncol=2, loc="center right", bbox_to_anchor=(1.0, 0.33))
    fig.tight_layout()
    fig.savefig(out, metadata={"CreationDate": None})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results" / "fig_flow.pdf")
