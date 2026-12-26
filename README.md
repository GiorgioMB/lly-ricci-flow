# The Lin–Lu–Yau Ricci flow without surgery: code and certificates

Companion code for the paper of the same name by Giorgio Micaletto. It contains the
computer-assisted part of Theorem F and the numerical experiments.

## Check the computer-assisted theorem

```
python verify_certificates.py
```

This needs Python 3.10 or later and nothing else: the verifier uses only the standard library and
exact rational arithmetic, and takes about 15 seconds. For every 4 ≤ g ≤ 60 and q = 2, 3, 4 it
proves that the graph B<sub>g,q</sub> (the cycle C<sub>g</sub>, a vertex h joined to one cycle
vertex, and q leaves at h) carries a discrete Einstein metric, that this metric is unique up to
scaling among all positive weightings, and that it is unbalanced. It also proves the lower bounds
for the defect strength λ<sub>∞</sub>.

`verify_certificates.py` is the only file that has to be trusted. It rebuilds each graph from
(g, q) and takes nothing else in a certificate for granted. The comment at the top of the file
states what is checked and why that suffices.

There are two kinds of certificate. For g ≠ 4, 6 the metric lies in the interior of a linear piece
of the flow (`interior`). For g = 4 and g = 6 the reflection symmetry of the graph forces it onto
an interface between linear pieces (`interface`). The verifier then accepts an equality only if it
follows from that symmetry.

## Reproduce everything

```
pip install -r requirements.txt
make all        # or run the commands below
make test
```

| Item | Command | Output |
|---|---|---|
| Certificates for Theorem F | `python sweep.py` | `certificates/B_*`, `results/sweep_q*.jsonl` |
| Lower bounds for λ<sub>∞</sub> | `python lambda_inf.py` | `certificates/lambda_inf_q*.json` |
| One graph, here B<sub>12,2</sub> | `python certify.py 12 2 -o out.json` | `out.json` |
| Checks of statements proved in the paper | `python experiments/checks.py` | `results/checks.json` |
| Convergence runs | `python experiments/convergence.py` | `results/convergence.json` |
| Flow from arbitrary initial data | `python experiments/extensions.py` | `results/extensions.json` |
| Effect of the solver tolerance on C<sub>6</sub> | `python experiments/lp_tolerance.py` | printed |
| Figure 1 | `python experiments/figure.py` | `results/fig_flow.pdf` |
| LaTeX tables | `python experiments/tables.py` | `results/table_*.tex` |

All random choices are seeded. With other library versions the certificate files can differ in
their last digits; they are verified exactly in any case. Tested with Python 3.10, 3.12 and 3.13.

## How it works

`certify.py` proposes and `verify_certificates.py` decides. The proposer works in floating point: it
finds the active optimal transport plans and shortest paths at the current point, reads off the
linear piece A of the flow, moves to the Perron vector of A, and repeats until the verifier accepts.
For all graphs here the first round succeeds.

The curvature of an edge is computed from the optimal transport problem at idleness 1/2, which
determines the Lin–Lu–Yau curvature (Liu and Yang, arXiv:2608.05939). For the simple random walk this
is an assignment problem and involves no solver tolerance. A linear-programming solver is used only
as a cross-check and for walks that depend on the lengths. It should not be used to integrate the
flow near an interface between linear pieces: below its feasibility tolerance it follows the wrong
piece and shows a false convergence rate (`experiments/lp_tolerance.py`).

Two rows of the convergence table need a comment. On C<sub>6</sub> the distance decays like
t·exp(−3t/2), so the fitted rate approaches 3/2 slowly from below. On B<sub>12,2</sub> the two
slowest modes have the close rates 0.293 and 0.320, and the run shown is still dominated by the
second one.

## Layout

```
verify_certificates.py   exact verifier (standard library only)
certify.py, sweep.py     proposer, and the run over all graphs
lambda_inf.py            bounds for the infinite line
llyflow/                 graphs, curvature, flow (floating point)
experiments/             numerical experiments, figure, tables
certificates/            171 graphs and 3 bounds; B_12_2.json is uncompressed
results/                 output of the scripts
tests/                   includes tests that corrupted certificates are rejected
```

## License

MIT, see `LICENSE`. To cite the code, see `CITATION.cff`.
