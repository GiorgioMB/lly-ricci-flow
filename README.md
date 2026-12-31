# The Lin–Lu–Yau Ricci flow without surgery: numerical companion

Numerical experiments and exact checks for the paper

> Giorgio Micaletto. *The Lin–Lu–Yau Ricci flow without surgery: order, convergence, and Einstein metrics on quotient graphs.* 2026.

All theorems of the paper are proved without a computer. The code illustrates them and checks them
independently. It does not cover Theorem G.

## Reproduce everything

```
pip install -r requirements.txt
make all        # or run the commands below
make test
```

| Item | Command | Output |
|---|---|---|
| Existence and uniqueness of Einstein metrics on random graphs, and a graph where they are not unique | `python experiments/existence.py` | `results/existence.json` |
| Flow from arbitrary initial data | `python experiments/extensions.py` | `results/extensions.json` |
| Checks of the lemmas and formulas | `python experiments/checks.py` | `results/checks.json` |
| Convergence runs | `python experiments/convergence.py` | `results/convergence.json` |
| Effect of the solver tolerance on C<sub>6</sub> | `python experiments/lp_tolerance.py` | printed |
| Exact certificates for the graphs B<sub>g,q</sub> | `python sweep.py` | `certificates/B_*`, `results/sweep_q*.jsonl` |
| Lower bounds for λ<sub>∞</sub> | `python lambda_inf.py` | `certificates/lambda_inf_q*.json` |
| Figure 1 | `python experiments/figure.py` | `results/fig_flow.pdf` |
| LaTeX tables of the supplement | `python experiments/tables.py` | `results/table_*.tex` |

All random choices are seeded. With other library versions the certificate files can differ in
their last digits; they are verified exactly in any case. Tested with Python 3.10, 3.12 and 3.13.

## Exact certificates

```
python verify_certificates.py
```

This needs Python 3.10 or later and nothing else: the verifier uses only the standard library and
exact rational arithmetic, and takes about 15 seconds. For every 4 ≤ g ≤ 60 and q = 2, 3, 4 it
proves that the graph B<sub>g,q</sub> (the cycle C<sub>g</sub>, a vertex h joined to one cycle
vertex, and q leaves at h) carries a discrete Einstein metric, that this metric is unique up to
scaling, and that it is unbalanced. It is an independent check of the classification of unicyclic
graphs and of the closed form for trees attached at one vertex (`llyflow/closed_form.py`).

The verifier rebuilds each graph from (g, q) and takes nothing else in a certificate for granted. The
comment at the top of the file states what is checked and why that suffices. `certify.py` proposes the
certificates in floating point and need not be trusted. For g = 4 and g = 6 the reflection symmetry
of the graph forces the metric onto an interface between linear pieces of the flow; there the
verifier accepts an equality only if it follows from that symmetry.

## How the curvature is computed

The curvature of an edge is computed from the optimal transport problem at idleness 1/2, which
determines the Lin–Lu–Yau curvature (Lemma 2.1 of the paper; for the simple random walk also Loisel and
Romon, Axioms 3 (2014), 119–139, Proposition 2). For the simple random walk this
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
llyflow/                 graphs, curvature, flow, closed form (floating point)
experiments/             numerical experiments, figure, tables
verify_certificates.py   exact verifier (standard library only)
certify.py, sweep.py     proposer of certificates, and the run over all B_{g,q}
lambda_inf.py            bounds for the infinite line
certificates/            171 graphs and 3 bounds; B_12_2.json is uncompressed
results/                 output of the scripts
tests/                   includes tests that corrupted certificates are rejected
```

## License

MIT, see `LICENSE`. To cite the code, see `CITATION.cff`.
