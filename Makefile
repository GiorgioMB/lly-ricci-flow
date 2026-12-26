PYTHON ?= python3

.PHONY: verify test all

verify:
	$(PYTHON) verify_certificates.py

test:
	$(PYTHON) -m pytest -q

all:
	$(PYTHON) lambda_inf.py
	$(PYTHON) sweep.py
	$(PYTHON) verify_certificates.py
	$(PYTHON) experiments/checks.py
	$(PYTHON) experiments/convergence.py
	$(PYTHON) experiments/existence.py
	$(PYTHON) experiments/extensions.py
	$(PYTHON) experiments/lp_tolerance.py
	$(PYTHON) experiments/figure.py
	$(PYTHON) experiments/tables.py
