PYTHON ?= python
.PHONY: install proof test plan demo tiny

install:
	$(PYTHON) -m pip install -e '.[train]'

proof:
	$(PYTHON) proofs/check_examples.py
	$(PYTHON) reproducibility/check_operator.py
	$(PYTHON) non_top_1_privacy_transfer_metrics.py

test: proof
	$(PYTHON) scripts/test.py

plan:
	$(PYTHON) scripts/run_suite.py --config configs/experiments/main_eval.json

demo:
	$(PYTHON) run.py demo --out work/demo

tiny:
	$(PYTHON) scripts/run_pilot.py --tiny --out work/tiny
