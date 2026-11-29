PYTHON ?= python3
PYTHONPATH := src:.

.PHONY: install test lint eval run

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest -v

lint:
	$(PYTHON) -m ruff check src tests evals

eval:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m evals.run_eval

run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m app.main
