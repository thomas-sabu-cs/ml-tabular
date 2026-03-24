# ml-tabular — convenience targets (requires GNU Make: Git Bash, WSL, macOS, Linux)
PYTHON ?= python
PIP ?= pip
CONFIG ?= configs/config.yaml

.PHONY: install install-dev train evaluate test lint ci

install:
	$(PIP) install -r requirements.txt

install-dev: install
	$(PIP) install -r requirements-dev.txt

train:
	$(PYTHON) -m src.train --config $(CONFIG)

evaluate:
	$(PYTHON) -m src.evaluate --config $(CONFIG)

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	$(PYTHON) -m flake8 src tests

ci: lint test
