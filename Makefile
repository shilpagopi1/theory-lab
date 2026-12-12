
ENV_NAME := theory_lab
PYTHON_VERSION := 3.12

CONDA_BASE := $(shell conda info --base)
ENV_PATH := $(CONDA_BASE)/envs/$(ENV_NAME)
PYTHON ?= $(ENV_PATH)/bin/python

.PHONY: setup install test notebook clean help

setup:
	@test -x "$(PYTHON)" || conda create -y -n $(ENV_NAME) python=$(PYTHON_VERSION) pip
	@$(MAKE) install
	@echo "Environment ready!"
	@echo "Activate with: conda activate $(ENV_NAME)"

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest tests/

notebook:
	$(PYTHON) -m jupyter lab

clean:
	conda env remove -n $(ENV_NAME)

help:
	@echo "make setup     - Create environment and install dependencies"
	@echo "make install   - Install dependencies"
	@echo "make test      - Run tests"
	@echo "make notebook  - Start JupyterLab"
	@echo "make clean     - Remove Conda environment"
	@echo "make induction|evaluation|analysis CONFIG=... RUN_ID=... RUN_ARGS=..."
	@echo "make smoke CONFIG=... RUN_ID=... - Run one actual MLX solver example"
	@echo "make failure-analysis CONFIG=... RUN_ID=... - Inspect saved failures"
	@echo "make seed-check CONFIG=experiments/exp003_robustness.yaml - Verify MLX batch sampling"


CONFIG ?= experiments/exp001_initial.yaml
RUN_ID ?= local
RUN_ARGS ?=

.PHONY: induction evaluation analysis failure-analysis seed-check smoke
induction evaluation analysis failure-analysis:
	$(PYTHON) -m theory_lab.runner $@ "$(CONFIG)" $(if $(filter --historical,$(RUN_ARGS)),,--run-id "$(RUN_ID)") $(RUN_ARGS)

smoke:
	$(PYTHON) -m theory_lab.runner evaluation "$(CONFIG)" --run-id "$(RUN_ID)-smoke" --condition baseline --limit 1 $(RUN_ARGS)

seed-check:
	$(PYTHON) -m theory_lab.runner seed-check "$(CONFIG)" $(RUN_ARGS)
