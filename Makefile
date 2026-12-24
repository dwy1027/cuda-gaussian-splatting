PYTHON ?= python3
PIP ?= $(PYTHON) -m pip
export PYTHONPATH := $(CURDIR)$(if $(PYTHONPATH),:$(PYTHONPATH),)

.PHONY: install install-dev test test-cpu cuda-compile cuda-ext gpu-all cpu-demo viewer clean results-cpu

install:
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

install-dev: install
	$(PIP) install pytest

test: test-cpu

test-cpu:
	$(PYTHON) -m pytest -q tests

cuda-compile:
	bash scripts/compile_cuda.sh

cuda-ext:
	FORCE_CUDA=1 $(PYTHON) setup.py build_ext --inplace

cpu-demo:
	bash scripts/run_cpu_demo.sh

gpu-all:
	bash scripts/run_gpu.sh

viewer:
	$(PYTHON) -m gaussian_splatting.viewer --ply results/cpu_demo/gaussians.ply --backend http

clean:
	rm -rf build dist *.egg-info gaussian_splatting/*.so gaussian_splatting/_C*.so
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
