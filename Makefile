# Benchmark free-threaded Python (3.14t) for K-graphs / SPARK. For a GIL control run too: make bench PYS="3.14 3.14t"
#   make setup        install the interpreter(s) in PYS + numpy/scipy/scikit-learn (needs uv: https://docs.astral.sh/uv/)
#   make bench        full run (N=1e6, 3 seeds, T=1,2,4,8,...)  -> results/*.jsonl, then prints summary
#   make bench-quick  tiny smoke test (N=2e4)
#   make test         check the cache-friendly assignment kernels against assign_costs
#   make test-par     check thread-parallel SPARK (codes/spark_par.py) against the serial code
#   make exp-par      batch vs SPARK serial vs SPARK parallel: time + CAR.  make exp-par TAG=A2 S0=0 S1=3 RS=1,2,4,8,16
#   make test-gpu     check SPARK on the GPU (codes/spark_gpu.py); uses GPUPY (python with torch+CUDA, scipy, scikit-learn)
#   make exp-gpu      like exp-par plus GPU rows:  make exp-gpu GPUPY=python TAG=A2 S0=0 S1=3
#   make summary      re-print summary of existing results
#   make clean        remove venvs and results
# Override anything on the command line, e.g.:  make bench N=500000 SEEDS="100 101" RS=1,2,4,8,16
UV      ?= uv
N       ?= 1000000
SEEDS   ?= 100 101 102
NCPU    := $(shell python3 -c "import os;print(os.cpu_count())")
RS      ?= $(shell python3 -c "import os;n=os.cpu_count();print(','.join(str(t) for t in [1,2,4,8,16,32,64] if t<=n) or '1')")
PYS     ?= 3.14t
# one BLAS thread, so BLAS threads do not mix with our threads
ENVV    := OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

.PHONY: all setup bench bench-quick summary info test test-par exp-par exp-gpu test-gpu clean
all: bench

info:
	@echo "cores=$(NCPU)  N=$(N)  seeds=$(SEEDS)  thread counts=$(RS)"

setup:
	$(UV) python install $(PYS)
	@for v in $(PYS); do \
	  $(UV) venv --python $$v .venv-$$v && \
	  $(UV) pip install --python .venv-$$v/bin/python numpy scipy scikit-learn && \
	  .venv-$$v/bin/python -c "import sys,numpy,scipy,sklearn; print('$$v ok, GIL enabled:', sys._is_gil_enabled())"; \
	done

bench: info
	@mkdir -p results; rm -f results/N$(N)_*.jsonl
	@for s in $(SEEDS); do for v in $(PYS); do \
	  echo "== python $$v  seed $$s"; \
	  ( cd codes && $(ENVV) $(CURDIR)/.venv-$$v/bin/python bench_threads.py $(N) $$s $(RS) >> $(CURDIR)/results/N$(N)_$$v.jsonl ); \
	done; done
	@$(MAKE) --no-print-directory summary N=$(N)

bench-quick:
	@$(MAKE) --no-print-directory bench N=20000 SEEDS="100" RS=1,2

test:
	( cd codes && $(ENVV) $(CURDIR)/.venv-$(firstword $(PYS))/bin/python test_assign_fast.py )

TAG ?= A2
S0  ?= 0
S1  ?= 3

test-par:
	( cd codes && $(ENVV) $(CURDIR)/.venv-$(firstword $(PYS))/bin/python test_spark_par.py )

exp-par:
	( cd codes && $(ENVV) $(CURDIR)/.venv-$(firstword $(PYS))/bin/python exp_par.py $(TAG) $(S0) $(S1) $(RS) )

GPUPY ?= python
GRS   ?= 1

test-gpu:
	( cd codes && $(ENVV) $(GPUPY) test_spark_gpu.py )

exp-gpu:
	( cd codes && SPARK_GPU=cuda $(ENVV) $(GPUPY) exp_par.py $(TAG) $(S0) $(S1) $(GRS) )

summary:
	@python3 codes/bench_summary.py "results/N$(N)_*.jsonl"

clean:
	rm -rf .venv-3.14 .venv-3.14t results
