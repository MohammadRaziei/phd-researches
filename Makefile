PY ?= python3

.PHONY: test experiments paper clean
test:
	$(PY) tests/test_basic.py

experiments:
	bash scripts/run_all.sh

paper:
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex

clean:
	cd paper && latexmk -C
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
