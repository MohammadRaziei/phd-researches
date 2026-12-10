# QI + RIS research package (working draft, Dec 2026)

## Layout
- `paper/main.tex`, `paper/refs.bib`, `paper/main.pdf`, `paper/figures/` -- current draft: quantum illumination (QI) with an RIS in the loop.
- `code/qi_ris/`
  - `qcb.py` -- Gaussian-state quantum Chernoff bound (QI vs coherent state) + validation (`python3 qcb.py`).
  - `experiment3.py` -- corrected energy-vs-dwell-time study (`python3 experiment3.py`, ~3 min; needs numpy, scipy).
  - `exp3_results.json` -- raw results used in the paper tables.
- `archive_rydberg_front_end/` -- the earlier idea (RIS / BD-RIS / SIM front end for Rydberg receivers): draft tex/bib and a JAX simulation (`pip install jax`). Preliminary; kept for reference.

## Build the paper
cd paper && latexmk -pdf main.tex   (bibtex, style: unsrt)

## What is validated
- Coherent-state QCB matches a brute-force Fock-space calculation (1e-14).
- Two-mode formula matches the closed form for pure TMSV vs product thermal state.
- QI/coherent exponent ratio ~3.7-4 in the low-brightness regime (6 dB result of Tan et al. 2008).

## Errata of earlier intermediate results (superseded)
- An earlier version penalised the coherent-state radar with RIS beam squint. That was unfair: a coherent radar can put all energy on the centre tone. Fixed in `experiment3.py`; earlier "narrowband advantage" numbers were wrong.
- An earlier "water-filling" routine was unstable and was dropped (only the best sub-band is optimised).
- A bug that returned the table boundary for infeasible cases was fixed.

## Known limits (see paper, Sec. 5)
Known return phase and optimal receiver assumed; simplified 1-D RIS model; no RIS thermal noise or clutter; practical-receiver case is a heuristic (half exponent).
Novelty search had limited coverage: re-check Google Scholar / IEEE Xplore manually. In bib files, entries with `VERIFY` notes need checking.
