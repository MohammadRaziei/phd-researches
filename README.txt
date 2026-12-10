gimat update (2026-12-05), base: origin/gimat aeb8bdd
Files are at their repo-relative paths: unzip -o over the repository root (or: git apply gimat_update.patch).
  report/gimat.tex      manuscript: new title; III-D, V-D, VI-M..P added; 3 new figures in VI-P; memory table extended (l2 score, twin audit)
  report/figs/*.pdf     fig_twins, fig_twin_rule, fig_rule_pred (made by codes/ell2_figs.py)
  codes/ell2_*.py       simulations (ell2_twin_audit.py now works on sparse adjacency; ell2_memcheck.py new); codes/ell2_*_results.txt outputs
  notes/*.md            experiments (9-17), findings (7-13), rules_of_thumb.md
  gimat_updated.pdf     compiled manuscript (13 pages, 0 LaTeX errors);  fig_*.png previews
Not included: raw r*.json trial files (regenerate with the commands in notes/experiments.md).
