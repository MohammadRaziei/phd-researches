#!/usr/bin/env bash
# Re-run every experiment and store the printed tables in results/.  Total runtime: about 10 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
mkdir -p results

echo "== library experiments (E07-E13) =="
$PY experiments/e07_model_order_validation.py     > results/e07_model_order_validation.txt
$PY experiments/e07_model_order_validation.py F   > results/e07_heldout_F.txt
$PY experiments/e08_close_targets.py              > results/e08_close_targets.txt
$PY experiments/e09_candidate_list_artifact.py    > results/e09_candidate_list_artifact.txt
$PY experiments/e10_gamma_sweep.py                > results/e10_gamma_sweep.txt
for T in 48 32 24; do $PY experiments/e11_ris_compressive.py $T > results/e11_ris_compressive_T$T.txt; done
$PY experiments/e12_imat_tuning.py                > results/e12_imat_tuning.txt
$PY experiments/e13_beamforming_eval.py           > results/e13_beamforming_eval.txt

echo "== legacy exploratory scripts (E01-E06) =="
cd experiments/legacy_exploratory
for f in dl_imat_doa refine_compare support_compare kfree_compare kfree_v2 kfree_v3; do
  $PY $f.py > ../../results/legacy_$f.txt
done
echo done
