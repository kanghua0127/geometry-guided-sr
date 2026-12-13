#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=GPU-76c0bd2e-a34d-689f-2ca2-5ac28af8d32b OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=.venv/bin/python
$PY scripts/prepare_architecture_subset.py
for i in 0 1 2 3 4 5; do
  args=()
  if [ "$i" != 0 ]; then args=(--checkpoint "runs/pilot/E$i/stage2/last.pth"); fi
  $PY -m ggsr.engine.evaluate --config "configs/architecture_e$i.yaml" "${args[@]}" --dataset architecture --out "runs/pilot/E$i/architecture" > "reports/architecture_e$i.log" 2>&1
  echo "Architecture E$i DONE $(date -Is)"
done
$PY scripts/summarize_results.py
$PY scripts/report_architecture.py
$PY scripts/write_reports.py
$PY scripts/write_phase_status.py
$PY scripts/hash_artifacts.py > reports/hash_artifacts.log 2>&1
