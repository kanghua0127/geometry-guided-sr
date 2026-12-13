#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=GPU-76c0bd2e-a34d-689f-2ca2-5ac28af8d32b OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=.venv/bin/python
# All methods must see the same final GT-only audited synthetic set.
$PY -m ggsr.engine.evaluate --config configs/pilot_e4.yaml --checkpoint runs/pilot/E4/stage2/last.pth --dataset thintopo --out runs/pilot/E4/thintopo > reports/pilot_e4_thintopo.log 2>&1
# Refresh E0 auxiliary metrics with the final one-to-one matching implementation.
$PY -m ggsr.engine.evaluate --config configs/e0_pretrained.yaml --dataset set5 --out runs/E0/set5 > reports/project_set5.log 2>&1
$PY scripts/validate_baseline.py > reports/baseline_validation.log 2>&1
for i in 0 3 4; do
  args=()
  if [ "$i" != 0 ]; then args=(--checkpoint "runs/pilot/E$i/stage2/last.pth"); fi
  $PY scripts/benchmark.py --config "configs/pilot_e$i.yaml" "${args[@]}" --size 256 --out "runs/pilot/E$i/benchmark256.json" > "reports/pilot_e${i}_benchmark256.log" 2>&1
done
$PY scripts/benchmark_paired.py > reports/benchmark_paired.log 2>&1
$PY scripts/audit_protocol.py > reports/protocol_audit.log 2>&1
$PY scripts/analyze_quality.py
$PY scripts/analyze_structure.py
$PY scripts/summarize_results.py
$PY scripts/make_qualitative_grid.py
$PY scripts/make_thintopo_grid.py
$PY scripts/audit_thintopo.py > reports/thintopo_gt_audit.log 2>&1
$PY -m pytest -q tests > reports/pytest.log 2>&1
$PY scripts/hash_artifacts.py > reports/hash_artifacts.log 2>&1
$PY scripts/write_reports.py
$PY scripts/write_phase_status.py
$PY scripts/inspect_environment.py
