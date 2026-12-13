#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=GPU-76c0bd2e-a34d-689f-2ca2-5ac28af8d32b
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=.venv/bin/python
$PY -c 'from pathlib import Path; from ggsr.data.paired_sr import pair_files; assert Path("reports/P0_PASS.json").exists(); assert len(pair_files("data/DIV2K/DIV2K_train_HR","data/DIV2K/DIV2K_train_LR_bicubic/X4"))==20; assert len(pair_files("data/DIV2K/DIV2K_valid_HR","data/DIV2K/DIV2K_valid_LR_bicubic/X4"))==6'
# P2 natural-data staged training gate first, then matched core controls.
for i in 4 1 2 3 5; do
  if [ ! -f "runs/pilot/E$i/stage1/last.pth" ]; then
    $PY -m ggsr.engine.train --config "configs/pilot_e$i.yaml" --stage 1 > "reports/pilot_e${i}_stage1.log" 2>&1
  fi
  if [ ! -f "runs/pilot/E$i/stage2/metrics.json" ]; then
    $PY -m ggsr.engine.train --config "configs/pilot_e$i.yaml" --stage 2 --resume "runs/pilot/E$i/stage1/last.pth" > "reports/pilot_e${i}_stage2.log" 2>&1
  fi
  $PY -m ggsr.engine.evaluate --config "configs/pilot_e$i.yaml" --checkpoint "runs/pilot/E$i/stage2/last.pth" --dataset set5 --out "runs/pilot/E$i/set5" > "reports/pilot_e${i}_set5.log" 2>&1
  $PY -m ggsr.engine.evaluate --config "configs/pilot_e$i.yaml" --checkpoint "runs/pilot/E$i/stage2/last.pth" --dataset thintopo --out "runs/pilot/E$i/thintopo" > "reports/pilot_e${i}_thintopo.log" 2>&1
  $PY scripts/benchmark.py --config "configs/pilot_e$i.yaml" --checkpoint "runs/pilot/E$i/stage2/last.pth" --out "runs/pilot/E$i/benchmark64.json" > "reports/pilot_e${i}_benchmark.log" 2>&1
  echo "E$i COMPLETE $(date -Is)"
done
$PY -m ggsr.engine.evaluate --config configs/pilot_e0.yaml --dataset valid --out runs/pilot/E0/valid > reports/pilot_e0_valid.log 2>&1
$PY -m ggsr.engine.evaluate --config configs/pilot_e0.yaml --dataset thintopo --out runs/pilot/E0/thintopo > reports/pilot_e0_thintopo.log 2>&1
$PY scripts/benchmark.py --config configs/pilot_e0.yaml --out runs/pilot/E0/benchmark64.json > reports/pilot_e0_benchmark.log 2>&1
$PY scripts/diagnose_geometry_use.py --config configs/pilot_e4.yaml --checkpoint runs/pilot/E4/stage2/last.pth --out runs/pilot/E4/geometry_use > reports/geometry_use.log 2>&1
$PY scripts/summarize_results.py
$PY scripts/make_qualitative_grid.py
