#!/usr/bin/env bash
set -euo pipefail
for config in configs/e[1-5]_*.yaml; do
  python -m ggsr.engine.train --config "$config" --stage 1
  exp=$(python -c 'import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))["output"])' "$config")
  python -m ggsr.engine.train --config "$config" --stage 2 --resume "$exp/stage1/last.pth"
done
python scripts/summarize_results.py --runs runs --out reports/ablation.csv
