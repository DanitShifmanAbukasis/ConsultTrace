#!/usr/bin/env bash
# Extra Bio_ClinicalBERT seeds (robustness of the main BERT result; completion-plan row "3 seeds").
# Same configuration as the main run (seed 13); only the seed differs. Waits until run_midterm_experiments.sh has finished
# completely (its DONE marker), so the extra PyTorch/MPS training never overlaps the large MLX models (gpt-oss-120b, letters)
# on the shared GPU.
# The pre-registered primary comparison (D21) stays on seed 13; these seeds are reported as robustness (exploratory).
# Usage: bash scripts/run_bert_seeds.sh [seeds...]   (default: 14 15); then bash scripts/post_experiments.sh evaluates them.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
LOG=logs/bert_seeds.log
if [ $# -gt 0 ]; then SEEDS=("$@"); else SEEDS=(14 15); fi
echo "=== [$(date +%H:%M:%S)] waiting for run_midterm_experiments.sh to finish (DONE in logs/experiments_midterm.log)" >> $LOG
until grep -qE '^=== \[[0-9:]+\] DONE$' logs/experiments_midterm.log 2>/dev/null; do sleep 60; done
for s in "${SEEDS[@]}"; do
  echo "=== [$(date +%H:%M:%S)] Bio_ClinicalBERT seed $s" >> $LOG
  if ! $PY -u -m consulttrace.models.bert_classifier --name "bioclinicalbert_s$s" --epochs 3 --seed "$s" >> $LOG 2>&1; then
    echo "!!! [$(date +%H:%M:%S)] seed $s failed" >> $LOG
  fi
done
echo "=== [$(date +%H:%M:%S)] seeds DONE" >> $LOG
