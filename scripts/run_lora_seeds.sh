#!/usr/bin/env bash
# Seeds 14 and 15 of Qwen2.5-1.5B + LoRA (robustness of primary comparison #1). Same configuration
# as the reported run (scripts/run_midterm_experiments.sh: --epochs 1, all other options at their defaults), only the seed
# changes (it also changes the 25% sample of OTHER statements and the order). Waits until scripts/run_after_chain.sh has
# finished (its exact "AFTER-CHAIN DONE" line) so that the GPU is free, then trains and scores each seed. Evaluation and
# the exploratory comparisons with the zero-shot twin run in scripts/post_experiments.sh; the pre-registered decision
# stays on seed 13.
# Usage: bash scripts/run_lora_seeds.sh   (run detached)
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
LOG=logs/lora_seeds.log
step() { echo "=== [$(date +%H:%M:%S)] $*" >> $LOG; }
step "waiting for run_after_chain.sh (AFTER-CHAIN DONE)"
until grep -qE '^=== \[[0-9:]+\] AFTER-CHAIN DONE$' logs/after_chain.log 2>/dev/null; do sleep 60; done
for s in 14 15; do
  step "Qwen2.5-1.5B + LoRA seed $s"
  $PY -u -m consulttrace.models.lora_qwen --name "qwen2.5-1.5b_lora_s$s" --epochs 1 --seed "$s" >> $LOG 2>&1 \
    || step "!!! LoRA seed $s failed"
done
step "LORA-SEEDS DONE"
