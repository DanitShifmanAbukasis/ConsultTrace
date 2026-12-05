#!/usr/bin/env bash
# ConsultTrace synthetic data v1: plan -> tiered generation with up to 3 attempts -> deterministic validation.
# Tiers (priority): 1 = dev + test_id, 2 = test_ood_specialty, 3 = test_ood_generator, 4 = train.
# Resume-safe: re-running skips anything already generated.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
V=data/synthetic/v1
mkdir -p $V/raw logs
[[ -f $V/scenarios.jsonl ]] || $PY -m consulttrace.gen.plan --config configs/generation_v1.yaml --out $V/scenarios.jsonl
for tier in 1 2 3 4; do
  for attempt in 1 2 3; do
    if [[ $attempt -eq 1 ]]; then
      $PY -u -m consulttrace.gen.run_generation --scenarios $V/scenarios.jsonl --out-dir $V/raw --priority $tier --attempt 1
    else
      [[ -s $V/failed_ids.txt ]] || break
      $PY -u -m consulttrace.gen.run_generation --scenarios $V/scenarios.jsonl --out-dir $V/raw --priority $tier --attempt $attempt --ids-file $V/failed_ids.txt
    fi
    $PY -m consulttrace.gen.parse_validate --scenarios $V/scenarios.jsonl --raw $V/raw/*.jsonl --out $V/notes_validated.jsonl --failed-ids $V/failed_ids.txt
  done
  echo "=== tier $tier done $(date +%H:%M:%S) ==="
done
echo "ALL TIERS DONE $(date)"
