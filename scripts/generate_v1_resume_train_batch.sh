#!/usr/bin/env bash
# Resume tier 4 (train) after the 13:13 interruption (GPU out-of-memory caused by a concurrent test job).
# Identical to the tier-4 part of generate_v1.sh; run_generation skips every scenario already generated for an attempt.
# BATCH=16 bash scripts/generate_v1_resume_train_batch.sh  -> smaller batches (less KV-cache memory) when other jobs share the GPU.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
V=data/synthetic/v1
for attempt in 1 2 3; do
  if [[ $attempt -eq 1 ]]; then
    $PY -u -m consulttrace.gen.run_generation --scenarios $V/scenarios.jsonl --out-dir $V/raw --priority 4 --attempt 1 ${BATCH:+--batch-size $BATCH}
  else
    [[ -s $V/failed_ids.txt ]] || break
    $PY -u -m consulttrace.gen.run_generation --scenarios $V/scenarios.jsonl --out-dir $V/raw --priority 4 --attempt $attempt --ids-file $V/failed_ids.txt ${BATCH:+--batch-size $BATCH}
  fi
  $PY -m consulttrace.gen.parse_validate --scenarios $V/scenarios.jsonl --raw $V/raw/*.jsonl --out $V/notes_validated.jsonl --failed-ids $V/failed_ids.txt
done
echo "=== tier 4 (resume) done $(date +%H:%M:%S) ==="
echo "ALL TIERS DONE (resume) $(date)"
