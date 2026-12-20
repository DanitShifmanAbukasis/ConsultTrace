#!/usr/bin/env bash
# ConsultTrace synthetic data v2: cross-family audit -> finalize -> statement dataset -> pre-specified acceptance check.
# Same audit prompt (audit_v1) and the same finalize rules as v1 (no model audits its own notes: gpt-oss-120b audits the
# Gemma notes, Gemma audits the gpt-oss notes); only the reply caps are larger for the longer v2 notes (--max-tokens).
#
#   bash scripts/audit_and_finalize_v2.sh pilot   audit + finalize the notes generated so far (the pilot), then
#                                                 data/synthetic/v2/acceptance_pilot.{json,md} (not the decision)
#   bash scripts/audit_and_finalize_v2.sh full    requires a complete generation (check_generation_complete.py);
#                                                 data/processed/synthetic_statements_v2.jsonl and the registered
#                                                 decision data/synthetic/v2/acceptance.{json,md}
#
# Resume-safe (already audited notes are skipped); stops on the first failure (set -e), so finalize/build never run
# on an incomplete audit. One GPU job at a time (lock logs/.mlx_v2.lock; GPU_WAIT=<minutes> waits for other MLX
# jobs of this project to finish, FORCE=1 skips the check).
# Env: AUDIT_BATCH_GPTOSS (16), AUDIT_BATCH_GEMMA (24), AUDIT_MAX_TOKENS_GPTOSS (1600), AUDIT_MAX_TOKENS_GEMMA (800).
# Log: logs/audit_and_finalize_v2.log (appended).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PATH=/opt/homebrew/bin:$PATH
PY=.venv/bin/python
V=data/synthetic/v2
MODE=${1:-}
[[ $MODE == pilot || $MODE == full ]] || { echo "usage: bash scripts/audit_and_finalize_v2.sh pilot | full"; exit 2; }
mkdir -p logs "$V/audit"
exec > >(tee -a logs/audit_and_finalize_v2.log) 2>&1
echo "=== audit_and_finalize_v2 $MODE start $(date '+%F %T') ==="
# ---- one GPU job at a time --------------------------------------------------------------------------------------------
LOCK=logs/.mlx_v2.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "another data-v2 GPU job holds $LOCK (pid $(cat $LOCK/pid 2>/dev/null)); if it is gone: rm -r $LOCK"; exit 1
fi
echo $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT
# MLX users of this project (gen/llm.py callers, LoRA, stage 2); BERT (torch/MPS) may run next to one MLX job
gpu_busy() { pgrep -fl -- "-m (mlx_lm|consulttrace\.(gen\.(run_generation|audit|letters)|baselines\.llm_prompt|models\.lora_qwen|eval\.(shortcut_test|latency)|stage2))" || true; }
waited=0
while [[ ${FORCE:-0} != 1 && -n $(gpu_busy) ]]; do
  if (( waited >= ${GPU_WAIT:-0} )); then
    echo "other MLX jobs are running (one MLX job at a time; GPU_WAIT=<minutes> waits, FORCE=1 overrides):"; gpu_busy; exit 1
  fi
  (( waited % 10 == 0 )) && echo "[$(date +%H:%M)] waiting for the GPU (${waited}/${GPU_WAIT:-0} min): $(gpu_busy | head -1 | cut -c1-120)"
  sleep 60; waited=$((waited + 1))
done

[[ $MODE == full ]] && $PY scripts/check_generation_complete.py $V
retry() { "$@" || { echo "!!! audit failed, retrying in 120 s"; sleep 120; "$@"; }; }
retry $PY -u -m consulttrace.gen.audit --notes $V/notes_validated.jsonl --scenarios $V/scenarios.jsonl \
  --auditor gpt-oss-120b --generators gemma-4-26b-a4b --out $V/audit/by_gpt-oss-120b.jsonl \
  --batch-size ${AUDIT_BATCH_GPTOSS:-16} --max-tokens ${AUDIT_MAX_TOKENS_GPTOSS:-1600}
retry $PY -u -m consulttrace.gen.audit --notes $V/notes_validated.jsonl --scenarios $V/scenarios.jsonl \
  --auditor gemma-4-26b-a4b --generators gpt-oss-120b --out $V/audit/by_gemma-4-26b-a4b.jsonl \
  --batch-size ${AUDIT_BATCH_GEMMA:-24} --max-tokens ${AUDIT_MAX_TOKENS_GEMMA:-800}
$PY -m consulttrace.gen.finalize --version v2

if [[ $MODE == pilot ]]; then
  $PY -m consulttrace.gen.v2_acceptance --label pilot
else
  if $PY -m consulttrace.data.build --help | grep -q -- --synthetic-out; then
    $PY -m consulttrace.data.build --synthetic $V --synthetic-out data/processed/synthetic_statements_v2.jsonl
  else  # fallback while data/build.py has no --synthetic-out: write only the v2 file (data/build.py untouched)
    $PY - "$V" <<'EOF'
import json, sys
from pathlib import Path
from consulttrace.data.build import build_synthetic
rows = build_synthetic(Path(sys.argv[1]))
out = Path("data/processed/synthetic_statements_v2.jsonl")
with open(out, "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {len(rows):,} statements of {len({r['note_id'] for r in rows}):,} notes -> {out}")
EOF
  fi
  $PY -m consulttrace.gen.v2_acceptance
fi
echo "=== audit_and_finalize_v2 $MODE done $(date '+%F %T') ==="
