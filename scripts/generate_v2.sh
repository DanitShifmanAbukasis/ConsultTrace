#!/usr/bin/env bash
# ConsultTrace synthetic data v2 (research protocol v2.1 §8.4, amendment 2): plan -> generation (<= 3 attempts per note)
# -> deterministic validation. Generates only core train + dev (1,512 notes); the synthetic test splits stay v1.
#
#   bash scripts/generate_v2.sh pilot [N]   the first N scenarios of the plan's random order (train and dev mixed;
#                                           default 96, enough for a rough C2ST at matched size), then a provisional
#                                           acceptance look (no audit yet): data/synthetic/v2/acceptance_pilot.{json,md}
#   bash scripts/generate_v2.sh full        every scenario, dev first, then train; pilot notes are kept and skipped
# then: bash scripts/audit_and_finalize_v2.sh [pilot|full]
#
# Resume-safe: re-running skips every (scenario, attempt) already in raw/. One GPU job at a time: the script refuses
# to start while another MLX job of this project runs (GPU_WAIT=<minutes> waits for it first, FORCE=1 overrides)
# and holds logs/.mlx_v2.lock.
# Env: BATCH=<n> (smaller generation batches when memory is tight), V=<dir> (default data/synthetic/v2).
# Log: logs/generate_v2.log (appended).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PATH=/opt/homebrew/bin:$PATH
PY=.venv/bin/python
CFG=configs/generation_v2.yaml
V=${V:-data/synthetic/v2}
MODE=${1:-}
N=${2:-96}
[[ $MODE == pilot || $MODE == full ]] || { echo "usage: bash scripts/generate_v2.sh pilot [N] | full"; exit 2; }
mkdir -p "$V/raw" logs
exec > >(tee -a logs/generate_v2.log) 2>&1
echo "=== generate_v2 $MODE$([[ $MODE == pilot ]] && echo " N=$N") start $(date '+%F %T') ==="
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

if [[ ! -f $V/scenarios.jsonl ]]; then
  $PY -m consulttrace.gen.plan --config $CFG --out $V/scenarios.jsonl || exit 1
fi
# the plan on disk must be exactly what the current config produces (no silent mix of two designs)
$PY - "$CFG" "$V/scenarios.jsonl" <<'EOF' || exit 1
import json, sys, yaml
from consulttrace.gen import plan
scens, _ = plan.build(yaml.safe_load(open(sys.argv[1])))
disk = [json.loads(l)["scenario_hash"] for l in open(sys.argv[2])]
if [s["scenario_hash"] for s in scens] != disk:
    sys.exit(f"{sys.argv[2]} differs from what {sys.argv[1]} produces now: move the old v2 folder away or restore the config")
print(f"plan ok: {len(disk)} scenarios match {sys.argv[1]}")
EOF

GEN="$PY -u -m consulttrace.gen.run_generation --scenarios $V/scenarios.jsonl --out-dir $V/raw --gen-config $CFG ${BATCH:+--batch-size $BATCH}"
validate() { $PY -m consulttrace.gen.parse_validate --scenarios $V/scenarios.jsonl --raw $V/raw/*.jsonl --out $V/notes_validated.jsonl --failed-ids $V/failed_ids.txt; }

if [[ $MODE == pilot ]]; then
  $PY - "$V/scenarios.jsonl" "$N" > "$V/pilot_ids.txt" <<'EOF'
import json, sys
s = sorted((json.loads(l) for l in open(sys.argv[1])), key=lambda r: r["order"])
print("\n".join(r["scenario_id"] for r in s[: int(sys.argv[2])]))
EOF
  echo "pilot: $(wc -l < $V/pilot_ids.txt | tr -d ' ') scenarios ($V/pilot_ids.txt)"
  for attempt in 1 2 3; do
    if [[ $attempt -eq 1 ]]; then
      $GEN --attempt 1 --ids-file $V/pilot_ids.txt || exit 1
    else
      [[ -s $V/failed_ids.txt ]] || break
      $GEN --attempt $attempt --ids-file $V/failed_ids.txt || exit 1
    fi
    validate || exit 1
  done
  $PY -m consulttrace.gen.v2_acceptance --label pilot || echo "!!! acceptance look failed (generation itself is fine)"
else
  for tier in 1 4; do   # 1 = dev, 4 = train (plan.PRIORITY)
    for attempt in 1 2 3; do
      if [[ $attempt -eq 1 ]]; then
        $GEN --priority $tier --attempt 1 || exit 1
      else
        [[ -s $V/failed_ids.txt ]] || break
        $GEN --priority $tier --attempt $attempt --ids-file $V/failed_ids.txt || exit 1
      fi
      validate || exit 1
    done
    echo "=== tier $tier done $(date +%H:%M:%S) ==="
  done
  $PY scripts/check_generation_complete.py $V
fi
echo "=== generate_v2 $MODE done $(date '+%F %T') ==="
