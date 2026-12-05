#!/usr/bin/env bash
# Downloads all model weights used by ConsultTrace into the default HF cache (~/.cache/huggingface).
# Usage: bash scripts/download_models.sh [group]   (group: pilot | baseline | all; default all)
set -uo pipefail
HF="$(dirname "$0")/../.venv/bin/hf"
REV="$(dirname "$0")/../configs/model_revisions.yaml"
rev() { grep -E "^$1:" "$REV" 2>/dev/null | head -1 | awk '{print $2}'; }  # the snapshot used for the midterm runs
dl() { local r; r="$(rev "$1")"; echo "[$(date +%H:%M:%S)] START $1 ${r:+@ $r}";
       "$HF" download "$1" ${r:+--revision "$r"} ${2:-} >/dev/null 2>&1 && echo "[$(date +%H:%M:%S)] DONE  $1" || echo "[$(date +%H:%M:%S)] FAIL  $1"; }
GROUP="${1:-all}"
if [[ "$GROUP" == "pilot" || "$GROUP" == "all" ]]; then
  dl emilyalsentzer/Bio_ClinicalBERT &
  dl mlx-community/Qwen3.6-35B-A3B-4bit &
  wait
  dl mlx-community/gemma-4-26b-a4b-it-4bit &
  dl mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit &
  wait
  dl mlx-community/Llama-3.3-70B-Instruct-4bit &
  dl sentence-transformers/all-mpnet-base-v2 &
  wait
  dl mlx-community/gpt-oss-120b-MXFP4-Q8
fi
if [[ "$GROUP" == "baseline" || "$GROUP" == "all" ]]; then
  dl Qwen/Qwen2.5-1.5B-Instruct &
  dl mlx-community/Qwen2.5-1.5B-Instruct-bf16 &
  wait
fi
echo "[$(date +%H:%M:%S)] ALL DONE ($GROUP)"
