#!/usr/bin/env bash
# Cross-family audit (no model audits its own notes), then finalize + build statement datasets.
# Stops on the first failure (set -e): finalize/build never run on an incomplete generation or audit.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
V=data/synthetic/v1
$PY scripts/check_generation_complete.py $V
mkdir -p $V/audit
# one retry per audit pass (resume-safe: already audited notes are skipped); GPU memory is shared with other jobs
retry() { "$@" || { echo "!!! audit failed, retrying in 120 s"; sleep 120; "$@"; }; }
retry $PY -u -m consulttrace.gen.audit --notes $V/notes_validated.jsonl --auditor gpt-oss-120b --generators gemma-4-26b-a4b,qwen3.6-35b-a3b --out $V/audit/by_gpt-oss-120b.jsonl --batch-size 16
retry $PY -u -m consulttrace.gen.audit --notes $V/notes_validated.jsonl --auditor gemma-4-26b-a4b --generators gpt-oss-120b --out $V/audit/by_gemma-4-26b-a4b.jsonl --batch-size 24
$PY -m consulttrace.gen.finalize --version v1
$PY -m consulttrace.data.build --synthetic $V --real-labels silver
