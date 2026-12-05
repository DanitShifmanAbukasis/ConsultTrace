#!/usr/bin/env bash
# Deterministic steps after scripts/run_midterm_experiments.sh has finished (and, for the final build, after
# scripts/run_after_chain.sh: Llama few-shot rerun + BERT seeds; scripts/run_lora_seeds.sh: LoRA seeds):
#   extra BERT seeds -> evaluate + exploratory paired comparisons against Llama-70B zero-shot
#   pre-registered sensitivity analyses (decision D25)
#   result figures, README tables, both decks (full + short) built, rendered and exported to PDF, README visuals
# CPU only: no model is loaded. Run it again after the error-analysis agent has written results/error_analysis/.
# Usage: bash scripts/post_experiments.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
grep -qE '^=== \[[0-9:]+\] DONE$' logs/experiments_midterm.log || { echo "run_midterm_experiments.sh has not finished (no DONE in logs/experiments_midterm.log)"; exit 1; }
if grep -q "COVERAGE PROBLEMS" logs/experiments_midterm.log; then echo "evaluate reported COVERAGE PROBLEMS in logs/experiments_midterm.log"; exit 2; fi

SEEDS=()
PAIRS=()
for s in 14 15; do
  if [ -f "results/predictions/bioclinicalbert_s$s/real_test.jsonl" ]; then
    SEEDS+=("bioclinicalbert_s$s" "bioclinicalbert_s$s@realdev"); PAIRS+=("bioclinicalbert_s$s@realdev:llm_llama70b_zero"); fi
  if [ -f "results/predictions/qwen2.5-1.5b_lora_s$s/real_test.jsonl" ]; then  # LoRA seeds
    SEEDS+=("qwen2.5-1.5b_lora_s$s" "qwen2.5-1.5b_lora_s$s@realdev")
    PAIRS+=("qwen2.5-1.5b_lora_s$s@realdev:qwen2.5-1.5b_yesno_zero@realdev"); fi
done
if [ ${#SEEDS[@]} -gt 0 ]; then
  $PY -m consulttrace.eval.evaluate --models "${SEEDS[@]}"
  $PY -m consulttrace.eval.compare --split real_test --pairs "${PAIRS[@]}"
fi
$PY -m consulttrace.eval.sensitivity
$PY -m consulttrace.report.results_figures
$PY -m consulttrace.report.readme_tables
$PY -m consulttrace.report.build_midterm_deck
$PY -m consulttrace.report.build_short_deck
for deck in ConsultTrace_Midterm ConsultTrace_Midterm_short; do   # PDF = all slides, backups included (course: PPT + PDF)
  bash scripts/render_slides.sh "slides/midterm/$deck.pptx"
  cp "build/render/$deck/$deck.pdf" "slides/midterm/$deck.pdf"
done
$PY -m consulttrace.report.export_visuals
echo "post_experiments: done"
