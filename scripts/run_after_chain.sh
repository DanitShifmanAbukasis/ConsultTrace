#!/usr/bin/env bash
# GPU work that must wait until scripts/run_midterm_experiments.sh has finished completely (its exact DONE marker):
#   1. Llama-3.3-70B few-shot baseline: the chain's run failed twice with a Metal out-of-memory error (batch 8, long
#      2-shot prompts, while BERT trained on the same GPU). Resumed from its saved raw responses with batch size 2, alone on
#      the GPU; then evaluated, compared (exploratory) and added to the real-dev error collection.
#   2. Exploratory prompt control (decision D26): Llama-3.3-70B zero-shot with the guideline labelling rules in the prompt,
#      real notes only; evaluated and compared with BERT and with the plain prompt.
#   3. Extra Bio_ClinicalBERT seeds 14 and 15 (robustness), after the LLMs so the two never share the GPU.
# Usage: bash scripts/run_after_chain.sh   (run detached); then bash scripts/post_experiments.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
LOG=logs/after_chain.log
step() { echo "=== [$(date +%H:%M:%S)] $*" >> $LOG; }
step "waiting for run_midterm_experiments.sh to finish"
until grep -qE '^=== \[[0-9:]+\] DONE$' logs/experiments_midterm.log 2>/dev/null; do sleep 60; done
REAL=data/processed/real_statements_silver.jsonl; SYN=data/processed/synthetic_statements.jsonl
step "Llama-3.3-70B few-shot (resume, batch size 2)"
if $PY -u -m consulttrace.baselines.llm_prompt --model llama-3.3-70b --mode few --data $REAL $SYN \
     --splits real_dev,real_test,test_id,test_ood_generator,test_ood_specialty --max-notes 60 --name llm_llama70b_few \
     --batch-size 2 >> $LOG 2>&1; then
  $PY -m consulttrace.eval.evaluate --models llm_llama70b_few >> $LOG 2>&1
  $PY -m consulttrace.eval.compare --split real_test --pairs bioclinicalbert@realdev:llm_llama70b_few >> $LOG 2>&1
  $PY -m consulttrace.eval.collect_errors --split real_dev --models rules_section tfidf_lr@realdev bioclinicalbert@realdev \
      qwen2.5-1.5b_lora@realdev llm_llama70b_zero llm_llama70b_few llm_gptoss120b_zero qwen2.5-1.5b_yesno_zero@realdev >> $LOG 2>&1
else
  step "!!! Llama few-shot failed again (see above); continuing"
fi
step "Llama-3.3-70B zero-shot + labelling rules (D26, real notes only)"
if $PY -u -m consulttrace.baselines.llm_prompt --model llama-3.3-70b --mode zero --prompt rules --data $REAL \
     --splits real_dev,real_test --name llm_llama70b_rules_zero --batch-size 4 >> $LOG 2>&1; then
  $PY -m consulttrace.eval.evaluate --models llm_llama70b_rules_zero >> $LOG 2>&1
  $PY -m consulttrace.eval.compare --split real_test --pairs bioclinicalbert@realdev:llm_llama70b_rules_zero \
      llm_llama70b_rules_zero:llm_llama70b_zero >> $LOG 2>&1
else
  step "!!! rules-prompt run failed (see above); continuing with the seeds"
fi
for s in 14 15; do
  step "Bio_ClinicalBERT seed $s"
  $PY -u -m consulttrace.models.bert_classifier --name "bioclinicalbert_s$s" --epochs 3 --seed "$s" >> $LOG 2>&1 \
    || step "!!! seed $s failed"
done
step "AFTER-CHAIN DONE"
