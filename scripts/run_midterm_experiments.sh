#!/usr/bin/env bash
# All midterm experiments after data generation.
# Step 1 (completeness gate -> audit -> KB corrections -> finalize -> build) must succeed, otherwise nothing else runs.
# All output is appended to logs/experiments_midterm.log (no tee pipes). Run it detached from any terminal session.
# Then two lanes run in parallel (the GPU is shared with other jobs, so the big MLX models never overlap):
#   lane A (PyTorch/MPS): classical baselines -> Bio_ClinicalBERT -> BERT no-distractor ablation
#   lane B (MLX, one model at a time): prompted LLM baselines -> Stage 2 letters -> Qwen2.5-1.5B yes/no zero-shot -> LoRA
# and the evaluation, paired comparisons and dev-only error collection run when both lanes are done.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
LOG=logs/experiments_midterm.log
LOGA=logs/experiments_laneA.log
step() { echo "=== [$(date +%H:%M:%S)] $*" >> $LOG; }
# one automatic retry: an out-of-memory crash should not lose the whole run
# (LLM baselines resume from their saved raw responses; trained models restart)
retry() { "$@" || { echo "!!! [$(date +%H:%M:%S)] failed, retrying in 120 s: $*"; sleep 120; "$@"; }; }
step "1/5 completeness gate + audit + finalize (incl. KB corrections) + build datasets"
if ! bash scripts/audit_and_finalize_v1.sh >> $LOG 2>&1; then step "ABORT: step 1 failed (see above); nothing else was run"; exit 1; fi

step "2/5 lane A (classical baselines, Bio_ClinicalBERT, ablation) started in background -> $LOGA"
(
  echo "=== [$(date +%H:%M:%S)] A1 classical baselines"
  retry $PY -m consulttrace.baselines.run_classic
  echo "=== [$(date +%H:%M:%S)] A2 Bio_ClinicalBERT (full)"
  retry $PY -u -m consulttrace.models.bert_classifier --name bioclinicalbert --epochs 3 --seed 13
  echo "=== [$(date +%H:%M:%S)] A3 Bio_ClinicalBERT ablation: no distractors"
  retry $PY -u -m consulttrace.models.bert_classifier --name bioclinicalbert_no_distractors --train-filter no_distractors --epochs 3 --seed 13
  echo "=== [$(date +%H:%M:%S)] lane A DONE"
) > $LOGA 2>&1 &
LANE_A=$!

step "3/5 lane B: prompted LLM baselines, letters, Qwen2.5-1.5B zero-shot and LoRA"
REAL=data/processed/real_statements_silver.jsonl; SYN=data/processed/synthetic_statements.jsonl
retry $PY -u -m consulttrace.baselines.llm_prompt --model llama-3.3-70b --mode zero --data $REAL $SYN --splits real_dev,real_test,test_id,test_ood_generator,test_ood_specialty --max-notes 60 --name llm_llama70b_zero --batch-size 8 >> $LOG 2>&1
retry $PY -u -m consulttrace.baselines.llm_prompt --model llama-3.3-70b --mode few  --data $REAL $SYN --splits real_dev,real_test,test_id,test_ood_generator,test_ood_specialty --max-notes 60 --name llm_llama70b_few --batch-size 8 >> $LOG 2>&1
retry $PY -u -m consulttrace.baselines.llm_prompt --model gpt-oss-120b --mode zero --data $REAL --splits real_dev,real_test --name llm_gptoss120b_zero --batch-size 8 >> $LOG 2>&1
retry $PY -u -m consulttrace.baselines.llm_prompt --model qwen2.5-1.5b --mode zero --data $REAL $SYN --splits real_dev,real_test,test_id,test_ood_generator,test_ood_specialty --name llm_qwen2.5-1.5b_zero --batch-size 16 >> $LOG 2>&1
retry $PY -u -m consulttrace.baselines.llm_prompt --model qwen2.5-1.5b --mode few  --data $REAL $SYN --splits real_dev,real_test,test_id,test_ood_generator,test_ood_specialty --name llm_qwen2.5-1.5b_few --batch-size 16 >> $LOG 2>&1
step "lane B: Stage 2 letters pilot"
retry $PY -u -m consulttrace.gen.letters --n-notes 250 >> $LOG 2>&1
step "lane B: Qwen2.5-1.5B matched zero-shot yes/no scoring (no training)"
retry $PY -u -m consulttrace.models.lora_qwen --name qwen2.5-1.5b_yesno_zero --no-adapter >> $LOG 2>&1
step "lane B: Qwen2.5-1.5B + LoRA (trained on synthetic train)"
retry $PY -u -m consulttrace.models.lora_qwen --name qwen2.5-1.5b_lora --epochs 1 --seed 13 >> $LOG 2>&1
step "waiting for lane A (pid $LANE_A)"
wait $LANE_A
cat $LOGA >> $LOG
step "4/5 evaluate (with prediction-coverage checks)"
if ! $PY -m consulttrace.eval.evaluate --models majority rules_section rules_section_cues rules_section_cues@realdev tfidf_lr tfidf_lr@realdev tfidf_lr_no_distractors tfidf_lr_no_distractors@realdev bioclinicalbert bioclinicalbert@realdev bioclinicalbert_no_distractors bioclinicalbert_no_distractors@realdev llm_llama70b_zero llm_llama70b_few llm_gptoss120b_zero llm_qwen2.5-1.5b_zero llm_qwen2.5-1.5b_few qwen2.5-1.5b_yesno_zero qwen2.5-1.5b_yesno_zero@realdev qwen2.5-1.5b_lora qwen2.5-1.5b_lora@realdev >> $LOG 2>&1; then
  step "ABORT: evaluate reported coverage problems or failed (see above); nothing else was run"; exit 2
fi
step "5/5 paired comparisons (primary ones pre-registered in configs/primary_comparisons.yaml) + dev-only error collection"
PAIRS_REAL="qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev bioclinicalbert@realdev:llm_llama70b_zero bioclinicalbert@realdev:llm_llama70b_few bioclinicalbert@realdev:llm_gptoss120b_zero qwen2.5-1.5b_lora@realdev:llm_llama70b_zero bioclinicalbert@realdev:bioclinicalbert_no_distractors@realdev tfidf_lr@realdev:tfidf_lr_no_distractors@realdev bioclinicalbert@realdev:rules_section bioclinicalbert@realdev:tfidf_lr@realdev"
PAIRS_SYN="qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero bioclinicalbert:llm_llama70b_zero bioclinicalbert:bioclinicalbert_no_distractors tfidf_lr:tfidf_lr_no_distractors bioclinicalbert:tfidf_lr"
$PY -m consulttrace.eval.compare --split real_test --pairs $PAIRS_REAL >> $LOG 2>&1
for sp in test_id test_ood_generator test_ood_specialty; do $PY -m consulttrace.eval.compare --split $sp --pairs $PAIRS_SYN >> $LOG 2>&1; done
$PY -m consulttrace.eval.collect_errors --split real_dev --models rules_section tfidf_lr@realdev bioclinicalbert@realdev qwen2.5-1.5b_lora@realdev llm_llama70b_zero llm_llama70b_few llm_gptoss120b_zero qwen2.5-1.5b_yesno_zero@realdev >> $LOG 2>&1
$PY -m consulttrace.eval.collect_errors --split dev --models rules_section tfidf_lr bioclinicalbert qwen2.5-1.5b_lora >> $LOG 2>&1
step "DONE"
