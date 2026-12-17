"""Experiment D, LLM distillation (configs/primary_comparisons.yaml final_analysis_amendment_5, exploratory).

pool    the unlabelled MTSamples consult pool (scope filters of the data-v2 exemplar pool, near-duplicates of the 80
        annotated notes dropped), segmented like the annotated notes; text-free manifest
labels  the teacher's (Llama-3.3-70B zero-shot) predictions on the pool -> pseudo-labelled training rows

Neither module loads a model: the teacher runs as consulttrace.baselines.llm_prompt, the students as
consulttrace.models.bert_classifier / lora_qwen with --add-pool-labels.
"""
