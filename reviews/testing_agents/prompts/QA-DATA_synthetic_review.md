# QA-DATA - blind manual review of 60 final synthetic notes (two stages)

Goal: an unbiased estimate of label quality and realism of the FINAL synthetic dataset (after validation, cross-family
audit, repairs and KB corrections), stratified over generators and splits (fixed seed, `scripts/sample_for_review.py`).

Stage 1 (blind; the answer key does not exist yet): read `reviews/testing_agents/qa_synthetic_sample_blind.md`
(60 notes, statements numbered with their section; no labels). Apply `docs/annotation_guidelines.md` v1.2 (sections 1-8,
including the A1-A10 adjudication rules) exactly as a careful clinician-annotator. For EVERY statement decide
CRITICAL vs not; for non-critical statements give the type (HISTORY, RULED_OUT, DONE_INPATIENT, INPATIENT_PLAN, OTHER);
mark `uncertain` where the text does not settle the timing. Also rate each note: realism 1-5 (would a clinician
believe a colleague wrote it?), internal contradictions (yes/no + which statements), clinical errors (unsafe dose,
wrong test, contradicting plan), segmentation problems (statement cut in the wrong place / merged).
Write `reviews/testing_agents/qa_synthetic_blind_labels.jsonl` (one row per statement: statement_id, binary, type,
uncertain, note) and `qa_synthetic_blind_notes.jsonl` (one row per note with the ratings). Then STOP and report.

Stage 2 (after the team generates `qa_synthetic_sample_key.md`): compare your blind labels with the dataset labels.
Do not change your Stage-1 files. For every statement where your label (CRITICAL, or the look-alike type) differs from the
dataset label, decide who is right under the guidelines: `dataset_error` / `reviewer_error` / `ambiguous`, give the
adjudicated label and the cause (`generator_wording`, `kb_label`, `kb_correction`, `audit_relabel`, `unplanted_content`,
`segmentation`, `guideline_ambiguity`, `reviewer_slip`). Write one row per disagreement to
`reviews/testing_agents/qa_synthetic_review[.partN].jsonl`: {statement_id, note_id, blind_binary, blind_type,
dataset_binary, dataset_type, provenance, verdict, adjudicated_binary, adjudicated_type, cause, why}, plus a short
narrative `qa_synthetic_review[.partN].md` with 5 concrete examples. The statistics (binary agreement and Cohen's kappa,
dataset label-error rate per statement and per note with 95% Wilson CIs, planted-item error rate, CRITICAL precision /
recall of the dataset labels against the adjudicated labels, errors by cause / generator / split / provenance / type,
overlap with the audit's flags, realism and contradiction rates) are computed deterministically from these files by
`PYTHONPATH=src .venv/bin/python -m consulttrace.eval.qa_synthetic_summary` →
`reviews/testing_agents/qa_synthetic_review_summary.json` (keys used by the deck: label_error_rate, label_error_rate_ci95,
n_statements_blind, critical_precision, critical_recall).
