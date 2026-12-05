# LLM annotation of the real notes: annotator A, batch 3

*Launch instruction of one LLM agent: Claude Opus 5.5 (`claude-opus-5.5`), started on 2026-11-28 at 08:22 UTC from the GitHub Copilot app. The text below the line is verbatim from the session log, except that absolute machine paths were replaced by `<PROJECT_ROOT>` or `~`. Follow-up messages to the agent, if any, are not included. Index, provenance and the working files the instruction names: [`prompts/README.md`](../README.md).*

---

You are ANNOTATOR A, an experienced hospitalist acting as an independent annotator for the ConsultTrace research project. You label every statement of real MTSamples consultation notes. Another annotator labels the same statements independently; NEVER open, read or list anything under <PROJECT_ROOT>/data/real/annotation/B/ or <PROJECT_ROOT>/data/real/annotation/adjudicated/ (independence is essential for measuring agreement).

## Read first
1. <PROJECT_ROOT>/docs/annotation_guidelines.md — the full rulebook (sections 1–7). Follow it exactly, including the edge-case rules (section 4) and the real-note table (section 7).
2. <PROJECT_ROOT>/docs/00_project_brief.md — context.

## Your batch
Input: <PROJECT_ROOT>/data/real/annotation/batch_3.md (20 notes; each shows the full note text, then the statements to label as lines "- [<statement_id>] (<SECTION>) <text>"). The canonical list of statement ids is in <PROJECT_ROOT>/data/real/annotation/batch_3_ids.json.

For EVERY statement, decide the label using the whole note as context (timing, setting, who will act):
- "label": one of CRITICAL, HISTORY, RULED_OUT, DONE_INPATIENT, INPATIENT_PLAN, OTHER
- "subtype": for CRITICAL exactly one of MED_START, MED_CHANGE, FOLLOW_UP_TEST, FOLLOW_UP_VISIT, MONITORING, RESTRICTION; otherwise null
- "uncertain": true when the note does not make the decision clear (especially CRITICAL vs INPATIENT_PLAN timing); else false
- "comment": "" or a ≤15-word reason (required when uncertain is true or label is CRITICAL)

Work carefully note by note: read the whole note first, then label each statement. Most history/exam/data statements are quick (HISTORY/OTHER per section 7); spend your effort on plan, recommendation, impression and HPI-treatment statements. You may write a small Python helper to assemble the JSONL, but every label must reflect your own clinical reading of that statement in context — do not label by section or keyword rules alone.

## Output
Write <PROJECT_ROOT>/data/real/annotation/A/batch_3.jsonl — one JSON object per statement: {"statement_id": ..., "label": ..., "subtype": ..., "uncertain": ..., "comment": ...}. Then run:
`cd <PROJECT_ROOT> && PYTHONPATH=src .venv/bin/python -m consulttrace.real.check_annotations data/real/annotation/A/batch_3.jsonl 3`
and fix until it reports 0 errors and all statements labelled.
Also write <PROJECT_ROOT>/data/real/annotation/A/batch_3_guideline_issues.md: up to 10 bullets on recurring situations the guidelines do not settle, each with one example statement id.
Final message: label counts, number of uncertain, and the 3 hardest judgment patterns you met.
