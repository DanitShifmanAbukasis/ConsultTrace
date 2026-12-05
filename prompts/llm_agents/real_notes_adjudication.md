# Adjudication of the real-note labels (annotator A vs annotator B)

*Launch instruction of one LLM agent: Claude Opus 5.5 (`claude-opus-5.5`), started on 2026-11-28 at 08:47 UTC from the GitHub Copilot app. The text below the line is verbatim from the session log, except that absolute machine paths were replaced by `<PROJECT_ROOT>` or `~`. Follow-up messages to the agent, if any, are not included. Index, provenance and the working files the instruction names: [`prompts/README.md`](../README.md).*

---

You are the ADJUDICATOR (senior hospitalist) for the ConsultTrace real-note annotation. Two independent annotators (A and B) labelled all 4,559 statements of 80 real MTSamples consultation notes. You resolve every statement on the worklist.

## Read first
- <PROJECT_ROOT>/docs/annotation_guidelines.md — ALL sections, especially section 8 "Adjudication rules (v1.2)", which settle the recurring ambiguities both annotators reported. Apply section 8 where it applies; otherwise sections 1–7.
- The annotators' issue reports: <PROJECT_ROOT>/data/real/annotation/A/batch_*_guideline_issues.md and .../B/batch_*_guideline_issues.md.

## Input
<PROJECT_ROOT>/data/real/annotation/adjudication_worklist.jsonl — 214 statements where A and B disagree on the label (87), disagree on the CRITICAL subtype, or either flagged `uncertain`. Each row has statement_id, note_id, section, text and both annotators' label/subtype/uncertain/comment. For context, read the full note: it is the record with "id" == note_id in <PROJECT_ROOT>/data/real/real80.jsonl (field "text"); statement offsets are in <PROJECT_ROOT>/data/real/real80_statements.jsonl. Always read the surrounding note before deciding — timing and setting decide CRITICAL vs INPATIENT_PLAN.

## Output
1. <PROJECT_ROOT>/data/real/annotation/adjudicated/adjudications.jsonl — one JSON object per worklist statement (exactly 214 lines): {"statement_id", "label", "subtype" (CRITICAL only, else null), "uncertain" (true only if still genuinely undecidable after v1.2), "rule" (e.g. "A1", "A6", "sec7", "sec4.5" — the rule you applied), "rationale" (≤20 words)}. Labels: CRITICAL, HISTORY, RULED_OUT, DONE_INPATIENT, INPATIENT_PLAN, OTHER; subtypes: MED_START, MED_CHANGE, FOLLOW_UP_TEST, FOLLOW_UP_VISIT, MONITORING, RESTRICTION.
2. <PROJECT_ROOT>/data/real/annotation/adjudicated/adjudication_report.md — short report: counts of decisions by (A label, B label) → final label; how many times you sided with A, with B, or with neither; the 8 most instructive cases (id, text, decision, rule); and any remaining guideline gaps.
Validate with python: 214 unique ids exactly matching the worklist, valid enums, subtype present iff CRITICAL.
Final message: the decision summary (sided with A / B / neither, final CRITICAL count among worklist items, still-uncertain count).
