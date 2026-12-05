# QA-KB testing agent — instruction RECONSTRUCTED (not verbatim)

> **Reconstructed on 2026-11-29 (after an internal review).** The launch message of this agent is not in the session log, so it could
> not be archived verbatim like the other files in this folder. This file restates the task **from the agent's own two
> reports**, `reviews/testing_agents/qa_kb_audit.md` (§1 "Scope and method") and
> `reviews/testing_agents/qa_kb_corrections_v1.md` ("Scope and rules applied"); the wording is ours, the scope, rules and
> outputs are as those reports state them. Its output `qa_kb_corrections_v1.jsonl` (220 records; 89 KB items relabelled in
> data v1, decision D18) is what turned many drug starts into CRITICAL training labels.

**Agent.** Claude Opus 5.5 (reasoning effort "max"), the same model that wrote the knowledge base and that labels the real
notes, given an internist + clinical-pharmacist persona. It is an LLM persona, not a human or independent review.

**Task 1 — audit a fixed sample of the knowledge base.**
* Read `configs/kb/*.yaml` (8 specialties, 116 archetypes), the schema `configs/kb/_example_schema.yaml`,
  `docs/annotation_guidelines.md` v1.2 and how the items are used (`src/consulttrace/gen/scenario.py`,
  `gen/prompts.py`, `configs/generation_v1.yaml`).
* Audit every item of a fixed sample: positions 1, 6 and 11 of the 16-archetype files and 1, 5 and 9 of the 10-archetype
  files (24 archetypes, 551 items), plus each archetype's key findings and admission contexts.
* Per item, flag `label_correct`, `binary_flip_risk`, `clinically_correct`, `any_subset_ok` and `severity`
  (definitions in the report's §1); report rates with 95% Wilson intervals and archetype-level rates.
* Write `reviews/testing_agents/qa_kb_audit.md` and `.jsonl`; modify no other file.

**Task 2 (follow-up) — a KB-wide correction list for data v1.**
* Scan all 116 archetypes and 2,655 items; apply guideline v1.2 literally, with the A-rules overriding section 7
  (A1 drug starts that continue after discharge, with its listed exceptions; A2 / rule 1; A3 pending results; A4, A5, A7;
  A6 as `relabel_if_no_explicit_cue`).
* Calibrate the boundaries on `real_dev` silver labels only (never `real_test`).
* Do not edit the KB files: write the corrections to `reviews/testing_agents/qa_kb_corrections_v1.{md,jsonl}`, to be
  applied at build time (`configs/kb/corrections_v1.jsonl`, decision D18). Do not relabel borderline or flip-risk-only
  items; leave them documented in the audit.
