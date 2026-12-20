# Provenance of the clinical knowledge base

| Step | Producer | Instructions / inputs | Output | Validation |
|---|---|---|---|---|
| Schema | written in the project (`_example_schema.yaml`, `src/consulttrace/kb.py`) | label set of `docs/annotation_guidelines.md` v1.0 | schema + validator | `python -m consulttrace.kb validate` |
| Drafting | 4 LLM agents (Claude Opus 5.5, reasoning "max"), 2 specialties each, prompted as clinical experts (instructions archived verbatim in `prompts/llm_agents/kb_authoring_*.md`) | schema, guidelines, the look-alike taxonomy; 16 archetypes per training specialty, 10 per held-out specialty; 2–4-sampleable critical items + typed look-alikes; optional `requires` | `<specialty>.yaml` (8 files; 116 archetypes, 1,001 critical + 1,654 look-alike facts) | schema validator; sampler dry runs |
| Clinical QA | 1 LLM testing agent (Claude Opus 5.5) given an internist + clinical-pharmacist persona — an LLM persona, not an independent human review (its launch instruction is not in the recovered log; its report states its method) | 24 archetypes (551 items) in depth + a KB-wide scan of 2,655 items against guidelines v1.2 | `reviews/testing_agents/qa_kb_audit.md`; its per-item rows `qa_kb_audit.jsonl` and the correction list `qa_kb_corrections_v1.{md,jsonl}` (git history, tag `midterm-v1`) | content strings checked against the KB by code |
| Corrections v1 | the project (decision D18): the QA list minus 3 relabels of IV-route-only therapy | the QA list `reviews/testing_agents/qa_kb_corrections_v1.jsonl` (git history, tag `midterm-v1`) | `corrections_v1.jsonl` (217 entries) | applied by `src/consulttrace/gen/kb_corrections.py` (unit-tested) |

The KB text itself is unchanged since data v1 (frozen). No KB v2 was written: the data-v2 design applied
`corrections_v1.jsonl` at sampling instead (items it would relabel are never planted; amendment 3 in
`configs/primary_comparisons.yaml`), and data v2 was rejected on its second pilot (decision D43), so v1 is the training data.
