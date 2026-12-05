# Prompts and LLM-agent instructions

LLMs were used at every stage of this project: they wrote the synthetic notes, drafted the clinical knowledge base (KB),
screened and labelled the real notes, reviewed the synthetic labels and categorised the errors. This index lists every
prompt or instruction behind data, labels or a reported result, so that each LLM step can be checked.

## Synthetic data

| Step | Prompt or instruction | Model(s) |
|---|---|---|
| Clinical knowledge base, two specialties per agent | [`llm_agents/kb_authoring_*.md`](llm_agents/) (4 files) | Claude Opus 5.5 (LLM agents) |
| Clinical QA of the KB → `configs/kb/corrections_v1.jsonl` (decision D18) | [`llm_agents/kb_clinical_qa_RECONSTRUCTED.md`](llm_agents/kb_clinical_qa_RECONSTRUCTED.md) — **reconstructed, not verbatim** (see below) | Claude Opus 5.5 (LLM agent) |
| Note generation | [`../src/consulttrace/gen/prompts.py`](../src/consulttrace/gen/prompts.py) (`note_v3`, the version recorded for every note in `data/synthetic/v1/notes_final.jsonl`; the rendered prompt is stored with every note) | Gemma-4-26B-A4B, gpt-oss-120B, Qwen3.6-35B-A3B (local) |
| Earlier note-generation prompts (pilot only; their history is in the docstring of `gen/prompts.py`) | [`archive/prompts_note_v1.py`](archive/prompts_note_v1.py), [`archive/prompts_note_v2.py`](archive/prompts_note_v2.py) | — |
| Cross-family label audit (a model never audits its own notes) | [`../src/consulttrace/gen/audit.py`](../src/consulttrace/gen/audit.py) (`audit_v1`) | the generators, crossed |
| Stage 2 pilot letters (written by a model of another family than the note's generator) | [`../src/consulttrace/gen/letters.py`](../src/consulttrace/gen/letters.py) (`letter_v1`) | Gemma-4-26B-A4B, gpt-oss-120B |
| Blind two-stage QA of a 60-note sample (QA-DATA) | [`../reviews/testing_agents/prompts/QA-DATA_synthetic_review.md`](../reviews/testing_agents/prompts/QA-DATA_synthetic_review.md) | Claude Opus 5.5 (LLM agents) |

## Real notes (MTSamples)

| Step | Instruction | Model |
|---|---|---|
| Screening of the candidate notes (one agent per half; no double screening) | [`llm_agents/real_notes_screening_part1.md`](llm_agents/real_notes_screening_part1.md), [`part2`](llm_agents/real_notes_screening_part2.md) | Claude Opus 5.5 (LLM agents) |
| Two independent annotators, A and B, 4 batches each | [`llm_agents/real_notes_annotator_A_batch1.md`](llm_agents/real_notes_annotator_A_batch1.md) … [`real_notes_annotator_B_batch4.md`](llm_agents/real_notes_annotator_B_batch4.md) | Claude Opus 5.5 (LLM agents) |
| Adjudication of A vs B → silver labels | [`llm_agents/real_notes_adjudication.md`](llm_agents/real_notes_adjudication.md) | Claude Opus 5.5 (LLM agent) |

Two calls of one model are not two independent annotators: the real-note labels are **silver** (README §4.2).

## Baselines and analyses

| Step | Prompt | Model(s) |
|---|---|---|
| Prompted LLM baselines (zero- and few-shot) | [`../src/consulttrace/baselines/llm_prompt.py`](../src/consulttrace/baselines/llm_prompt.py) (`llm_baseline_v1`) | Llama-3.3-70B, Qwen2.5-1.5B, gpt-oss-120B |
| Error categories on real dev | [`../results/error_analysis/prompts/error_analysis_agent.md`](../results/error_analysis/prompts/error_analysis_agent.md) | Claude Opus 5.5 (LLM agent) |

## Provenance of `llm_agents/`

* The agents ran on 2026-11-28 (Claude Opus 5.5, reasoning effort "max"), started from the GitHub Copilot app with
  written instructions. On 2026-11-29 their launch instructions were extracted verbatim from the session log. Each file
  keeps that text unchanged below its first line; the header was rewritten on 2026-12-03 to drop chat-session and
  tool-call identifiers, which identify the session, not the method. Absolute machine paths had already been replaced by
  `<PROJECT_ROOT>` or `~`. Follow-up messages to an agent, if any, are not included.
* `kb_clinical_qa_RECONSTRUCTED.md` is **not verbatim**: the launch message of the KB-QA agent was not in the session log,
  so its task was restated on 2026-11-29 from the agent's own reports. Of those reports, the audit
  ([`../reviews/testing_agents/qa_kb_audit.md`](../reviews/testing_agents/qa_kb_audit.md)) and the corrections that were
  applied ([`../configs/kb/corrections_v1.jsonl`](../configs/kb/corrections_v1.jsonl)) are in this repository.
* Because the instructions are verbatim, they name working files that are not part of this repository: the project brief
  `docs/00_project_brief.md`; the screening views and annotation packets, which repeat MTSamples text (git-ignored); the
  per-agent screening outputs, merged into [`../data/real/screening/screen_all.jsonl`](../data/real/screening/screen_all.jsonl);
  and the QA list `reviews/testing_agents/qa_kb_corrections_v1.*`. The rules the annotators applied are
  [`../docs/annotation_guidelines.md`](../docs/annotation_guidelines.md).
* Two instructions from the same session are not included because they are not part of the method: the literature
  search (its result is [`../docs/literature_review.md`](../docs/literature_review.md), drafted by an LLM research
  agent) and the instruction to build the annotation tool (the tool and its documentation are in
  [`../annotation_tool/`](../annotation_tool/)).
