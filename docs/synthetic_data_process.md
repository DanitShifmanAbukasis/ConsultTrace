# Synthetic data process — the course's 13 steps, applied

Source standard: the course guide [Synthetic Data Generation](https://www.apartsin.com/teaching/guides/synthetic-data-generation.html) ("make it on purpose", 13 steps in 4 phases).
Each row: what the step asks, what ConsultTrace does, and where the evidence is. Numbers that depend on the final
run are read from the files named in the last column (they are not repeated here so this page cannot go stale).

| # | Step (guide) | What we did | Evidence / files |
|---|---|---|---|
| **Phase 1** | **Plan before you generate** | | |
| 1 | Look for real data first | Real data is the test set: 80 consult-type notes (69 specialist consults + 11 admission H&Ps; 72 inpatient) selected from MTSamples (4,999 rows → 2,357 unique → 80; each candidate screened once by one of two LLM agents), double-annotated. MIMIC-IV-Note needs credentialed access → not in the core plan. Real data alone is too small and has no look-alike control → synthetic data for training and controlled tests. | `src/consulttrace/real/`, `data/real/`, `docs/decisions_log.md` D12–D13 |
| 2 | Decide the labels and the variety up front | Label set fixed before generation (CRITICAL with 6 subtypes; HISTORY, RULED_OUT, DONE_INPATIENT, INPATIENT_PLAN, OTHER); variety axes chosen up front: 8 specialties, 116 archetypes, admission contexts, note format (4), length (3), abbreviation density (3), author role (4), item placement and phrasing. | `docs/annotation_guidelines.md`, `configs/kb/`, `src/consulttrace/gen/scenario.py` |
| 3 | Split variables into "the answer" and "the rest" | The answer = the sampled items with their labels (2–4 critical + 3–6 look-alikes, ≥1 entity-matched pair). The rest = style knobs sampled independently of the label (format, length, author, abbreviations, section placement, explicit timing cue on/off). | `gen/scenario.py`, `data/synthetic/v1/scenarios.jsonl` |
| 4 | Change the values, not fixed blocks of text | Every fact is a KB value (drug, dose, test, interval) combined per scenario; the LLM writes the prose around them; no templates are pasted into notes. | `configs/kb/*.yaml` (1,001 critical + 1,654 look-alike facts) |
| 5 | Turn fuzzy words into a checklist | "Realistic, correctly labelled note" became deterministic checks: item sentence found (exact / normalised / ≥0.88 similar), aligned to exactly one statement, no label words leaked, every number of the item kept (recorded, not enforced), no two items in one statement, length within bounds; plus the cross-family audit questions A/B/C. | `gen/parse_validate.py`, `gen/audit.py`, `data/synthetic/v1/notes_validated.jsonl` (`checks`) |
| **Phase 2** | **Make the data under control** | | |
| 6 | Test the idea on a few examples before writing the pipeline | Prompt iterated on a handful of scenarios, reading every output, before the batch pipeline existed: three prompt versions (v1 KB shorthand copied; v2 inline tags misused; v3 items block + note copying each sentence verbatim). | `docs/generator_pilot.md`, `prompts/archive/`, `docs/decisions_log.md` D7 |
| 7 | Use an API to make it repeatable | All generation runs locally through one wrapper (MLX, open weights): seeded per batch (sha1 of the first scenario hash + attempt; up to 48 notes share a seed), prompt version and model repo logged with every raw output; raw outputs are therefore reproducible as data from `raw/*.jsonl` onward, not bit-exactly regenerable. | `gen/llm.py`, `gen/run_generation.py`, `data/synthetic/v1/raw/*.jsonl`, `configs/models.yaml` |
| 8 | Train your own generator when prompting isn't enough | Not needed: prompting + validation + ≤3 attempts reaches high yield for the two training generators; a fine-tuned generator stays a fallback. | `reports/eda/` (funnel), `data/synthetic/v1/finalize_summary.json` |
| 9 | (Images) steer with a control signal | Text analogue: the structured scenario (items block, sections, style knobs) is the control signal; the generator must reproduce each item sentence verbatim so labels attach to known spans. | `gen/prompts.py` (`note_v3`) |
| **Phase 3** | **Grow it safely** | | |
| 10 | Make a little, then look | Pilot of 8 identical scenarios × 5 generator models read by hand before any scale-up (pass 6/8, 6/8, 2/8, 1/8, 0/8) → Gemma-4 + gpt-oss for training, Qwen3.6 held out as a test-only generator; Nemotron added unplanted recommendations; GLM broke the format. | `docs/generator_pilot.md`, `data/synthetic/pilot_v3/` |
| 11 | Debug on a few before scaling up | Segmenter fixed twice (units ending sentences; Markdown and colon-less headers); embedded-item rule; KV-cached prefix and disabled Gemma thinking; generation then ran in 4 priority tiers (eval splits first), each with ≤3 attempts. | `segment.py`, `scripts/generate_v1.sh`, `logs/generate_v1.log`, decisions D9, D14–D15 |
| **Phase 4** | **Check and choose** | | |
| 12 | Look at the data with your own eyes | (a) Cross-family LLM audit of every note (labels + contamination; repairs/exclusions). (b) Testing agents: clinical audit of the KB (551 items) → label corrections; blind review of 60 final notes with an answer key. (c) EDA with 8 objectives incl. realism, leakage and shortcut probes. (d) The planned team read in the offline annotation tool was superseded by the AI judge panel, validated on 30 synthetic notes with known labels (D37). | `reviews/testing_agents/`, `configs/kb/corrections_v1.jsonl`, `reports/eda/EDA_report_public.html`, `annotation_tool/`, `data/synthetic/panel_validation/` |
| 13 | Try a few methods, keep the best | 5 generator models and 3 prompt versions compared on the same scenarios; data v2 (cue rates, more in-hospital look-alikes, longer notes) was tested against v1 with six pre-registered acceptance criteria in two 96-note pilots and rejected (C5 failed; D43), so v1 stays the training data. | `docs/generator_pilot.md`, `data/synthetic/v2/acceptance.md` |

## Known weaknesses (from our own EDA and QA, not hidden)
* Synthetic notes are shorter, more numeric and easy to tell from real notes (classifier two-sample AUC ≈ 1.0).
* Timing cue words are over-signalled in synthetic text (a possible shortcut); the base rate of CRITICAL statements is
  higher than in real notes; in-hospital plans per critical statement are far fewer than in real notes.
* KB labels contradicted the annotation rules for some drug-start statements (QA-KB audit); fixed for data v1 by
  documented label corrections (D18). No KB v2 was written: the data-v2 design applied the same corrections at sampling
  (items they would relabel are never planted; amendment 3), and data v2 was rejected on its second pilot (D43).
* Real labels: the midterm reference was silver (LLM annotators + adjudicator; κ is an upper bound); the planned human
  verification was superseded by a five-judge AI panel (D37; approved by the course instructor, D41), whose labels are
  the final reference — also LLM-made, so not human ground truth (README §4.4).
