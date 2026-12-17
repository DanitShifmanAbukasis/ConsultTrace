# `data/` — what each folder holds, what is public, and how to rebuild the rest

The data of ConsultTrace in four folders. **Public** = committed to this repository. **Local** = kept by the team and
git-ignored, always for the same reason: the file contains text of MTSamples notes, whose terms allow educational sharing
with credit and a link but do not address republication (README §4.3, [`../docs/publication_notes.md`](../docs/publication_notes.md)).
Every metric of the project can be recomputed from the public files: ids, splits, labels, votes and predictions carry no note
text, and text-free copies stand in for the text files (decision D36).

| Folder | What it holds | Public | Local only (why) |
|---|---|---|---|
| `raw/mtsamples/` | the MTSamples CSV (4,999 rows; Hugging Face mirror `harishnair04/mtsamples`) | `SHA256SUMS` | `mtsamples.csv` (MTSamples text; download it, see below) |
| `synthetic/v1/` | synthetic data v1, the training data: the generation plan (`scenarios.jsonl`, `plan_summary.json`), every rendered prompt and raw output (`raw/<generator>.jsonl`), validated notes, the cross-family audit (`audit/by_<auditor>.jsonl`), the final notes (`notes_final.jsonl`, `finalize_summary.json`, `failed_ids.txt`) and the Stage-2 letters (`letters/`) | everything | — |
| `synthetic/pilot_v3/` | the generator pilot (5 candidate models on the same scenarios; `docs/generator_pilot.md`) | everything | — |
| `synthetic/panel_validation/` | the AI judge panel on 30 synthetic notes with known labels: `sample.json`, the packets, every round's answers, the deliberation packets, transcripts, and `final/` (labels, round-0 majority labels, votes, statistics, manifest) | everything (synthetic text) | — |
| `synthetic/v2_pilot1/` | the first data-v2 pilot (prompt `note_v4`, 96 scenarios), kept for the record (amendment 6): acceptance check, audit, validated and final notes, and text-free copies of the plan (`scenarios_public.jsonl`) and of the raw records (`raw_public/`); `public_check.json` = the 6-gram leakage check of these copies | everything except the two files on the right | `scenarios.jsonl`, `raw/` (they carry the MTSamples style-exemplar excerpts given to the generator; `consulttrace.gen.public_v2` writes the public copies) |
| `synthetic/v2/` | data v2, **rejected** on its second pilot (decision D43): the second pilot (prompt `note_v5`, the same 96 scenarios) with the same layout as the first pilot; `acceptance.{json,md}` = the registered decision with both pilots' results, `acceptance_pilot.*` = the second pilot's check, `acceptance_v1_baseline.*` = the v1 full-size baseline. No full v2 exists, and no v2 note trains any model | everything except the two files on the right | `scenarios.jsonl`, `raw/` (as above) |
| `real/` (top level) | provenance of every real-note file (`PROVENANCE.md`), selection statistics (`mtsamples_stats.json`), and the SHA-256 lists `SHA256SUMS_corpus`, `SHA256SUMS_excluded`, `SHA256SUMS_withheld` | these files | `mtsamples_unique.jsonl`, `candidates.jsonl` (the de-duplicated corpus and the 198 candidates); `real80.jsonl`, `real80_statements.jsonl`, `real80_statements_segv1.jsonl` (the 80 annotated notes and their statements) — all MTSamples text |
| `real/screening/` | the screening decision for each of the 198 candidates (`screen_all.jsonl`: setting, note kind, include yes / maybe / no, a short reason) | everything | the screening views the agents read (`real/screening_view*.md`; they quote the notes) |
| `real/annotation/` | the midterm silver-label pipeline: annotators A and B per batch, their agreement, adjudications, label provenance, the re-segmentation map, the batch ids, and public versions of the reports | labels, ids, agreement, provenance; `guideline_issues_public.md`, `adjudicated/adjudication_report_public.md` | the original reports (quote the notes; SHA-256 in `SHA256SUMS_withheld`), the annotation packets and worklists |
| `real/labels/` | the label files of the 80 notes, one row per statement (id, label, subtype, source; no text): silver (`real80_silver.jsonl`, and `_segv1` before re-segmentation) and the frozen AI-panel labels of real_dev (`real80_panel_dev.jsonl`, `real80_panel_dev_r0maj.jsonl`); after the test phase also `real80_panel.jsonl`, its round-0 variant and `real80_panel.manifest.json` | everything | — |
| `real/panel/<phase>/` | the AI judge panel on the real notes (phase `dev`; phase `test` only after the systems freeze) | `final/`: labels, round-0 majority labels, votes, statistics, manifest (ids and labels only) | packets, every round's answers, deliberation packets, transcripts (they quote the notes; judges' reasons quote them too) |
| `real/distill/` | experiment D: the unlabelled pool of MTSamples consults outside the 80 (`pool_manifest.json`: filters, counts, per-note ids and near-duplicate checks), the teacher's pseudo-labels (Llama-3.3-70B zero-shot, `teacher/llama70b_zero_pool/`) and `teacher_summary.json` (113 notes, 5,867 statements, 67 labelled CRITICAL) | `pool_manifest.json`, `teacher_summary.json`, and the teacher's text-free prediction file and configuration (`teacher/*/pool.jsonl`, `config.json`) | `pool_notes.jsonl`, `pool_statements.jsonl`, the teacher's raw replies `teacher/*/raw_responses.jsonl` (MTSamples text) |
| `processed/` | the statement-level datasets every model and analysis reads: `synthetic_statements.jsonl` (all synthetic splits), `dataset_summary.json` (counts), `real80_notes_meta.jsonl` and `real_statements_silver_notext.jsonl` (text-free copies of the real notes and statements) | these four files | `real_statements_silver.jsonl`, `real_statements_panel_dev*.jsonl`, `pool_statements*.jsonl` (they repeat the statement text) |

Field definitions of the statement files: README §4 ("Fields"); labels: [`../docs/annotation_guidelines.md`](../docs/annotation_guidelines.md);
panel files: [`../docs/panel_protocol.md`](../docs/panel_protocol.md) §8.

## Rebuilding the local MTSamples files

From the repository root, with the environment of README §7 (`PYTHONPATH=src`):

```bash
.venv/bin/hf download harishnair04/mtsamples --repo-type dataset --revision 139c3fb2d00cd390766b15ff905f88dd40e0faee \
    --local-dir data/raw/mtsamples                                          # the dataset commit of the CSV below
(cd data/raw/mtsamples && shasum -a 256 -c SHA256SUMS)                     # the CSV the project used
.venv/bin/python -m consulttrace.real.mtsamples build --corpus-only         # mtsamples_unique.jsonl, candidates.jsonl
(cd data/real && shasum -a 256 -c SHA256SUMS_corpus)
```

The 80 annotated notes, their statements and the statement files of `processed/` were built by the frozen chain documented
step by step in [`real/PROVENANCE.md`](real/PROVENANCE.md) (selection → segmentation → re-segmentation → `data.build`); the
scripts refuse to overwrite existing outputs without `--force`. Check any rebuild against the recorded hashes with
`shasum -a 256 -c data/real/SHA256SUMS_excluded`. Rebuilding them byte for byte from the public inputs has not been
verified, so ask the team for the files if a hash differs. The pool of experiment D is rebuilt with
`python -m consulttrace.distill.pool` (and checked with `--check`). The public copies of the data-v2 plan identify every
style exemplar by its source note, section, length and SHA-1 (`consulttrace.gen.public_v2`), so the withheld excerpts can
be recovered from the rebuilt corpus and checked.

What needs the text, and what does not: the metrics, the final analysis, the notebooks and `consulttrace.eval.reproduce`
run on the public files; re-running inference on the real notes, the EDA, the AI-panel packets, the data-v2 generation and
the midterm decks need the local files.
