# code-distill — experiment D (LLM distillation): pool, teacher labels, `--add-pool-labels`, LoRA `--score-splits`

Agent report, 2026-12-17. Implements `configs/primary_comparisons.yaml` → `final_analysis_amendment_5` (D_llm_distillation,
lora_scoring_scope). Scope (the only files changed): new `src/consulttrace/distill/{__init__,pool,labels}.py`,
`src/consulttrace/data/ablation.py` (additions only), `src/consulttrace/models/bert_classifier.py`,
`src/consulttrace/models/lora_qwen.py`, `.gitignore`, new `tests/test_distill.py`, this report. Data written:
`data/real/distill/pool_notes.jsonl`, `data/real/distill/pool_statements.jsonl`, `data/processed/pool_statements.jsonl`
(all git-ignored, MTSamples text) and `data/real/distill/pool_manifest.json` (text-free, to commit).

Not done, by design: no GPU work (no MLX import in new code; no LLM, LoRA or generation run; BERT only `--smoke --device
cpu`), no git commit. Not touched: `consulttrace/gen/prompts.py` (its exemplar pool is unchanged: sha1 `a6923c78e9ba`, as in
`results/qa/v2_exemplar_pool_vs_real_test.json`), `configs/primary_comparisons.yaml`, `scripts/queues/`, `logs/`,
`scripts/run_queue.py`, `results/`. **Firewall**: no label file was read to build the pool (the near-duplicate check uses
note text only, as registered); no real_test prediction or metric was computed (smoke runs drop real_test). No MTSamples text
appears in this report, the manifest, the tests (invented toy notes) or any committed file.

## 1. The pool (real run, `python -m consulttrace.distill.pool`)

| Step | Notes |
|---|---|
| MTSamples corpus (`data/real/mtsamples_unique.jsonl`) | 2,357 |
| … of which the 80 annotated notes (excluded by id; their corpus lines are not parsed) | 80 |
| **start**: consult-like and not annotated (`prompts.unlabelled_pool`) | **242** |
| `exclude_outpatient` (corpus flag) | 233 |
| `exclude_screened_settings: [outpatient]` | 142 |
| `exclude_categories` (11 categories) | **113** = after scope filters |
| near-duplicates of the 80 annotated notes (5-gram Jaccard ≥ 0.5) | **0 dropped** (max 0.0935, mts-3430) |
| **kept** | **113 notes, 5,867 statements** |

Statements per note: min 1 / median 50 / max 159; words per note: min 8 / median 482 / max 2,494 (3 notes are longer than
the longest annotated note, 1,579 words). 17 of the 113 notes were screened (specialty known), 96 were not.

**Check against the data-v2 exemplar pool** (asserted at every run): `build_exemplar_pool(v2 style_exemplars)[1]
["after_setting_and_category_filters"]` = 113 = our count (also asserted against the constant 113); all 46 exemplar source
notes are in our scope set and in the kept pool. The highest kept Jaccard (mts-3430, 0.0935) is the pair the registered
exemplar check found against real_test (0.093). **80-note exclusion check**: 80 ids in the metadata, 0 extra ids in
`real80.jsonl`, 0 pool notes or statements of an annotated note. Input SHA-256 equal `data/real/SHA256SUMS_*`
(`mtsamples_unique.jsonl` c1547b81…, `real80.jsonl` 83cd8c89…); `configs/generation_v2.yaml` 2268279e…716c = the hash
registered in amendment 3.

Outputs (SHA-256 also in the manifest): `pool_notes.jsonl` 113 rows (9425758…), `pool_statements.jsonl` 5,867 rows
(4355b424…), `data/processed/pool_statements.jsonl` 5,867 rows (3b6e3a32…). `--check` rebuilds in memory and exits 0
(deterministic); a rebuild that would change an existing output is refused without `--force`.

## 2. Design decisions

* **Reuse, no copy of prompts.py logic beyond the three filter lines.** Imported: `real80_splits`, `unlabelled_pool`,
  `MTS_POOL`, `SCREENING`, `_ID_PREFIX`, `_shingles`, `build_exemplar_pool` (check only); `data.build._rows_for_note`;
  `real.select.group_of`; `segment.segment_note`. `build_exemplar_pool` does not expose its filtered note set, so the three
  scope steps are re-applied in the same order with the same defaults, and equality is enforced by the check above.
* **Near-duplicates against all 80 notes**: every line of `real80.jsonl` is parsed (id, split, text only), as amendment 5
  registers; refuses if `real80.jsonl` and the metadata disagree on ids or splits. Manifest: per kept note id,
  n_statements, n_words, max Jaccard; dropped notes with the split of their nearest annotated note (none dropped).
* **Segmentation** exactly as `real/resegment.py`: `segment_note(text)`, headers dropped, `statement_id = <note>#<idx>`,
  fields idx/start/end/text/section/is_list_item/split ("pool")/specialty/specialty_group/segmenter (`seg_v3`). Checked:
  the same code reproduces the 4,592 annotated statement ids exactly, and the corpus text of the 80 notes equals `real80.jsonl`.
* **Processed rows** through `_rows_for_note` with `build_real`'s metadata layout: the same 25 keys in the same order as
  `real_statements_silver.jsonl` (verified on the file), `source` "real", `split` "pool", context fields prev/next/position;
  `binary`, `type`, `subtype`, `label_source` null (`_rows_for_note` needs an int, so a placeholder is reset to null).
  `specialty` = the screening agent's consulting_specialty (17 notes), else null.
* **llm_prompt needs no change**: in `--mode zero` it reads only split/note_id/statement_id/section/text (labels are read
  only by `few` and `realdev_shot`). Proven by running its real `main` on the pool file with a stub `LocalLLM` injected
  (MLX never imported, scratch output): 113 notes in batches of 8, files `pool.jsonl`, `config.json`, `raw_responses.jsonl`.
  The raw replies may quote statements → git-ignored; `pool.jsonl` (ids + 0/1) and `config.json` are text-free.
* **labels.py**: refuses a teacher that is not the registered one (model llama-3.3-70b, mode zero, prompt_version
  llm_baseline_v1, 0 shots, no `--max-notes` sampling, system prompt identical to `results/predictions/llm_llama70b_zero/
  config.json`, read only); refuses predictions for statements outside the pool, partial coverage of a note, and notes whose
  teacher statement list differs from the pool (llm_prompt's `statements_sig` in raw_responses; only these bookkeeping
  fields are used, never the reply text); refuses missing notes unless `--allow-missing-notes` (whole notes dropped and
  listed); **a note whose reply could not be parsed counts as missing** (llm_prompt writes pred 0 for all its statements,
  which would be false pseudo-negatives); refuses to replace an existing label file with different labels without `--force`.
* **Trainers** (`--add-pool-labels NAME_OR_PATH`): loader `ablation.load_pool_rows` → firewall `pool_rows_firewall`
  (SystemExit: a row outside split "pool", a row of one of the 80 annotated notes — ids from the line prefixes of
  `real80.jsonl` plus the text-free metadata —, a row without an int 0/1 `binary`, duplicate ids, empty file). The rows take
  the place of the S rows: BERT `bert_train_rows(..., real_rows=pool)` (appended; class weight recomputed), LoRA
  `lora_realized(..., real_rows=pool)` (every teacher positive + seeded `other_frac` of the teacher negatives, which are all
  OTHER; v1 validation sample; seeded shuffle). No fold → `heldout_index` = every real_dev row → v1 thresholds. Combining
  with `--add-real-fold` → SystemExit; LoRA `--adapter-from/--no-adapter` with it → SystemExit. Smoke: sampled like S rows.
  Record `pool_labels` = {labels, label_file, label_sha256, n_rows, n_pos, n_notes, label_source, annotated_notes_checked
  [, n_rows_after_smoke_sampling]} in the experiment log and in both prediction configs (`<name>`, `<name>@realdev`).
* **LoRA `--score-splits`** (default = all six; unknown split or missing dev/real_dev → SystemExit before anything else):
  `load_data` receives only the scored splits (a data-v2 run with `dev,real_dev,real_test` no longer loads the v1 fallback
  file), only they are scored and written; `scored_splits` is recorded in the log and both prediction configs.
* **Parser moved into `build_parser()`** in both trainers (identical arguments) so the defaults are testable.

## 3. Default behaviour = before (queued jobs)

* Parsed defaults of both trainers = the defaults captured from HEAD before the first edit, plus only the new keys
  (BERT `add_pool_labels: null`; LoRA `add_pool_labels: null`, `score_splits` = all six) — `test_trainer_defaults_unchanged`.
* Default BERT CPU smoke, HEAD `bert_classifier.py` (extracted to scratch) vs the new one: all 6 prediction files
  **byte-identical**; config/log differ only by `add_pool_labels: null` (and timings).
* LoRA default: `load_data` gets the same six splits (`test_lora_scores_only_the_requested_splits`, no MLX).
* All 42 trainer commands queued in `scripts/queues/lane{A,B}.txt` parse with the new code, pass the pre-data checks and
  request the six splits (dry run with `load_data` stubbed).
* Import check of the three modules after every edit step (helper → option → wiring; two small groups of independent
  one-line edits and the four docstring edits were checked together). Lane A started
  `bert_T1ls_v1_s14` during the edits (13:36:58) and runs normally; lane B moved to `v2_pilot_gen` (no trainer import).
* New default runs carry extra keys nobody reads: `add_pool_labels: null` (both), `score_splits` (LoRA config),
  `scored_splits` (LoRA log and prediction config). Stale `__pycache__` written by another process at 13:38 is invalid for
  the current sources (mtime/size), so it is ignored.

## 4. Readers of a LoRA folder scored with `dev,real_dev,real_test` (what I checked)

`write_preds` writes only the splits it is given (`@realdev`: only real splits) → `<name>/{dev,real_dev,real_test}.jsonl`,
`<name>@realdev/{real_dev,real_test}.jsonl`. `eval/final_analysis.py` reads only dev (via `synthetic_source`), real_dev and
real_test; `real/systems_freeze.py` hashes the files present and lists `real_*` splits (both exercised on such a folder in
`test_partial_lora_folder_is_readable_downstream`). `eval/evaluate.py` skips splits without a file (`plan_splits`,
`evaluate_model`); `sensitivity.py` skips empty loads and names only v1 systems; `compare.py` reads the one split asked;
`test_lock.py` is per real_test file; `calibration`, `collect_errors`, `shortcut_test`, `latency`, `reproduce` read named v1
systems or explicit splits. Nothing needs test_id / test_ood_* of a tuning, S, D or v2-seed LoRA folder. The remaining
splits can be scored later from the saved adapter: `--adapter-from lora_D_s13 --name lora_D_s13_allsplits`.

## 5. Tests and smoke

* `tests/test_distill.py`, 14 tests (toy notes, CPU, no model): scope filters + near-duplicate drop incl. the ≥ boundary;
  statement and processed rows (schema, nulls, context, specialty); text-free manifest; the exemplar-pool check (and its
  refusal); consistency of the committed manifest; label conversion counts, missing / parse-failed notes, stale and foreign
  predictions, teacher-config and system-prompt refusals, the CLI end to end (text-free summary, `--force` guard, statement
  signature check); the `--add-pool-labels` firewall (split, annotated note, unlabelled, duplicates, names); D rows through
  the BERT and LoRA builders (v1 validation sample and v1 synthetic selection kept); defaults; `--score-splits` validation
  and wiring; D/S exclusivity; partial LoRA folders downstream.
* **Full suite: `.venv/bin/python -m pytest -q tests` → 160 passed** (146 existing + 14 new).
* **BERT D smoke** (`--smoke --device cpu --out-root <session>/files/ct_smoke --name smoke_D --add-pool-labels
  <ct_smoke>/pool_statements_fake_small.jsonl`, plus `HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4`): fake labels on 12 pool notes
  (464 rows, 51 positives, every 10th statement). n_train 364 = 300 synthetic + 64 sampled pool rows; the log and both
  prediction configs carry `pool_labels` (sha256 f7c3df1e…, n_rows 464, n_rows_after_smoke_sampling 64); `real_fold` null,
  no training-note keys; `@realdev` threshold on all real_dev smoke rows. Exit 0, 1.1 min.
* **Label conversion on the real pool** with a fake teacher folder (scratch): refused 3 notes without predictions; with
  `--allow-missing-notes` 110 notes / 5,772 statements, the 3 listed; trainer loader accepted the output; summary text-free
  (no 6-gram of pool text). Same for the stub-LLM dry run: 113 notes, signatures and system prompt match.
* Scratch (`<session>/files/ct_smoke`): text-free logs/predictions kept; checkpoints and text-bearing copies deleted.

## 6. Commands (to queue; the runner sets PYTHONPATH=src and cwd = repo root)

Lane B (MLX), in this order — conversion right after the teacher, without `after=` (if the teacher fails, the conversion
refuses and the LoRA jobs fail on the missing label file instead of blocking the lane):

```
# Experiment D (amendment 5): teacher = registered Llama-3.3-70B zero-shot on every pool note (outside results/predictions)
llama_teacher_pool | .venv/bin/python -u -m consulttrace.baselines.llm_prompt --model llama-3.3-70b --mode zero --data data/processed/pool_statements.jsonl --splits pool --name llama70b_zero_pool --out-root data/real/distill/teacher --batch-size 8
distill_labels | .venv/bin/python -u -m consulttrace.distill.labels --teacher-dir data/real/distill/teacher/llama70b_zero_pool
lora_D_s13 | .venv/bin/python -u -m consulttrace.models.lora_qwen --name lora_D_s13 --seed 13 --add-pool-labels llama70b --score-splits dev,real_dev,real_test
lora_D_s14 | .venv/bin/python -u -m consulttrace.models.lora_qwen --name lora_D_s14 --seed 14 --add-pool-labels llama70b --score-splits dev,real_dev,real_test
lora_D_s15 | .venv/bin/python -u -m consulttrace.models.lora_qwen --name lora_D_s15 --seed 15 --add-pool-labels llama70b --score-splits dev,real_dev,real_test
```

Lane A (PyTorch) — append at the **end** (the runner blocks a lane while its first pending job waits on `after=`):

```
bert_D_s13 | .venv/bin/python -u -m consulttrace.models.bert_classifier --name bert_D_s13 --seed 13 --add-pool-labels llama70b | after=B:distill_labels
bert_D_s14 | .venv/bin/python -u -m consulttrace.models.bert_classifier --name bert_D_s14 --seed 14 --add-pool-labels llama70b | after=B:distill_labels
bert_D_s15 | .venv/bin/python -u -m consulttrace.models.bert_classifier --name bert_D_s15 --seed 15 --add-pool-labels llama70b | after=B:distill_labels
```

Teacher: `--batch-size 8` and greedy decoding as the registered run (`scripts/run_midterm_experiments.sh`), `--max-notes`
default 0 = every note, resume-safe; estimate ≈ 1 h (the midterm zero-shot run took ≈ 2 h for 260 notes). Outside the
queue, prefix `PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PATH=/opt/homebrew/bin:$PATH`. Sizes: BERT D = 37,409 + 5,867 =
43,276 statements (+16% time); LoRA D realized ≈ v1 (16,014 / 15,991 / 15,992) + every teacher positive + ~25% of the
teacher negatives (≈ 1,106 instead of 1,001 iterations at a 6% positive rate, CPU estimate with fake labels).

## 7. Open issues / decisions for you

1. **Parse failures** are treated as missing notes (dropped only with `--allow-missing-notes`), not as all-negative
   pseudo-labels; the registered zero-shot run had 0 parse failures on 80 notes. Check `teacher_summary.json`
   (`raw_responses.truncated_or_empty`, `parse_failed`): `max_tokens` is 200 for Llama and 3 pool notes are longer than any
   annotated note (max 159 statements).
2. The registered pool definition keeps **mts-3047** (left out of the annotation for a garbled plan section) and two stub
   notes (**mts-1957**, **mts-4277**: 8–9 words, 1 statement each). Deviating needs a dated note.
3. Files outside my scope that need an update (not touched): `configs/final_analysis.yaml` (systems `bert_D`, `lora_D`
   with the `@realdev` members and the registered comparisons D vs BERT v1, D vs Llama zero-shot, D vs S); README §7 /
   `docs/run_log.md` (rebuild of the git-ignored pool files: `python -m consulttrace.distill.pool`, `--check`);
   optionally `data/real/SHA256SUMS_excluded` for the three git-ignored pool files (their hashes are in the manifest);
   `data/processed/dataset_summary.json` was not updated.
4. To commit: `data/real/distill/pool_manifest.json` now; after the teacher run `teacher_summary.json`,
   `data/real/distill/teacher/llama70b_zero_pool/{pool.jsonl,config.json}` (raw replies stay ignored).
5. LoRA-D uses the S mechanism; since teacher labels have no look-alike types, all teacher negatives are OTHER and
   sampled at `other_frac` (S keeps every non-OTHER look-alike). Inherent to the registered binary pseudo-labels.
6. `llm_prompt`'s `config.json` does not record its `--data` file; the link teacher ↔ pool is the per-note statement-list
   signature checked by `distill.labels` plus the SHA-256 of the pool file recorded in `teacher_summary.json`.
