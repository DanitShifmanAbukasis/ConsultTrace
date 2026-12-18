# code-stage2 — Stage 2 (exploratory): omission detection on the synthetic letters pilot (final milestone)

Agent report, 2026-12-17. Scope (owned): new `src/consulttrace/stage2/` (`data`, `matcher`, `llm_judge`, `metrics`,
`report`, `run`), new `configs/stage2.yaml`, new `results/stage2/` (results, summary, figure, per-unit decisions, LLM
caches, hand-written error causes), new `tests/test_stage2.py`, this report. No git commit. `configs/models.yaml` untouched
(the Mistral repo id and pinned revision live in `configs/stage2.yaml`).

**Firewall.** Synthetic data only. Inputs read: `data/synthetic/v1/letters/letters_raw.jsonl`,
`data/processed/synthetic_statements.jsonl` (rows of the 250 letter notes, `source == synthetic` asserted) and
`results/predictions/<system>/{dev,test_id,test_ood_generator,test_ood_specialty}.jsonl`;
`stage2.data.load_predictions` refuses any other split name. No `data/real/**` file and no `real_dev`/`real_test` file was
opened. SHA-256 of every input file: `stage2_results.json` → `meta.input_sha256`.

## 1. Dataset (`stage2.data`)

* **Filter:** a letter is kept only if every (letter, recommendation) pair passes the generator's deterministic
  number/entity check (`check_pass`; the stored `valid` flag is re-derived and must agree). **359 of 500 letters kept**
  (202 complete, 157 omission), 141 dropped (160 failing pairs; 48 complete and 93 omission letters fail). 216 notes:
  143 with both variants, 73 with one. Matches `letters_summary.json` (359 valid) and README §2 (143 notes).
* **Unit:** (letter, critical item of its note) → **1,186 pairs, 214 OMITTED** (positives), 972 PRESERVED. Omission
  letters omit 1 item (100) or 2 (57). Every gold-critical statement of these notes belongs to a labelled letter item and
  vice versa (checked per letter). 109 pairs are look-alike items relabelled CRITICAL by the KB correction — about 96
  in-hospital starts or first doses that continue (rule A1, e.g. "First carvedilol 6.25 mg dose tomorrow morning…"),
  the rest mainly pending results.
* **Recommendation text** = the consult-note statement (not the scenario sentence the letter writer was shown). 5 items
  occur twice in their note (identical copies); one unit per item.
* **By split** (letters / notes / OMITTED pairs): dev 83 / 49 / 50 · train 72 / 41 / 46 · test_id 67 / 39 / 39 ·
  held-out writer 71 / 43 / 45 · held-out specialties 66 / 44 / 34. **Test splits together: 204 letters, 126 notes,
  118 OMITTED.**
* **End-to-end lists** (stored `pred`, seed 13; dev + test notes, 287 letters, 168 OMITTED pairs — train notes have no
  Stage-1 predictions): Bio_ClinicalBERT 1,059 units, 118 Stage-1 false positives, 167/168 OMITTED items predicted
  CRITICAL; Qwen-LoRA 984 units, 68 false positives, 160/168. Exact-duplicate predicted texts are merged.
* Bootstrap: notes resampled (both letters of a note together), 2,000 resamples, seed 0, percentile 95% CI; the same
  resamples for every detector on the same notes, so paired differences use paired resamples.

## 2. Detector (a): lexical / embedding matcher — full run (CPU, ≈ 2 min)

Max similarity between the recommendation and the letter's sentences (Stage-1 segmenter on the markdown-stripped letter;
header lines and fragments with < 4 word tokens skipped — fixed after reading the short segments of the dev letters,
before any score existed: token-set ratio is 100 whenever all tokens of a fragment such as "Cirrhosis" occur in the
recommendation). OMITTED if below a threshold chosen on the **dev letters only** (oracle units, max F2, ties → fewer
flags), reused end-to-end. Thresholds: **lexical (rapidfuzz token-set ratio / 100) 0.652** (dev F2 0.93, in-sample);
**embedding (all-mpnet-base-v2 cosine, CPU) 0.680** (dev F2 0.82).

**Test-split notes (204 letters, 118 OMITTED; recall / precision / F2 / false alarms per letter, 95% CI):**

| Detector | Recommendations | Recall | Precision | F2 | FA / letter | FA on PRESERVED / on Stage-1 FP | Stage-1 coverage |
|---|---|---|---|---|---|---|---|
| Lexical | oracle (gold) | 0.88 [0.82, 0.94] | 0.94 [0.88, 0.98] | 0.89 [0.84, 0.94] | 0.03 [0.01, 0.07] | 7 / — | — |
| Lexical | end-to-end BERT | 0.88 [0.82, 0.94] | 0.61 [0.53, 0.71] | 0.81 [0.76, 0.86] | 0.32 [0.22, 0.44] | 7 / 59 | 0.99 |
| Lexical | end-to-end Qwen-LoRA | 0.83 [0.76, 0.90] | 0.74 [0.66, 0.82] | 0.81 [0.75, 0.87] | 0.17 [0.10, 0.24] | 7 / 27 | 0.94 |
| Embedding | oracle (gold) | 0.79 [0.71, 0.86] | 0.76 [0.68, 0.84] | 0.78 [0.71, 0.84] | 0.14 [0.09, 0.20] | 29 / — | — |
| Embedding | end-to-end BERT | 0.78 [0.70, 0.85] | 0.52 [0.44, 0.60] | 0.71 [0.64, 0.77] | 0.42 [0.31, 0.55] | 29 / 57 | 0.99 |
| Embedding | end-to-end Qwen-LoRA | 0.74 [0.65, 0.82] | 0.61 [0.53, 0.70] | 0.71 [0.63, 0.78] | 0.27 [0.19, 0.35] | 27 / 28 | 0.94 |

* Letter level (lexical, oracle, test): 84% of omission letters have every omission flagged; 97% of complete letters get
  no flag (end-to-end BERT: 76%).
* Threshold-free (oracle, test): PR-AUC lexical 0.93, embedding 0.85 (prevalence 0.17); ROC-AUC 0.99 / 0.96.
* Paired (test, exploratory): lexical − embedding recall +0.09 [+0.02, +0.17], F2 +0.11 [+0.04, +0.18]; end-to-end −
  oracle (lexical): BERT recall +0.00 [0, 0], FA/letter +0.29 [+0.19, +0.40]; Qwen-LoRA recall −0.05 [−0.09, −0.02],
  FA/letter +0.13 [+0.07, +0.20].
* Dev / train (oracle, lexical): dev 0.94 recall (in-sample threshold), train 0.96 / 0.98 precision (held out for the
  threshold); all notes 0.91 [0.87, 0.95]. Per test split and end-to-end on dev and on all (dev + test): summary §4.
* Sensitivity (summary §6): Stage-1 seeds 14/15 (end-to-end recall 0.84–0.87 lexical, FA/letter 0.16–0.30); letters that
  fail the check (lexical recall 0.84, embedding 0.67 — the lexical filter favours lexical matching, but failing letters
  may carry wrong labels, so the two rows bracket the truth); letter writer; *post hoc* minimum sentence length 1–4
  (test F2 0.89–0.90 lexical, 0.78–0.79 embedding — immaterial; the lexical dev F2 favoured ≥ 3 tokens).

**Error analysis** (summary §8; 5 random missed omissions and 5 random false alarms of the lexical matcher on test notes,
causes in `results/stage2/error_causes.yaml`, written by me after reading each letter — an LLM's reading, not a
clinician's): misses come from the same drug with a different instruction (apixaban loading vs extended therapy), symptom
words in the history, a short diagnosis line that is a token subset, and one **questionable construction label** (drug
and dose kept, only the duration dropped — the check lets this pass as OMITTED). False alarms: paraphrase by gpt-oss
letters (0.62–0.63 vs threshold 0.65; the embedding matcher matches them), a misspelt drug in the note, a rule-A1 item
worded as an in-hospital event, and one letter line ("Avoid thiazide diuretics.") skipped by the 4-token rule.
End-to-end false alarms are mostly Stage-1 false positives of gold type OTHER (BERT 40/59); some are unplanted
recommendation-like sentences (return precautions, a tumor-board review) that the letter writer never saw — false alarms
by the labels, arguably real omissions.

## 3. Detector (b): LLM judge — smoke test only (full run for the GPU queue)

`mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit`, revision `2a1d5eabfc504747bdc24178394821a1efc0edde` (the pin in
`configs/model_revisions.yaml`), loaded from the local snapshot with `consulttrace.gen.llm.LocalLLM` (it accepts a repo id
/ path; `models.yaml` not touched). One prompt per (letter, recommendation list) → JSON `{n: PRESERVED|OMITTED}`;
greedy (temperature 0), max 400 new tokens, batches of 8 in a fixed order, no shared-prefix cache; unparseable entries
are not flagged (counted). Prompt **`omission_judge_v2`, SHA-256 `e47a67a0e2cafa02…`** (full hash in the results JSON).

* **Prompt history (disclosed):** v1 (`5a749473e71f…`) told the judge that a mention "only as something already done in
  hospital" does not preserve a recommendation. That contradicts rule A1 (about 96 of the 1,186 pairs are in-hospital
  starts or first doses that continue), and both v1 smoke false alarms were such items (ibuprofen "started on admission", donepezil "first
  dose tonight"). v2 counts the content anywhere in the letter and keeps "same drug, different details / different
  statement does not count". The v1 smoke sample (seeded, drawn before I restricted smoke letters to dev) had 4 test-split
  letters, so the revision was informed by two test-split items; no other prompt was tried. Both caches are kept.
* **Smoke tests** (2 runs × 5 letters, ≈ 30 s of GPU in total): v1 — 7/7 prompts parsed, 1.3 s/prompt, oracle 1/1
  omission caught and 2 false alarms on 14 preserved items (the two A1 items above); v2 — 5 **dev** letters, 8/8
  prompts parsed (one with a ```json fence, handled), 2.2 s/prompt; oracle: 2/2 omissions caught, 0 false alarms on 15
  preserved items; end-to-end lists: 1 omission missed (Qwen-LoRA list) and 7 false alarms, all on Stage-1 false
  positives. Pipeline check only — not an accuracy estimate.
* transformers warns that this tokenizer's pre-tokenizer regex is wrong; with `fix_mistral_regex=True` the token ids of
  all 516 planned prompts are identical, so the stock tokenizer is used (the warning is silenced in the runner).
* **Full run:** 516 unique prompts (359 oracle + 157 end-to-end lists that differ from the gold list), ≈ 20 min at the
  smoke rate, ≈ 13–15 GB unified memory. **Exact command (GPU queue):**

```bash
cd ~/ConsultTrace_final && PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PATH=/opt/homebrew/bin:$PATH .venv/bin/python -u -m consulttrace.stage2.run --llm full 2>&1 | tee -a results/stage2/llm_cache/judge_full_run.log
```

  Resumable: answers are appended to `results/stage2/llm_cache/judge_full.jsonl` after every batch (key = SHA-256 of
  model, decoding and full prompt; a batch is skipped only if all its prompts are cached, so a restart recomputes exactly
  the same batches). The same command re-evaluates everything at the end and adds the LLM rows to the tables, the figure,
  paired differences (LLM vs lexical, end-to-end vs oracle) and 5 + 5 LLM error examples (causes "(not reviewed)" until
  added to `error_causes.yaml`; then `python -m consulttrace.stage2.run --report-only`). This path was dry-run on fake
  answers in a scratch folder under `results/stage2/` (deleted).

## 4. Commands

```bash
cd ~/ConsultTrace_final
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PATH=/opt/homebrew/bin:$PATH .venv/bin/python -u -m consulttrace.stage2.run              # detector (a) + evaluation of cached LLM answers (CPU, ≈ 2 min)
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PATH=/opt/homebrew/bin:$PATH .venv/bin/python -u -m consulttrace.stage2.run --llm smoke  # what was run for the v2 smoke test
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PATH=/opt/homebrew/bin:$PATH .venv/bin/python -m consulttrace.stage2.run --report-only    # re-render summary + figure from the JSON
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PATH=/opt/homebrew/bin:$PATH .venv/bin/python -m pytest -q tests/test_stage2.py
```

Outputs: `results/stage2/stage2_results.json`, `stage2_summary.md` (tables, examples, limitations),
`figures/stage2_recall_false_alarms.png` (recall and false alarms per letter by detector, oracle vs end-to-end, test
notes, 95% CI), `unit_decisions.jsonl` (3,229 per-unit scores and flags), `llm_cache/` (smoke caches + logs, home path
redacted). Results are deterministic across reruns (checked: identical numbers in three runs).

## 5. Tests

`tests/test_stage2.py`, 13 tests on toy data (no model, no file writes): filtering and counts (and a stored `valid` flag
that contradicts the checks), split subsets, gold units (order, duplicate copies, label consistency), predicted units
(duplicate merge, Stage-1 false positives, notes without predictions), refusal of non-synthetic prediction splits,
max-F2 threshold with tie-breaking, thresholds unaffected by test letters, end-to-end propagation (lost at Stage 1 /
flag on a Stage-1 false positive / oracle denominator), summary metrics and false alarms per letter, note-level and seeded
bootstrap, letter segmentation, LLM answer parsing, prompt dedupe and whole-batch resume. Full suite at the end: **137
passed** (`PYTHONPATH=src .venv/bin/python -m pytest -q tests`). Earlier in the session
`test_core.py::test_no_machine_paths_staged_for_commit` failed on another agent's committed report (`code-train.md`,
absolute home paths); it passed again in the final run. My files contain no absolute home path.

## 6. Limitations (also in the summary)

Synthetic, LLM-written letters (writers told the recommendations verbatim) — far easier than real letters; labels by
construction, checked only by a lexical rule, which (i) favours lexical matching through the filter, (ii) lets partly
kept items pass as OMITTED, and (iii) leaves unplanted recommendation-like note sentences labelled OTHER; small test set
(118 OMITTED pairs, wide CIs), many unregistered comparisons; thresholds from 50 dev omissions; Stage 1 is near ceiling
on synthetic notes, so the end-to-end loss here understates what real notes would show (not measured); one LLM, one
prompt revised once after a 5-letter smoke test, judge sees only the letter and the list. Nothing here supports a claim
about real discharge letters.

## 7. For the README owner

README §2 says Stage-2 detectors "run only if Stage 1 is on schedule": detector (a) has now run and (b) awaits the GPU
queue; pointers: `results/stage2/stage2_summary.md`, `python -m consulttrace.stage2.run`.
