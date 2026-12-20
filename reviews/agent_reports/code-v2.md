# code-v2 — data v2 generation pipeline and pre-specified acceptance check

Agent report, 2026-12-17. Scope: research protocol v2.1 §8.4 / `configs/primary_comparisons.yaml`
`final_analysis_amendment_2.data_v2` (registered 10:59 today). **Status: code, config, scripts and tests ready; v1 baseline
of the acceptance check computed; a 3 × 3-note Gemma smoke test passed. Pilot and full generation not started (the
orchestrator runs them).** No real_test note was read: the 80 ids come from the text-free
`data/processed/real80_notes_meta.jsonl`, and lines of `real80*.jsonl`, the silver labels, the corpus and the screening file
are JSON-parsed only after their id (taken from the line prefix) is checked.

## 1. What changed (all v1 behaviour preserved)

| File | Change |
|---|---|
| `configs/generation_v2.yaml` (new) | the v2 design (below); same specialties, archetype split, generators, `p_n_critical`, `p_matched`, placement probabilities as v1 |
| `gen/scenario.py` | optional v2 knobs: `id_prefix`, `prompt_version`, `kb_corrections_at_sampling`, `inpatient_plan_total`, `generic_inpatient_plan`, `distractor_phrasings`, `lengths`/`p_length`, `style_exemplars`; without them the random stream is unchanged |
| `gen/plan.py` | `split_seed` (archetype split seed), `generate_splits`, builds the exemplar pool once; v2-only statistics in `plan_summary.json` (`v2` block, config SHA-256) |
| `gen/prompts.py` | `note_v4` (system + user template, `render_v4`), dispatch on `scenario.prompt_version` (absent = `note_v3`), `cue_free_content`, the exemplar pool and the firewall loaders |
| `gen/run_generation.py` | `--gen-config` (per-generator `generator_params` overrides, logged in `params`); logs the scenario's prompt version |
| `gen/audit.py` | `--max-tokens` (default = v1's 1200 / 400); prompt `audit_v1` and rules unchanged |
| `gen/finalize.py` | unchanged (works as is with `--version v2`) |
| `gen/v2_acceptance.py` (new) | the acceptance check (§6) |
| `scripts/generate_v2.sh`, `scripts/audit_and_finalize_v2.sh` (new) | pilot / full runs (§4) |
| `tests/test_v2.py` (new) | 13 CPU tests (§8) |
| `data/synthetic/v2/acceptance.{json,md}` (new) | the check with the v1 baseline; v2 "pending" |

## 2. Design

**Plan.** 1,512 scenarios = core train (12 archetypes × 6 specialties × 18) + dev (2 × 6 × 18), generators alternating
Gemma-4-26B-A4B / gpt-oss-120b per archetype (756 each), new seed 20261217. The archetype split uses `split_seed: 20261128`
(v1's), so train/dev/test archetypes are exactly v1's (tested; v1 test splits stay valid for v2-trained models). Ids
`syn2-<specialty>-NNNNN` never collide with v1 ids.

**Timing cues.** `p_explicit_discharge_cue = p_explicit_inpatient_cue = 0.10` (planned: 9.6% / 9.8%). The KB content itself
carries cue words (12.4% of core CRITICAL contents: "after discharge", "within 1 week of discharge", "outpatient"; 34% of
INPATIENT_PLAN contents: "tomorrow", "before discharge", "overnight", "tonight") and v1's prompt even suggested "tomorrow" as
implicit evidence. note_v4 therefore (a) forbids timing phrases except in items flagged "yes" and (b) shows the generator a
**cue-free rendering of the KB content** for unflagged items (`prompts.cue_free_content`: "repeat CBC tomorrow morning" →
"repeat CBC", "BMP 1 week after discharge" → "BMP in 1 week", "PT/OT evaluation before discharge" → "PT/OT evaluation";
1,574 of 16,699 planned items are rewritten; numbers and timeframes are kept). Kept on purpose: "outpatient" in CRITICAL items
(it carries the meaning: "outpatient PT 3x weekly" without it reads as a ward order; 174 of 4,114 unflagged CRITICAL items)
and "overnight" in a test name (overnight pulse oximetry, 16 of 6,266 unflagged INPATIENT_PLAN items); no other planned
item shows the generator a timing cue it is not meant to use. The scenario keeps the KB text (KB-correction matching,
`facts_kept`). Reason for (b): in smoke round 2 Gemma kept the content's timing words in 5 of 6 items despite an explicit
per-item "write it without …" instruction (§7).

**More planted INPATIENT_PLAN (≥ ~1.5 per CRITICAL planned).** The KB offers 3–6 INPATIENT_PLAN items per archetype; with the
unchanged 2–4 critical items, planting *all* eligible ones gives only 1.16 per CRITICAL (simulated with the real KB), below the
registered 1.2. I kept `p_n_critical` (same positives per note as v1; the registered design says "more planted
INPATIENT_PLAN", not fewer CRITICAL) and used two sources: (a) `inpatient_plan_total {3,4,5; p .2/.4/.4}` tops each note up
with its own archetype's eligible KB items (`requires` honoured), (b) 0–2 **generic consult-service lines** per note
(`p_n .1/.4/.5`): 11 short variants of 4 entities — "will continue to follow along", "further care per primary team",
"PT/OT evaluation", "fall precautions" (age ≥ 65) — labelled INPATIENT_PLAN by guidelines §4 rule 9, §7 and A7, modelled on
the KB's own follow-along/therapy/precaution items, never added when the note already has such an entity. Planned:
6,950 INPATIENT_PLAN (1,615 base KB + 3,429 top-up + 1,906 generic) / 4,553 CRITICAL = **1.53**; 11.0 items per note (v1 7.5).
The v1 INPATIENT_PLAN phrasings "… for the current stay" (which invites "during this stay") became "direct imperative ward
order" etc.

**KB corrections applied at sampling** (`kb_corrections_at_sampling`, D18 "fixed in the sampler for v2"): an item that
`configs/kb/corrections_v1.jsonl` would relabel (A1/A2/A3/A5/A7/rule 1, 89 items) or that excludes the note (P8) is never
planted; a P4 drug never gets the "continue home <drug> unchanged" phrasing. So no v2 note is lost to P4/P8 (110 v1 notes)
and no planted item is written as one kind but labelled another. Consequence: **v2 contains no KB-relabelled positives**
(the contested A1 first-dose / drug-started-this-stay items, 481 judged statements in v1); see §9.

**Longer notes.** Targets `v2_long [600, 800]` / `v2_extra_long [700, 950]` (p .5/.5). Calibrated on v1 train+dev, where the
generators wrote ~0.8 × the requested minimum for long targets (600–850 → median 484 Gemma / 472 gpt-oss); aim ≈ 500–750
written words. Stronger length wording in note_v4. `generator_params`: max_tokens 2600 (Gemma, v1 1600) / 3800 (gpt-oss,
v1 2600) so long notes with 11 items are not truncated.

**Style exemplars** (`prompts.build_exemplar_pool`). Source: consult-like MTSamples notes outside the 80 annotated ones (the
EDA's unlabelled pool, 242 notes). Filters: office notes (corpus flag), candidates the screening agents called
"outpatient", categories that are not inpatient specialist consults or are the held-out test specialty (psychiatry), and a
near-duplicate check against the real_dev notes (5-gram Jaccard ≥ 0.5; max observed 0.018). Excerpts: consecutive
plan / impression-assessment statements (`eda.textfeat.section_category`), cut at statement boundaries to ≤ 120 words,
≤ 3 per note, none containing a timing cue (`cue_flags`) → **65 excerpts from 46 notes** (median 71 words), pool SHA-1
`a6923c78e9ba`. 1–2 per note (769 / 743), drawn from a separate random stream keyed by the scenario id (changing the pool
never changes the items). The exemplar text is stored in the scenario (`style_exemplars`), so the prompt is reproducible from
`scenarios.jsonl`. note_v4 says: imitate style only (terseness, layout, abbreviations), never wording, facts, drugs, tests or
plans. The firewall is asserted at build time and tested (§8).

**Items-verbatim contract unchanged**: `<items>` + `<note>`, each item sentence copied exactly once; `parse_validate.py` is
untouched and validated all smoke outputs.

## 3. Backward compatibility (verified)
* `configs/generation_v1.yaml` regenerates `data/synthetic/v1/scenarios.jsonl` byte for byte (SHA-256 `61eb5028…`; test).
* `prompts.render` reproduces the stored v1 prompts exactly (1,030 of 1,030 raw records checked; 120 in the test).
* `plan_summary.json` gains a `v2` block only for configs with v2 keys; `audit`/`run_generation` defaults unchanged.

## 4. Commands
```bash
# pilot: the first N scenarios of the plan's random order (train+dev, both generators), reused by the full run
bash scripts/generate_v2.sh pilot 96          # plan (if absent; aborts if the plan on disk ≠ the config) -> <=3 attempts
                                              # -> validation -> data/synthetic/v2/acceptance_pilot.{json,md} (provisional, no audit)
bash scripts/audit_and_finalize_v2.sh pilot   # cross-family audit + finalize of the pilot notes -> acceptance_pilot.* with C6
# full run (dev first, then train; resume-safe; skips pilot notes)
bash scripts/generate_v2.sh full
bash scripts/audit_and_finalize_v2.sh full    # completeness gate -> audit (gpt-oss audits Gemma notes, Gemma audits gpt-oss)
                                              # -> finalize -> data/processed/synthetic_statements_v2.jsonl -> acceptance.{json,md}
# the steps the scripts run (PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m …)
consulttrace.gen.plan --config configs/generation_v2.yaml --out data/synthetic/v2/scenarios.jsonl
consulttrace.gen.run_generation --scenarios data/synthetic/v2/scenarios.jsonl --out-dir data/synthetic/v2/raw \
    --gen-config configs/generation_v2.yaml [--priority 1|4] --attempt K [--ids-file …]
consulttrace.gen.parse_validate --scenarios data/synthetic/v2/scenarios.jsonl --raw data/synthetic/v2/raw/*.jsonl \
    --out data/synthetic/v2/notes_validated.jsonl --failed-ids data/synthetic/v2/failed_ids.txt
consulttrace.gen.audit --notes data/synthetic/v2/notes_validated.jsonl --scenarios data/synthetic/v2/scenarios.jsonl \
    --auditor gpt-oss-120b --generators gemma-4-26b-a4b --out data/synthetic/v2/audit/by_gpt-oss-120b.jsonl --batch-size 16 --max-tokens 1600
consulttrace.gen.audit … --auditor gemma-4-26b-a4b --generators gpt-oss-120b --out data/synthetic/v2/audit/by_gemma-4-26b-a4b.jsonl --batch-size 24 --max-tokens 800
consulttrace.gen.finalize --version v2
consulttrace.data.build --synthetic data/synthetic/v2 --synthetic-out data/processed/synthetic_statements_v2.jsonl
consulttrace.gen.v2_acceptance [--label pilot]    # writes data/synthetic/v2/acceptance[_pilot].{json,md}
```
`data.build --synthetic-out` is the other agent's (uncommitted) addition; if it is missing, the script writes only the v2 file
with `build.build_synthetic` (data/build.py untouched). Logs: `logs/generate_v2.log`, `logs/audit_and_finalize_v2.log`.
One MLX job at a time: both scripts hold `logs/.mlx_v2.lock` and refuse to start while another MLX job of the project runs
(`-m` invocations of gen.run_generation/audit/letters, baselines.llm_prompt, models.lora_qwen, eval.shortcut_test/latency,
stage2, mlx_lm; BERT on MPS is allowed alongside). `GPU_WAIT=<minutes>` waits instead, `FORCE=1` overrides, `BATCH=<n>`
shrinks generation batches, `AUDIT_BATCH_*` / `AUDIT_MAX_TOKENS_*` tune the audit.

## 5. Expected GPU time (shared GPU, as v1)
v1: 4.3 s/note Gemma (764 output tokens), 10.7 s/note gpt-oss (1,133), 1.34 attempts/note. v2 smoke: Gemma ~1,100 output
tokens (×1.45), prompts ~2,200 tokens (×1.5, 1,083 cached). Estimate ≈ 6.2 s (Gemma) / 15.5 s (gpt-oss) per attempt,
~1.45 attempts/note (11 items per note) → **generation ≈ 6.5 h (5–8 h)**; audit ≈ 11 s × 1.5 (longer notes) ≈ 16 s/note ×
~1,400 passing notes → **≈ 6 h (5–7 h)**; **total ≈ 12–14 h**. Pilot of 96 notes ≈ 25 min generation + 30 min audit + model
loads (≈ 1 h).

## 6. Acceptance check (`python -m consulttrace.gen.v2_acceptance`) and the v1 numbers
Identical code for v1 and v2 (kept train+dev notes from `notes_final.jsonl`); real reference = real_dev + unlabelled pool.
Definitions (also in `acceptance.md`): C1 CRITICAL statements matching `cue_flags` "after discharge"|"outpatient"; C2
INPATIENT_PLAN statements (planted or audit-retyped) matching "while inpatient"|"prior to discharge"|"tomorrow / tonight";
C3 planted INPATIENT_PLAN / CRITICAL statements; C4 median words; C5 plan-section statements (`is_plan_section`), TF-IDF +
LR (`eda.realism._tfidf_lr`), grouped 5-fold CV, pooled OOF AUC, mean of 5 seeded repetitions, **v1 and v2 at identical
counts** (same notes per version, n = min(real, v1, v2) statements per class; `c2st_compare` — so a pilot is compared at
the pilot's size, where small samples bias the AUC down); C6 the EDA recount of audit A (= finalize rule). Safeguards: the
result is "provisional" unless v2 is finalized, complete (every planned note validated) and `notes_final.jsonl` is not
older than `notes_validated.jsonl`; `--label pilot` never writes `acceptance.json`.

| Criterion (v2 must) | v1 train+dev | real reference | v1 would pass |
|---|---|---|---|
| C1 post-discharge cue on CRITICAL ≤ 15% | **24.8%** (1,081 / 4,354) | 11.1% (real_dev, silver) | no |
| C2 in-hospital cue on INPATIENT_PLAN ≤ 20% | **33.0%** (611 / 1,853; planted only 40.3%) | 10.5% | no |
| C3 planted INPATIENT_PLAN per CRITICAL ≥ 1.2 | **0.30** (1,313 / 4,354; all incl. audit retypes 0.43) | 2.11 (all, real_dev) | no |
| C4 median note length ≥ 450 | **359** words | 634 real_dev · 491 pool · 504 both | no |
| C5 plan-section C2ST: v2 ≤ v1 − 0.02 | **0.960 ± 0.002** (1,183 per class = 204 dev + 979 pool) | — | (v2 must reach ≤ 0.940) |
| C6 audit disagreement on planted CRITICAL ≤ 7.7% | **7.4%** (319 / 4,325; original items 2.6%, KB-corrected 65.0%) | — | yes |

Sanity check (v1, all splits, EDA definitions) reproduces `reports/eda/eda_stats.json` exactly: 23.2%, 33.9%, 0.427 IP per
CRITICAL, median 361 words, audit 7.7% (453/5,849), and real_dev 11.1% / 10.5% / 2.11. Differences from the EDA values quoted
in the brief are definitional only: train+dev instead of all five splits (C1 24.8 vs 23.2%, C2 33.0 vs 33.9%, C4 359 vs 361,
C6 7.4 vs 7.7%); C3 counts planted INPATIENT_PLAN only (0.30; the EDA's 0.43 includes 783 audit-retyped statements); the
EDA's C2ST (0.955) used all 80 real notes incl. real_test with class weights — not recomputed; ours uses real_dev + pool with
balanced subsampling (0.960).

## 7. Smoke test (Gemma only, ~2 min GPU, before the orchestrator's lanes started at 11:36)
Output in the agent's scratch folder outside the repository (`/tmp` is not used in this environment), never in
`data/synthetic/v2`. Plan built from the v2 config (1,512 scenarios); `run_generation --generators gemma-4-26b-a4b`.
* Round 1 (3 notes, note_v4 without the cue-free rendering): **3/3 pass** all hard checks; 504 / 665 / 540 words; prompts
  2,093–2,396 tokens (1,083 cached), 1,054–1,364 output tokens; prompt rendered with exemplars and items as designed; no
  ≥ 6-word overlap with the exemplars; but 3 unflagged items kept content timing words.
* Round 2 (3 scenarios chosen for cue-bearing content, explicit per-item "write it without …"): 3/3 pass, but 5 of 6 hinted
  items still carried "tomorrow morning" / "before discharge" / "overnight" → the deterministic cue-free rendering.
* Round 3 (same scenarios, final note_v4): 2/3 pass (1 `found` failure — v1 attempt-1 failure rate was ~21%, retried in real
  runs); every unflagged INPATIENT_PLAN item cue-free except the intentional "overnight pulse oximetry"; 441 / 547 / 646 words;
  no exemplar copying. On the 5 distinct passing notes (provisional, no audit): C1 11.8%, C2 8.3%, C3 1.41, C4 540 — far too
  few notes to mean anything; the matched-size C5 on 33 statements per class was v1 0.86 vs v2 0.91 (noise-level, but the
  wrong direction; see §10).
Afterwards the generic lines were rewritten in short dictated variants (not yet run on the GPU).

## 8. Tests (`tests/test_v2.py`, 13 tests, CPU, ~8 s)
v1 scenarios byte-identical; v1 prompts identical to the stored raw prompts; v2 plan = v1 archetype split, only train/dev,
1,512 notes, ids disjoint from v1, planned ratio ≥ 1.4, cue flags ≈ 0.10, 3 critical per note; no planted item that a KB
correction would relabel or exclude; all v2 knobs on a toy KB (corrections, top-up and `requires`, generic lines with
entity/age guards, cue probabilities 0/1, lengths, ids, item numbering); v1 mode adds nothing; cue-free rendering; note_v4
rendering (exemplars, cue-free items, pool-independent items); exemplar pool never contains any of the 80 real notes (real
corpus; skipped if the uncommitted corpus file is absent); firewall: a real_test line that is not even valid JSON is never
parsed (real80 file, corpus file); acceptance metrics, decision thresholds, audit recount incl. a repaired note and a
KB-excluded note, completeness/staleness, C2ST separable vs inseparable. Full suite at hand-over: **137 passed** (an earlier
run failed only `test_no_machine_paths_staged_for_commit`, on another agent's `code-train.md`, since fixed).

## 9. Deviations from the brief / decisions to confirm before the pilot
1. **Generic in-hospital lines** (not KB items) are needed to reach ≥ 1.2 (≈ 1.5) with unchanged critical counts; the
   alternative is fewer critical items per note (a design change the registration does not list).
2. **KB-relabelled items are not planted in v2.** Cleaner labels and no P4/P8 losses, but no A1-convention positives in v2
   training data (v1 has them; protocol §8.2 "R" ablation studies exactly these). C6 is therefore not like-for-like:
   compare v2 with v1's *original items* (2.6%; 3.5% without explicit cue) as well as with the 7.7% threshold.
3. Cue-free content rendering (prompt-side rewrite of KB text for unflagged items), exemplar filters (no psychiatry —
   held-out specialty; no screened office consults; no excerpts with timing words), length targets above the desired
   500–750 words, larger max_tokens (generation and audit caps; audit prompt and rules unchanged).
4. C5 computed at matched counts (`c2st_compare`) — identical for v1 and v2 by construction; at full size it equals the
   plain balanced C2ST (v1 0.960 unchanged).

## 10. Open issues / risks
* **C5 is the criterion most likely to fail**: per-item phrasing instructions and KB content dominate plan statements;
  exemplars did not visibly change Gemma's register in the smoke notes; the generic lines repeat across notes (mitigated
  with 11 variants). The pilot (96 notes, matched-size C5) is the first real estimate. Tuning the prompt against the
  acceptance reference itself would weaken the check, so I did not. The reference pool is mostly outpatient office consults
  (96 of the 118 non-selected candidates were screened "outpatient") — as registered.
* C4 margin: Gemma smoke notes 419–665 words (median ≈ 540); gpt-oss not smoke-tested (it wrote similar lengths in v1).
* Only 65 exemplars (each shown ~35 times); copying is reported (≥ 8 / ≥ 12-word overlap) but not gated.
* Near-duplicates of real_test notes inside the pool cannot be screened without reading real_test text (firewall); ids are
  excluded and the corpus is exact-de-duplicated; no real_dev near-duplicate exists (max Jaccard 0.018).
* **Publication:** `data/synthetic/v2/scenarios.jsonl` and `raw/*.jsonl` (prompts) will contain MTSamples pool excerpts;
  `notes_*.jsonl` and the statement file do not. Decide before committing them (e.g. `.gitignore` + rebuild, as for
  `data/real/`); I did not edit `.gitignore` (not mine).
* The acceptance check needs the uncommitted corpus `data/real/mtsamples_unique.jsonl` (rebuild: README §7).
* Problem-based notes still contain unplanted "We will …" lines in the assessment/plan section (as in v1); the audit
  retypes or deletes them (they enter C2 if retyped and cued).

## 11. File fingerprints at hand-over (SHA-256, first 16 hex)
| File | SHA-256/16 |
|---|---|
| `configs/generation_v2.yaml` | `2268279eca8754c5` |
| `src/consulttrace/gen/scenario.py` | `f05ad3400d023ede` |
| `src/consulttrace/gen/plan.py` | `3b4a05bfb01e6aeb` |
| `src/consulttrace/gen/prompts.py` | `bbce6fb8a45807cd` |
| `src/consulttrace/gen/run_generation.py` | `c3ff0be080a507e7` |
| `src/consulttrace/gen/audit.py` | `e716f96aba923233` |
| `src/consulttrace/gen/v2_acceptance.py` | `1bf6c9d71b9b63ee` |
| `scripts/generate_v2.sh` | `8b707ac2183bc98f` |
| `scripts/audit_and_finalize_v2.sh` | `a60cdc6b425a9ecc` |

The plan records the SHA-256 of the config in `data/synthetic/v2/plan_summary.json` (`v2.config_sha256`), and
`generate_v2.sh` refuses to continue on a `scenarios.jsonl` that the current config no longer reproduces.
