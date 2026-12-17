# Data v2 acceptance check — PILOT

Generated 2026-12-17T17:04:10 by `python -m consulttrace.gen.v2_acceptance` (splits: dev, train; real reference: real_dev + unlabelled MTSamples pool, never real_test).

**Overall: FAIL (provisional: generation incomplete: 96/1512 planned notes) — pilot only, not the registered decision**

| # | Criterion (registered, amendment 2) | v1 | v2 | real reference | v2 result |
|---|---|---|---|---|---|
| C1 | explicit post-discharge cue rate on CRITICAL <= 15% | 24.8% | 7.9% | 11.1% (real_dev, silver labels) | PASS |
| C2 | in-hospital cue rate on INPATIENT_PLAN <= 20% | 33.0% | 5.6% | 10.5% (real_dev, silver labels) | PASS |
| C3 | planted INPATIENT_PLAN per CRITICAL >= 1.2 | 0.30 | 1.47 | 2.11 (real_dev: all INPATIENT_PLAN per CRITICAL (silver)) | PASS |
| C4 | median note length >= 450 words | 359 | 589 | 504 (real_dev 634 · pool 491) | PASS |
| C5 | plan-section C2ST AUC lower for v2 than for v1 by >= 0.02 | 0.951 | 0.939 (Δ +0.012) |   | FAIL |
| C6 | cross-family audit disagreement on planted CRITICAL <= 7.7% | 7.4% | 2.5% |   | PASS |

## Details

* **v1** (notes_final.jsonl): 1327 kept notes {'dev': 190, 'train': 1137}, 43,633 statements, CRITICAL share 10.0%; cue on CRITICAL 1081/4354; cue on INPATIENT_PLAN 611/1853 (planted only 40.3%); planted INPATIENT_PLAN 1313 / CRITICAL 4354 (all INPATIENT_PLAN incl. audit retypes 0.43); length median 359 [IQR 298–420].
  * plan-section C2ST AUC 0.9507 ± 0.0057 over 5 repeats (638 statements per class from 94 notes per version; real available 1,183, synthetic 9,476); note-level C2ST (descriptive) 1.0000.
  * audit: CRITICAL judged non-critical 319/4325 = 7.4% (original items 2.6% of 3996, KB-corrected 65.0% of 329; original with explicit cue 1.1%, without 3.5%; kept notes only 7.3%); look-alikes judged CRITICAL 0.13%.
* **v2** (notes_final.jsonl): 94 kept notes {'dev': 17, 'train': 77}, 4,668 statements, CRITICAL share 6.5%; cue on CRITICAL 24/303; cue on INPATIENT_PLAN 26/468 (planted only 5.6%); planted INPATIENT_PLAN 444 / CRITICAL 303 (all INPATIENT_PLAN incl. audit retypes 1.54); length median 589 [IQR 514–641].
  * plan-section C2ST AUC 0.9392 ± 0.0040 over 5 repeats (638 statements per class from 94 notes per version; real available 1,183, synthetic 1,179); note-level C2ST (descriptive) 1.0000.
  * audit: CRITICAL judged non-critical 7/281 = 2.5% (original items 2.5% of 281, KB-corrected — of 0; original with explicit cue 0.0%, without 2.8%; kept notes only 2.5%); look-alikes judged CRITICAL 0.00%.
  * notes sharing ≥ 8 / ≥ 12 consecutive words with their own style exemplars: 3.2% / 3.2% (descriptive).

## Sanity check against the midterm EDA (v1, all splits, EDA definitions)

| Quantity | EDA (reports/eda/eda_stats.json) | recomputed here |
|---|---|---|
| post-discharge cue on CRITICAL | 23.2% | 23.2% |
| in-hospital cue on INPATIENT_PLAN | 33.9% | 33.9% |
| INPATIENT_PLAN per CRITICAL (all, incl. audit retypes) | 0.427 | 0.427 |
| median note length (words) | 361.000 | 361.000 |
| audit disagreement on planted CRITICAL | 7.7% | 7.7% |
| real_dev: post-discharge cue on CRITICAL | 11.1% | 11.1% |
| real_dev: in-hospital cue on INPATIENT_PLAN | 10.5% | 10.5% |
| real_dev: INPATIENT_PLAN per CRITICAL | 2.111 | 2.111 |
| plan-section C2ST AUC (EDA: vs all 80 real notes, class-weighted, no subsampling) | 0.955 | — |

The EDA computed these on every kept v1 note (all five synthetic splits) and its C2ST used all 80 real notes (real_test included) with class weights instead of subsampling; the acceptance check restricts synthetic notes to train + dev and the real reference to real_dev + the unlabelled pool, so its v1 values differ by definition. The real_dev rows are filled in by the real reference column of the table above.

## Definitions

* Synthetic notes: kept notes (notes_final.jsonl, final_status keep) of the splits listed above, with their final labels (KB corrections and audit retypes applied); v1 and v2 through the same functions.
* C1: CRITICAL statements (binary 1) whose text matches eda.textfeat.cue_flags 'after discharge' or 'outpatient'.
* C2: INPATIENT_PLAN statements (planted or retyped by the audit) matching 'while inpatient', 'prior to discharge' or 'tomorrow / tonight'.
* C3: planted INPATIENT_PLAN statements / CRITICAL statements (the real reference column shows all INPATIENT_PLAN per CRITICAL on real_dev, silver labels).
* C4: median number of whitespace-separated words per note (real: real_dev and the unlabelled pool).
* C5: statements in a plan section (eda.textfeat.is_plan_section); real = real_dev + unlabelled-pool plan statements; per repetition (seeds 0-4) both versions use the same number of notes (the smaller version's) and the same number of statements per class n = min(real, v1, v2); TF-IDF (1-2 grams) + logistic regression (eda.realism._tfidf_lr); 5-fold StratifiedGroupKFold by note; pooled out-of-fold AUC; mean of the 5 repetitions. At full size n = all real plan statements, so a pilot (fewer v2 notes) compares v1 and v2 at the pilot's size.
* C6: planted statements labelled CRITICAL (KB-corrected included) that the cross-family auditor judged non-critical, over those it judged, in notes that passed validation and were not excluded by a KB rule (EDA recount = gen/finalize.py rule; audit indices of repaired notes re-mapped by text). Threshold 7.7% = v1, all splits.
* Real reference: real_dev notes (ids from data/processed/real80_notes_meta.jsonl; other lines skipped by id before parsing) and the unlabelled pool (consult-like MTSamples notes outside the 80 annotated ones); never real_test.
