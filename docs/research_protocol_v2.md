# ConsultTrace — prospective research protocol, version 2.0 (2026-12-01)

**Status: approved by both members on 2026-12-04.** It is the team's protocol; its external
timestamp is the first push of the commit that contains it (see the end). It is **prospective**: it fixes what will be done
*after* the midterm. It is **not** a retrospective pre-registration of the experiments already run — those are reported as
completed and exploratory (§2). It builds on, and does not replace, the analysis already registered in
`configs/primary_comparisons.yaml` (`primary`, `sensitivity`, `final_analysis`, `final_analysis_amendment_1`; hashes in
`logs/preregistration.log`). Anything below marked **PROPOSED AMENDMENT** changes the registered analysis only if the team
adds it to that file as a new dated block before the data it concerns exist.

## 1. Research question and scope (unchanged from the approved proposal)

Does training on synthetic specialist consultation notes that contain typed look-alike statements improve the extraction
of post-discharge recommendations from **real** notes, compared with prompted off-the-shelf LLMs?

* Unit: one statement. Task: binary — `CRITICAL` (an actionable post-discharge recommendation under
  `docs/annotation_guidelines.md`; not a clinical severity rating) vs not. The six-category taxonomy is used for data
  generation and error analysis.
* Stage 1 (this classifier) is the core. Stage 2 (omission detection in discharge letters) stays optional (§9).

## 2. What is already done (completed, exploratory — not re-registered here)

All against **silver** (LLM) labels of the 60 real test notes, which were therefore already scored once (first use, closed
at git tag `midterm-v1`; `final_analysis_amendment_1.test_set`):

| Result | Value | Status |
|---|---|---|
| ★ LoRA-trained vs untrained Qwen2.5-1.5B (real-dev thresholds) | ΔF2 +0.13 [+0.05, +0.22] (97.5%); seeds 14/15: +0.07 / +0.04; synthetic-dev thresholds −0.01; PR-AUC +0.14 / +0.12 / +0.12 | registered primary, silver labels |
| ★ Bio_ClinicalBERT vs prompted Llama-3.3-70B | ΔF2 −0.15 [−0.25, −0.05] (97.5%); seeds −0.12 / −0.07 | registered primary, silver labels |
| Fine-tuned Qwen vs Llama-70B / gpt-oss-120B | ΔF2 +0.03 [−0.07, +0.12] / −0.03 [−0.13, +0.07]: no significant difference detected | exploratory |
| BERT with vs without look-alikes | ΔF2 −0.09 [−0.14, −0.04] at the real-dev threshold; +0.13 [+0.04, +0.23] with synthetic-dev thresholds; PR-AUC +0.05 [−0.01, +0.10]; not size- or class-matched | exploratory |

## 3. Known limitations that this protocol addresses

1. No human has labelled any real or synthetic statement yet; all real-note results use silver labels from the same LLM
   that wrote the knowledge base, ran the QA and categorised the errors.
2. Indirect test exposure: annotation rules v1.2 (incl. A1) were written from issue reports on all 80 real notes and carried
   into the synthetic labels (D22); the test notes were already scored during development; one plan change was written
   with test numbers in view (D29). No direct record overlap was found.
3. The look-alike ablation is confounded (size 37,409 vs 32,276 statements; positives 10.0% vs 11.6%; 74% of the removed
   look-alikes stay visible as neighbour context) and threshold-dependent.
4. 485 synthetic statements were generated as non-critical look-alikes and relabelled CRITICAL by the A1 knowledge-base
   correction (241 INPATIENT_PLAN, 240 DONE_INPATIENT, 4 RULED_OUT; 288 of them in train = 7.7% of training positives).
5. 60 test notes: differences below |ΔF2| ≈ 0.12–0.14 are likely missed (80% power).
6. Synthetic notes are easy to tell from real ones (C2ST AUC 1.00) and over-use timing words.

## 4. Human annotation plan (priority 1)

| Step | Data | Who | Output |
|---|---|---|---|
| H1 blind check | the 10 blind-check real_dev notes (589 statements), label-free file | both raters independently | human–human κ (binary, 6-way), raw agreement, CRITICAL positive agreement, class counts, each rater vs silver; the same without the 9 slide-exposed statements (`consulttrace.real.blind_exposure`) |
| H2 synthetic read | the same 15 synthetic notes (Share 1 core) in tool v2 | both raters independently | label error rates (Wilson CIs), human–human κ, realism, clinical-error and contradiction flags, agreement with the LLM QA |
| H3 dev gold | the other 10 real_dev notes, gold set, blind | one rater per note (odd/even), adjudicated | frozen dev gold (`finalize_labels --phase 1`) |
| H4 test labels | the 60 real_test notes, only after every final system is frozen | as registered (25 double-labelled notes overall) | see below |

**Test labels.** As registered, humans label each test note's *gold set* (about 1,359 of 3,336 statements) and the other
statements keep their silver label: a **hybrid gold–silver, partially human-verified benchmark** — never called a fully
human-annotated gold set. **PROPOSED AMENDMENT A (preferred if the timeline allows):** full human annotation of all 3,336
test statements (both raters on the 15 double-labelled notes, one rater elsewhere), with the hybrid set reported as a
sensitivity analysis; to be decided and registered before any test note is opened.

Adjudication only after independent labelling; named adjudicator; rules v1.2.1 frozen (§5).

## 5. Frozen before further experiments

* Annotation protocol: `docs/annotation_guidelines.md` v1.2.1 (no rule changes; clarifications only as dated notes).
* Primary comparisons, multiplicity and threshold protocol: as registered in `final_analysis` + amendment 1.
* Systems freeze before any test note is opened (hashed manifest, `consulttrace.real.systems_freeze`).

## 6. Metrics and threshold selection

* Primary metric: F2 of CRITICAL (recall-weighted F-score, β = 2), micro-averaged over statements; note-level paired
  bootstrap (2,000 resamples); Bonferroni 98.33% for the 3 registered primaries; "better" only when the interval excludes 0;
  a non-significant difference is reported as "no significant difference detected", never as equivalence.
* Thresholds: max-F2 on the 20 real_dev notes **with gold labels**, never on test; always reported next to it: synthetic-dev
  thresholds and threshold-free PR-AUC (ranking vs calibration are reported separately).
* Secondary: recall with CIs, precision, F1, F3, note-level complete capture, false positives per note and per look-alike
  type, recall by CRITICAL subtype, human–silver agreement.

## 7. Planned comparisons (as registered; summary)

1. LoRA seed ensemble vs the same Qwen zero-shot (both @realdev).
2. BERT seed ensemble vs Llama-3.3-70B zero-shot.
3. Look-alikes: with vs without look-alikes in training, size- and prior-matched, 3 seeds (seed ensembles), for the trained
   model chosen by real_dev gold PR-AUC.

Secondary (95%, exploratory): data-v2 and tuned variants vs their v1 version and vs Llama-70B; the prompted LLMs; the
real-dev-shot Llama.

## 8. Planned controlled ablations (prospective)

**L — look-alikes (registered primary 3: "size- and prior-matched"), proposed operationalisation.** Every train statement
is already used, so the match is made by removal, not by adding data: the *with* arm drops as many randomly chosen
non-planted negative statements (fixed seed) as the *without* arm drops planted look-alikes (5,133 on v1), so both arms
have the same number of statements and the same positives (v1: 32,276 statements, 11.6% positive). A secondary variant
also removes the dropped look-alikes from the neighbour context (the neighbour becomes the next retained statement), to
separate "seen as a target" from "seen as context". 3 seeds; identical training budget (steps, epochs) in every arm.
*(The operationalisation and the context variant are PROPOSED; registered primary 3 says only "size- and prior-matched".)*

**R — A1 relabelling (PROPOSED, secondary, exploratory).** Hypothesis (not an established cause): post-generation relabelling
may introduce a mismatch between the original generation intent and the final training label, which may contribute to
confusing in-hospital actions with post-discharge recommendations. Arms, for BERT and LoRA, 3 seeds each, same training
budget:
* R0: the full training set;
* R1: without the 288 relabelled train statements (`label_source = kb_correction_v1`);
* R2: without 288 randomly chosen other positive train statements (fixed seed; stratified by CRITICAL subtype where possible),
  so that R1 − R2 isolates the relabelled statements from the loss of positives.
Report ΔF2 (real-dev threshold), ΔPR-AUC and in-hospital-plan false alarms on real_dev gold; test only in the final frozen
analysis, as a secondary 95% comparison.

**S — synthetic + limited real supervision (if feasible without touching the test set).** Add the 20 real_dev notes to
training with 2-fold cross-fitting (train on 10, threshold on the other 10), as already registered for "+ real dev".

**Optional (only if time allows):** domain-adaptive pre-training on unlabelled MTSamples consults; further large-model runs.

## 9. Stage 2 criteria

Run Stage 2 only if, by the systems freeze, the Stage-1 human annotation (H1–H3) and the registered Stage-1 analyses are
on schedule. Stage-2 labels come from the letters pilot (500 letters written; 359 passing an automatic lexical/number check;
143 notes with both variants), which is not a semantic or clinical validation. Stage 2 is reported as exploratory.

## 10. Test-set reuse and holdout

The final analysis is a second, disclosed use of the same 60 test notes (D30). A fresh holdout is preferred if one becomes
available (MTSamples has no further consult-type notes; credentialed sources such as MIMIC are outside the course's
timeline). If none: report the reuse, the indirect exposure (§3.2) and treat the final test results as confirmatory only
for the three registered primaries.

## 11. Timestamp and versioning

* This file: `docs/research_protocol_v2.md`, version 2.0, dated 2026-12-01.
* Its external timestamp is the first push of the commit that adds it to the team's GitHub repository.
  The SHA-256 of this file and of
  `configs/primary_comparisons.yaml` at that commit should be appended to `logs/preregistration.log` in the same commit.
* Any change after the timestamp is a new dated version (2.1, …) with a changelog entry, never an in-place edit.
