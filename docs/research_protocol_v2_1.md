# ConsultTrace — prospective research protocol, version 2.1 (2026-12-17)

**Status: registered on 2026-12-17 (amendment 2), before any AI-panel label, any data-v2 note, any tuned, ablation,
cross-fit or relabelling model, and any re-scored or re-parsed prediction existed.** Version 2.0
(`docs/research_protocol_v2.md`, approved by both members on 2026-12-04) is unchanged; this file is the new dated version
required by its §11. The registered analysis lives in `configs/primary_comparisons.yaml` (`final_analysis`,
`final_analysis_amendment_1`, and the new block `final_analysis_amendment_2`); hashes and times are in
`logs/preregistration.log`, with an external OpenTimestamps proof in `logs/registration/`.

## Changelog (2.0 → 2.1)

| § | Change | Why |
|---|---|---|
| 4 | **Human annotation (H1–H4) is replaced by a five-judge AI panel** that labels every statement of the 80 real notes (full annotation, 4,592 statements). The panel is validated first on synthetic notes whose labels are known by construction. | About 4,150 human labels (≈ 2,100 per member, plus the blind check and the dev gold) are not feasible for the two-person team within the course timeline; the team asked the course staff on 2026-12-17 to approve the replacement (pending at registration). |
| 4 | The hybrid gold–silver design, gold-set rules (a)–(f) and the dev gold set version `5b2a933b3f` are superseded (every statement gets a panel label). | Full annotation makes them unnecessary. |
| 6 | Thresholds and model selection use the **panel labels of the 20 real_dev notes**, frozen before first use. | Replaces "real_dev gold". |
| 8 | Operationalisations of the look-alike (L), relabelling (R) and cross-fit (S) ablations; tuning grid; data-v2 design and acceptance criteria. | Fixed before any of these models or notes exist. |
| 12 (new) | Pre-freeze bug fixes: batch-invariant (float32) LoRA scoring; quoted-integer parsing of LLM answers if the dev/synthetic check finds it necessary. | Known defects (open points #15, #16). |
| 13 (new) | Test lock in the evaluation code and an automatic ledger of test-label reads. | Enforces the firewall in code. |
| 14 (new) | Sensitivity analyses for the label source (silver; panel without deliberation; unanimous statements). | The reference labels are model-made. |

## 1–3. Research question, completed work, known limitations

Unchanged from version 2.0 §1–§3, with one addition to the limitations: the final reference labels are made by AI judges,
not humans (§4.6).

## 4. Reference labels: the AI judge panel (replaces the human annotation plan)

### 4.1 Judges
Five independent judges, each an LLM agent with a distinct clinical role; all apply the frozen annotation guidelines
v1.2.1 (`docs/annotation_guidelines.md`: labels, ordered edge-case rules, real-note specifics, adjudication rules A1–A10):

1. a hospitalist who writes discharge summaries;
2. a primary-care physician who receives the discharge summary and must act on it;
3. a senior consulting specialist who writes consultation notes (intent and timing of recommendations);
4. a clinical pharmacist doing transitions-of-care medication reconciliation;
5. a transitions-of-care nurse / discharge planner (follow-up visits, outpatient tests, monitoring, patient instructions).

The role shapes the judge's reasoning, not the label definitions. The judges are separate agent instances of the same
base model (recorded with the outputs); none of the evaluated systems (Bio_ClinicalBERT, Qwen2.5-1.5B with or without
LoRA, Llama-3.3-70B, gpt-oss-120B) is a judge.

### 4.2 Procedure
* **Round 0 — blind and independent.** Each judge labels every statement of a note, reading the whole note. Its packet
  contains only the note text as numbered statements with section headers: no silver label, no system prediction, no
  split, no other judge's output. Output per statement: label (+ subtype for CRITICAL), confidence, a short reason.
* **Unanimous** six-way label → final.
* **Deliberation** for every non-unanimous statement, up to 3 rounds: each judge sees the note, the five previous-round
  labels and reasons attributed by role, reconsiders in light of the strongest opposing argument and keeps or changes its
  label with an argument. Unanimity after a round → final.
* **Fallback** after round 3: a label with ≥ 3 of 5 votes; otherwise the binary majority (CRITICAL vs not, always decided
  with 5 votes), then the most frequent label on the winning side, ties broken by a fixed precedence derived from the
  guidelines' ordered edge-case rules (documented in `docs/panel_protocol.md`). Subtype of a final CRITICAL = plurality of
  the CRITICAL voters' subtypes (fixed order on ties).
* Every round's outputs, the aggregation and all transcripts are kept and hashed. A first-round-majority label set (no
  deliberation) and a per-statement unanimity flag are kept for the sensitivity analyses (§14).

### 4.3 Validation before any real note
The panel is first run, with the same procedure, on ≈ 30 synthetic notes (the 15 "Share 1 core" notes prepared for the
human synthetic read, plus 15 more stratified by specialty — including the two held-out specialties —, split and
generator). Their labels are known by construction (planted items; 8.3% relabelled by rule A1 — reported). Reported:
agreement with the dataset labels (CRITICAL recall/precision/F1, six-way κ, confusion), inter-judge agreement, and the
deliberation statistics. This replaces the human synthetic read (H2) and validates the panel. Prompt wording may be revised
on this synthetic sample only; the final prompts are then frozen, hashed and registered in a separate dated block
(amendment 3) **before the first real-note packet is built**.

### 4.4 Order on the real notes (firewall)
1. The 20 real_dev notes are labelled first. Their panel labels are frozen (manifest with SHA-256 + OpenTimestamps) before
   any threshold, early stopping, variant choice or ablation-model choice uses them.
2. The 60 real_test notes are labelled only after every final system is frozen (`results/final_freeze_manifest.json`; the
   packet builder refuses otherwise). Their labels are frozen (manifest + OpenTimestamps) before any metric is computed.

### 4.5 Terminology
"AI-panel labels" (or "panel labels"); never "human gold". The silver labels stay as the midterm reference and as a
sensitivity reference.

### 4.6 Limitations (to be reported)
All judges share one base model, so their errors are correlated and unanimity overstates certainty; no human ground truth
exists for the real notes; the silver labels were made by agents of the same model family, so panel–silver agreement is
partly an upper bound; the synthetic validation measures agreement with labels that are themselves produced by our
pipeline.

### 4.7 Optional robustness check (exploratory)
If time allows before the freeze: the same prompts and procedure run with a local open-weight model that is neither a
generator nor an evaluated system (Mistral-Small-3.2-24B, MLX) on the 20 real_dev notes; agreement with the main panel is
reported.

## 5. Frozen before further experiments

Annotation guidelines v1.2.1; the primary comparisons, multiplicity and threshold protocol (`final_analysis` + amendments
1 and 2); the systems freeze before any test panel label exists.

## 6. Metrics and threshold selection

As in version 2.0 §6, with **real_dev panel labels** in place of real_dev gold: one max-F2 threshold per scored system on
the 20 real_dev notes (seed ensembles get one threshold on their mean score); synthetic-dev thresholds and threshold-free
PR-AUC reported next to it. Secondary metrics unchanged, with panel–silver agreement in place of human–silver agreement.

## 7. Planned comparisons

The three registered primaries are unchanged (Bonferroni 98.33%, ΔF2, note-level paired bootstrap of 2,000 resamples):
1. LoRA seed ensemble vs the same Qwen zero-shot (both with real-dev thresholds);
2. BERT seed ensemble vs Llama-3.3-70B zero-shot;
3. look-alikes with vs without, size- and prior-matched (§8.1), 3 seeds each, for the trained model whose
   with-look-alikes arm has the higher real_dev PR-AUC (tie: LoRA); on data v2 if v2 passed its acceptance check by the
   freeze (§8.4), otherwise on v1.

Secondary (95%, exploratory): the chosen tuned/v2 variant of each trained model vs its v1 version and vs Llama-70B
zero-shot; gpt-oss-120B zero-shot; the real-dev-shot Llama; S; R; and the v1 look-alike ablation if primary 3 runs on v2.

## 8. Ablations, tuning and data v2 (operationalisations, fixed now)

### 8.1 L — look-alikes (primary 3)
By removal, as proposed in version 2.0 §8: the *without* arm drops every planted look-alike from synthetic train; the *with*
arm drops the same number of randomly chosen non-planted negative statements (seed 2026). Bio_ClinicalBERT trains on these
statement sets. For Qwen-LoRA, whose training-set builder keeps every positive, every planted look-alike and a 25% sample of
the other statements, the arms are matched at the level of the realized training examples: equal numbers of examples,
positives and iterations, the with-arm filling with non-planted negatives. Identical validation sample in both arms;
3 seeds (13, 14, 15); identical training settings otherwise. The "context" variant of version 2.0 is not run.

### 8.2 R — A1 relabelling (secondary, exploratory)
As in version 2.0 §8 (R0 = the v1 models; R1 without the relabelled train statements; R2 without as many random other
positives, seed 2026, stratified by subtype). Both models, 3 seeds. Run only if compute allows before the freeze; otherwise
reported as not run.

### 8.3 Tuning grid (secondary)
On data v1, 3 seeds each:
* BERT-T1: label smoothing 0.1. BERT-T2: loss weight 3 on planted INPATIENT_PLAN and DONE_INPATIENT look-alikes (the main
  real-dev error type).
* LoRA-T1: 2 epochs. LoRA-T2: 3× oversampling of planted INPATIENT_PLAN and DONE_INPATIENT look-alikes.
Epoch/checkpoint selection as in v1 (synthetic dev). Per trained model, the final variant is chosen among {v1, T1, T2, v2 if
accepted} by the real_dev panel-label PR-AUC of its seed ensemble (ties: v1, then the simpler variant), before the freeze.
Tuning on data v2 is not planned.

### 8.4 Data v2 (the EDA-driven improvement cycle)
Design: core train + dev splits only (1,512 notes; synthetic test splits stay v1), same train generators and audit; fewer
explicit timing cues (post-discharge and in-hospital cue probabilities 0.10), more planted in-hospital plans per note,
longer notes, and per-note style exemplars from the **unlabelled** MTSamples consult pool (never a real_dev or real_test
note). **Acceptance (all must pass; computed identically for v1 and v2, against real_dev notes plus the unlabelled pool,
never real_test):** explicit post-discharge cue rate on CRITICAL ≤ 15%; in-hospital cue rate on INPATIENT_PLAN ≤ 20%;
planted INPATIENT_PLAN per CRITICAL ≥ 1.2; median note length ≥ 450 words; plan-section C2ST AUC lower for v2 than for v1
by ≥ 0.02; cross-family audit disagreement on planted CRITICAL ≤ 7.7%. If accepted: BERT and LoRA trained on v2 with the v1
configuration (3 seeds) and primary 3 on v2. If not: v1 enters the freeze and v2 is reported as a tested, rejected cycle.

### 8.5 S — synthetic + limited real supervision (secondary)
2-fold cross-fit of the 20 real_dev notes (`configs/real_dev_folds.json`, stratified by specialty group, seed 2026): each
fold model adds one fold's notes, with their panel labels, to synthetic train; its threshold is max-F2 on the other fold.
real_dev is evaluated out of fold; on real_test the score is the mean over all fold models and the threshold the mean of the
fold thresholds. Both models, 3 seeds.

## 9. Stage 2 criteria

Unchanged in spirit: Stage 2 (omission detection on the synthetic letters pilot) is exploratory and runs only if the
Stage-1 work is on schedule; it never touches the real notes.

## 10. Test-set reuse and holdout

Unchanged: the final analysis is the second, disclosed use of the same 60 test notes; the results are confirmatory only
for the three registered primaries.

## 11. Timestamp and versioning

As in version 2.0 §11. This file and `configs/primary_comparisons.yaml` are hashed in `logs/preregistration.log`; the hash
list is timestamped with OpenTimestamps (`logs/registration/*.ots`) because the team pushes to GitHub later.

## 12. Pre-freeze bug fixes

1. **LoRA scoring.** Batched bf16 inference changes Qwen scores by up to ≈ 0.13 depending on batch composition. Every
   LoRA and Qwen-twin score used in the final analysis is computed in float32 (batch-invariant); the v1 adapters are
   re-scored into new prediction folders (`*_fp32`), and the v1 folders stay unchanged (they reproduce the midterm).
2. **LLM answer parsing.** If the check on synthetic and real_dev raw responses finds valid answers rejected (quoted
   integers), the fixed parser re-parses every split's stored raw responses mechanically into new folders (`*_p2`), and the
   final analysis uses those for the affected LLM systems. Decided on synthetic/real_dev evidence only.

## 13. Test lock

`evaluate`, `compare` and the final runner refuse any real_test metric except (a) the midterm verification (silver labels,
prediction files identical to `results/midterm_test_manifest.json`) and (b) the final analysis once the freeze manifest and
the frozen test panel labels exist. Every allowed read is appended to `logs/test_label_reads.jsonl`.

## 14. Sensitivity analyses for the label source

The three primaries are also computed with (a) silver labels, (b) the panel's first-round majority labels (no
deliberation), (c) only the statements the five judges labelled unanimously in round 0. The D25 subsets keep their
registered definitions (membership from silver provenance), scored against panel labels. Sensitivity results never change
the primary decision.
