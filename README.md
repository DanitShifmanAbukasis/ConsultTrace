# ConsultTrace — finding the post-discharge action items in specialist consultation notes

> **ConsultTrace** classifies every statement of a hospital specialist's consultation note: is it a **post-discharge
> action item** the family doctor must act on (`CRITICAL`), or one of five **look-alikes** that only resemble one? Small
> models are trained on controlled synthetic notes and compared with prompted LLMs on real MTSamples notes.

*Course: LLM & Its Applications, Bar-Ilan University (lecturer: A. Apartsin). Team: Danit Shifman Abukasis, David Levin.
Repository: [github.com/DanitShifmanAbukasis/ConsultTrace](https://github.com/DanitShifmanAbukasis/ConsultTrace). Code
licence: MIT ([`LICENSE`](LICENSE)).*

![Visual abstract: a consultation note's statements → classifier trained on synthetic notes → the post-discharge action-item list](visuals/visual_abstract.png)

*Visual abstract: input (a consultation note, statement by statement), the classifier and how it was trained and tested,
and the output (the action-item list for the discharge letter). Reading guide: [§3](#3-visual-abstract).*

### Headline results

<!-- results:at_a_glance:start -->
*generated from [`results/final/final_analysis.json`](results/final/final_analysis.json) by `consulttrace.report.final_readme`.*

- ★ Highest F2 on 60 real_test notes: **gpt-oss-120b** F2 0.645 [0.546, 0.730] (recall 0.638, precision 0.675, 0.67 false alarms per note). Our main trained system (highest F2 among the headline systems trained on our synthetic notes; a 'best' picked on the test notes is optimistic): LoRA-Qwen F2 0.576 [0.480, 0.662]. Baseline Llama-70B: F2 0.569 [0.456, 0.670].
- P1 — Does training on our synthetic notes help the same small model? LoRA-Qwen vs untrained Qwen: F2 0.576 vs 0.508, ΔF2 +0.069 [-0.015, +0.161] (98.33% CI) → **no significant difference detected (not equivalence)**.
- P2 — Does a small trained model beat an off-the-shelf 70B LLM? BERT vs Llama-70B: F2 0.520 vs 0.569, ΔF2 -0.048 [-0.168, +0.065] (98.33% CI) → **no significant difference detected (not equivalence)**.
- P3 — Do look-alikes in the training data help (size- and prior-matched arms)? LoRA-Qwen trained with vs without look-alikes: F2 0.474 vs 0.580, ΔF2 -0.105 [-0.205, -0.017] (98.33% CI) → **without look-alikes better**.
- The largest source of false alarms is **in-hospital plans** (INPATIENT_PLAN; 172 of the 3,336 statements): LoRA-Qwen 94 of 186, BERT 93 of 203, Llama-70B 32 of 41 false alarms.
<!-- results:at_a_glance:end -->

**Start here:** [overview in two minutes](#overview) · [the answer, interpretation and error analysis](#69-interpretation-and-error-analysis) · [written report (paper)](paper/ConsultTrace_paper.pdf) · [final talk](slides/final/ConsultTrace_Final.pdf) · [reproduce](#7-reproducibility) · [every link](#quick-links)

## Contents

0. [Overview](#overview) — what, why, how, status, the answer in short, findings worth a look, quick links
1. [Motivation](#1-motivation)
2. [Problem statement](#2-problem-statement)
3. [Visual abstract](#3-visual-abstract)
4. [Datasets and data generation](#4-datasets-and-data-generation) —
   [synthetic notes and how they are generated](#41-synthetic-consultation-notes-v1-and-how-they-are-generated) ·
   [real notes](#42-real-notes-mtsamples) · [licences](#43-licences) ·
   [AI-panel reference labels](#44-reference-labels-of-the-real-notes-the-ai-judge-panel) ·
   [data v2](#45-synthetic-data-v2-tested-and-rejected) · [unlabelled pool](#46-unlabelled-mtsamples-pool-experiment-d) ·
   [Stage-2 letters](#47-stage-2-discharge-letters-synthetic) · [access and rebuild](#48-access-rebuild-and-folder-map)
5. [Models and pipeline](#5-models-and-pipeline) — [training](#51-training) ·
   [evaluation and metrics](#52-evaluation-and-metrics) ·
   [registration, test lock and test-set reuse](#53-registration-test-lock-and-test-set-reuse)
6. [Results, interpretation and improvement](#6-results-interpretation-and-improvement) —
   [every system](#61-every-system-on-the-evaluation-split) · [registered comparisons](#62-the-registered-primary-comparisons) ·
   [secondary comparisons](#63-secondary-comparisons-final-variants-and-label-agreement) ·
   [per-class analysis](#64-per-class-analysis-false-alarms-and-misses) · [latency and cost](#65-latency-and-cost) ·
   [Stage 2](#66-stage-2-omission-detection-exploratory) · [result files](#67-result-files-predictions-logs-and-figures) ·
   [midterm results](#68-midterm-results-silver-labels) ·
   [interpretation and error analysis](#69-interpretation-and-error-analysis) ·
   [improvement cycles](#610-improvement-cycles) · [concrete examples](#611-concrete-examples)
7. [Reproducibility](#7-reproducibility)
8. [Code and repository structure](#8-code-and-repository-structure)
9. [Team and contributions](#9-team-and-contributions)
10. [Limitations](#10-limitations)
11. [Acknowledgements and citation](#11-acknowledgements-and-citation)
12. [Course submission checklist](#12-course-submission-checklist)

## Overview

**What.** During an admission, specialists (cardiology, nephrology, …) write consultation notes whose recommendations reach
the primary-care physician (PCP) only through the discharge letter. ConsultTrace reads a consultation note statement by
statement (a statement is a sentence or a list item) and returns the **post-discharge action items** — a new or changed
drug, a follow-up test or visit, monitoring, a restriction — that the letter must pass on. It must leave out the
**look-alikes**: recurring history, ruled-out diagnoses, treatment already given, in-hospital-only plans and other text.
Look-alikes are excluded from the action-item list only; they may still belong elsewhere in the letter.

**Why.** Discharge summaries often lack pending results and follow-up plans, and LLM-drafted summaries omit content
([§1](#1-motivation)). No dataset exists for consultation notes, and real consultation notes are full of in-hospital orders
that read like recommendations.

**How.** The labels of every synthetic training note are fixed by a scenario sampler *before* an LLM writes the text, so
the training data contain entity-matched look-alikes by construction. Bio_ClinicalBERT and Qwen2.5-1.5B + LoRA trained on
these notes are compared with the same Qwen untrained and with prompted Llama-3.3-70B and gpt-oss-120b on 80 real
MTSamples consultation notes: 20 **real_dev** notes set every threshold and choice, and 60 **real_test** notes are scored
once by the frozen final systems, in an analysis registered in advance (their second use: the midterm scored them against
silver labels; [§5.3](#53-registration-test-lock-and-test-set-reuse)). The reference labels of the real notes come from a
five-judge **AI panel** (LLM judges with clinical roles), checked first on synthetic notes whose labels are known
([§4.4](#44-reference-labels-of-the-real-notes-the-ai-judge-panel)).

> **Status (18 December 2026): complete.** Every system was frozen (09:14:38) before any real_test AI-panel label existed; the
> five-judge AI panel then labelled the 60 real_test notes (frozen 10:52:36, hashed and timestamped), and the registered
> final analysis scored them once (10:53). Every result block of this README is generated from
> [`results/final/final_analysis.json`](results/final/final_analysis.json); the written report (an arXiv-style paper) is
> [`paper/ConsultTrace_paper.pdf`](paper/ConsultTrace_paper.pdf).

**In short.** No model trained on our synthetic notes was significantly better than a prompted LLM on F2; the prompted
gpt-oss-120b had the highest F2 (0.645). P1 and P2: no significant difference detected (98.33%; not equivalence). P3: at
the operating points set on real_dev, the LoRA arm trained on a look-alike-rich set (72% of its negatives planted
look-alikes) had lower F2 than the matched arm without them — it flagged less and missed more — while its threshold-free
ranking was not significantly different; ranked to the same number of flags on real_dev the two arms find similar numbers
of action items, so the gap lies mainly in where the threshold falls, and one of its three training runs diverged. The
registered LoRA (42% look-alikes) is close to the look-alike-free arm (F2 0.576 vs 0.580). Exploratory, not
registered decisions: training raised the small model's precision (+0.099) and PR-AUC (0.528 vs 0.363) with no detectable
change in recall, and the fine-tuned BERT runs 18.7× faster than Llama-70B with an F2 not significantly different, though
with about five times its false alarms (3.38 vs 0.68 per note).
In-hospital orders that read like discharge orders are the largest source of false alarms of every system. All of it is
measured against AI-panel labels that a panel of another model family reproduces only moderately (real_dev binary κ 0.67,
[§4.4](#44-reference-labels-of-the-real-notes-the-ai-judge-panel)): the reference labels are the largest uncertainty. Numbers:
[`results/final/summary.md`](results/final/summary.md); interpretation and error analysis:
[§6.9](#69-interpretation-and-error-analysis).

**Worth a look.**
1. *The AI panel changing its mind* — on a real_dev statement two of the five judges convinced the other three over three
   rounds of argument, overturning the first-round majority ([§4.4](#44-reference-labels-of-the-real-notes-the-ai-judge-panel),
   [`panel_deliberation_showcase.json`](results/final/showcase/panel_deliberation_showcase.json)). It shows the process,
   not its accuracy: on the 15 synthetic statements with known labels that went to deliberation, the final label was right
   for 6 and the round-0 majority for 7, and every label the deliberation changed moved to the round-0 minority's view.
2. *A threshold, not a blind spot* — at its real_dev threshold the model trained on a look-alike-rich set found 21 of the 56
   new drugs where the matched look-alike-free arm found 39. Ranked to the same number of flags on real_dev, the two arms
   find similar numbers of action items (24 vs 21 of 39 at 51 flags; 28 vs 31 at 105): the gap is mostly where its threshold
   falls, a calibration effect ([§6.9](#69-interpretation-and-error-analysis), P3; [`posthoc_dev_checks.md`](results/final/posthoc_dev_checks.md); exploratory).
3. *The bottleneck* — in-hospital ward orders are the main false alarm of every system, the best prompted LLM included
   ([Figure 6.4a](#64-per-class-analysis-false-alarms-and-misses)).
4. *An improvement we rejected* — data v2 failed its own pre-registered realism test twice, so it never trained a model
   ([§4.5](#45-synthetic-data-v2-tested-and-rejected), [§6.10](#610-improvement-cycles)).
5. *Speed vs quality* — BERT runs 18.7× faster than Llama-70B with 1/17 of its memory, at an F2 not significantly
   different but with about five times the false alarms (3.38 vs 0.68 per note; [Figure 6.5](#65-latency-and-cost)).
6. *The audit trail* — amendments, label freezes and the systems freeze hashed and third-party timestamped (Bitcoin
   attestations in five time bins; the order within a bin rests on the log and the git history), with every exception
   disclosed ([`logs/preregistration.log`](logs/preregistration.log),
   [§5.3](#53-registration-test-lock-and-test-set-reuse)).

### Quick links

| To … | open |
|---|---|
| see the talks | final: [`slides/final/ConsultTrace_Final.pptx`](slides/final/ConsultTrace_Final.pptx) · [PDF](slides/final/ConsultTrace_Final.pdf) · midterm: [`slides/midterm/ConsultTrace_Midterm_short_v4.pptx`](slides/midterm/ConsultTrace_Midterm_short_v4.pptx) · [PDF](slides/midterm/ConsultTrace_Midterm_short_v4.pdf) · proposal: [`slides/proposal/ConsultTrace_Project_Proposal.pptx`](slides/proposal/ConsultTrace_Project_Proposal.pptx) · [PDF](slides/proposal/ConsultTrace_Project_Proposal.pdf) |
| read the written report (arXiv-style paper) | [`paper/ConsultTrace_paper.pdf`](paper/ConsultTrace_paper.pdf) (LaTeX source and build: [`paper/README.md`](paper/README.md); every number generated from the result files) |
| check a result number | [`results/final/`](results/final/) (the registered final analysis: [`final_analysis.json`](results/final/final_analysis.json), [`summary.md`](results/final/summary.md), [`tables/*.csv`](results/final/tables/); its pre-freeze dev dry run: [`results/final/dev_dry_run/`](results/final/dev_dry_run/)) |
| read the registered analysis plan | [`configs/primary_comparisons.yaml`](configs/primary_comparisons.yaml) (amendments 1–6), [`logs/preregistration.log`](logs/preregistration.log), [`docs/research_protocol_v2_1.md`](docs/research_protocol_v2_1.md) |
| see how the reference labels were made | [`docs/panel_protocol.md`](docs/panel_protocol.md), [`prompts/panel/`](prompts/panel/), [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md) (v1.2.1) |
| run a trained model on a note | [`examples/README.md`](examples/README.md) (`python -m consulttrace.predict NOTE.txt`; needs the checkpoints, [§7](#7-reproducibility)) |
| run the notebooks | [`notebooks/README.md`](notebooks/README.md): `01_data_exploration`, `02_baseline`, `03_experiments` (the registered final analysis) |
| know why a decision was taken, and what failed | [`docs/decisions_log.md`](docs/decisions_log.md) (D1–D46), [`docs/run_log.md`](docs/run_log.md) |
| see the previous work (14 papers compared) | [`docs/literature_review.md`](docs/literature_review.md), [`docs/literature_table.csv`](docs/literature_table.csv) |
| find a data file, or rebuild the withheld MTSamples files | [`data/README.md`](data/README.md), [§4.8](#48-access-rebuild-and-folder-map) |
| read every prompt behind the data, labels and results | [`prompts/README.md`](prompts/README.md) |
| see what this public repository leaves out, and why | [`docs/publication_notes.md`](docs/publication_notes.md) |
| reproduce the numbers | [§7](#7-reproducibility) |

## 1. Motivation

A consultation note answers a question from the admitting team ("why is the creatinine rising?", "can she restart
apixaban?"). Its recommendations mix orders for the rest of the stay with actions that must continue after discharge. Only
the discharge letter carries them to the PCP, who sees the patient next. A letter written under time pressure, or drafted
by an LLM, can drop "start apixaban 5 mg twice daily" or "repeat echocardiogram in 3 months" while copying in history that
looks similar.

**Evidence that the gap is real** (all from [`docs/literature_review.md`](docs/literature_review.md), which quotes the
numbers from the papers):

* A systematic review of 55 observational and 18 intervention studies found discharge summaries lacking pending test
  results (65%) and follow-up plans (2–43%); a summary was available at the first follow-up visit in only 12–34% of cases
  (Kripalani et al., *JAMA* 2007; review ref. 17).
* Rated by 22 attending physicians, LLM-written discharge narratives were less comprehensive than physicians' (3.72 vs 4.13)
  and had more unique errors — inaccuracies, omissions, hallucinations — per summary (2.91 vs 1.82) (Williams et al., *JAMA
  Intern Med* 2025; ref. 15).
* Across 12,999 clinician-annotated sentences of LLM clinical summaries, omissions (3.45%) were more frequent than
  hallucinations (1.47%) (Asgari et al., *npj Digit Med* 2025; ref. 16).

**Who benefits.** The PCP, who must act on the letter; the hospitalist or resident who writes it; and any tool that drafts
or checks letters — an omission checker needs the list of what must be carried over (our Stage 2, [§2](#2-problem-statement)).

**Why existing solutions fall short.**

* *No data for this document.* Sentence-level action-item extraction exists for ICU discharge notes (CLIP, MIMIC-III,
  credentialed access; ref. 1) and critical-recommendation detection for radiology reports from one hospital (refs. 33,
  34); we found no dataset of specialist consultation notes.
* *Look-alikes are left implicit.* CLIP handles them through annotation rules only; a 2026 benchmark of prompted LLMs on
  CLIP reports inconsistent labels at exactly this boundary, and LLMs that miss follow-ups written as in-hospital events
  ("warfarin was initiated …" → INR monitoring) (Dalmia et al. 2026; ref. 2).
* *Fine-tuning still wins, but needs data that cannot be shared.* On CLIP a fine-tuned BERT with context reaches binary F1
  0.866 against 0.813 for the best prompted frontier LLM (ref. 2); clinical training text, however, needs credentialed
  access. Whether training on synthetic notes transfers to real ones is the open question.
* *"Take the Recommendations section" is not enough.* In the 20 real_dev notes the AI panel labels 79 statements as
  in-hospital plans against 39 post-discharge action items ([`data/real/labels/real80_panel_dev.jsonl`](data/real/labels/real80_panel_dev.jsonl));
  at the midterm the plan-section rule reached recall 86% at precision 15% on these notes (silver labels;
  [`reports/eda/eda_stats.json`](reports/eda/eda_stats.json), key findings).

**What is new, what is reused** (details: [`docs/literature_review.md`](docs/literature_review.md) §5):

| Reused as is | Adapted | New in this project |
|---|---|---|
| Bio_ClinicalBERT; Qwen2.5-1.5B with LoRA (`mlx_lm`); open-weight LLMs (Llama-3.3-70B, gpt-oss-120b, Gemma-4, Qwen3.6) run locally with MLX; MTSamples; scikit-learn, PyTorch, Hugging Face | CLIP's sentence-with-context framing and TF-IDF baseline; NegEx/ConText cue ideas (rule R2); the item-level omission idea of MED-OMIT (Stage 2) | the task on specialist consultation notes; a knowledge base and scenario sampler that plant typed, entity-matched look-alikes before the text exists; labelling guidelines v1.2.1 (incl. rule A1); an 80-note real benchmark with AI-panel labels validated on known labels; a registered evaluation with a test lock; the data-v2 acceptance criteria; synthetic letters with PRESERVED/OMITTED labels |

## 2. Problem statement

* **Input:** one consultation note, segmented into statements (sentences and list items, `consulttrace.segment`), each
  with its section header and its neighbouring statements.
* **Output:** for every statement, `CRITICAL` or not (a **binary** decision; the trained models also give a score), i.e. the
  list of post-discharge action items of the note.
* **Annotation taxonomy (what the data carry):** `CRITICAL`, with six subtypes — new drug (`MED_START`), drug change
  (`MED_CHANGE`), follow-up test, follow-up visit, monitoring, restriction — or one of five non-critical types: `HISTORY`,
  `RULED_OUT`, `DONE_INPATIENT`, `INPATIENT_PLAN`, `OTHER`. The first four are the **look-alikes** (statements that share
  drugs, tests or wording with an action item but need no action after discharge). Definitions and ordered edge-case
  rules: [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md) (v1.2.1). The taxonomy drives data generation and
  error analysis; the models are binary.
* **CRITICAL is an operational definition**: an actionable post-discharge recommendation under our annotation protocol,
  not a clinically validated severity rating.
* **Technical task:** binary statement classification under class imbalance (about 3% of real statements are CRITICAL,
  10% of synthetic ones; [§4](#4-datasets-and-data-generation)) and domain shift (trained on synthetic notes, tested on real ones).
* **Target use case:** a pre-discharge checklist that lists the action items of every consultation note, so that the letter
  writer — a person or an LLM — can verify that each one reaches the PCP. It assists a clinician; it does not write the
  letter. A missed action item can harm the patient while a false alarm costs a glance, so recall weighs more than
  precision.
* **Constraints:** no real clinical training text (privacy and credentialed access), so training data are synthetic; every
  evaluated model runs locally on one Apple-silicon machine (no API); the AI judges that label the real notes ran on a cloud
  LLM (Claude via GitHub Copilot) over the MTSamples text (public sample notes, no patient data); only 80 real annotated
  notes exist for evaluation (wide intervals); real-note reference labels come from an AI panel, not from humans.
* **Primary metric:** F2 of `CRITICAL` — a recall-weighted F-score (β = 2: recall counts four times as much as precision in
  the weighted harmonic mean), so misses cost more than false alarms; flagging every statement still scores poorly, but a rule that flags every
  plan-section statement is a strong floor at about 4% prevalence (F2 0.516 on the test notes at the midterm, silver labels;
  [§6.1](#61-every-system-on-the-evaluation-split), [§5.2](#52-evaluation-and-metrics)).
* **Research question:** does training on synthetic notes with look-alike distractors improve extraction from **real**
  notes beyond prompted off-the-shelf LLMs? Three registered primary comparisons answer it ([§5.3](#53-registration-test-lock-and-test-set-reuse)):
  **P1** the same Qwen2.5-1.5B trained (LoRA) vs untrained; **P2** a trained Bio_ClinicalBERT vs prompted Llama-3.3-70B;
  **P3** training with vs without look-alikes, size- and prior-matched.
* **Stage 2 (optional extension of the approved proposal, exploratory):** given a note's critical recommendations and a
  discharge letter, label each recommendation `PRESERVED` or `OMITTED`; evaluated on synthetic letters only
  ([§6.6](#66-stage-2-omission-detection-exploratory)).

**Input → output** (constructed statements, for illustration; real model outputs: [§6.11](#611-concrete-examples)):

| Statement of a consultation note (input) | Label | In the action-item list (output)? |
|---|---|---|
| "Start apixaban 5 mg twice daily; repeat echocardiogram in 3 months." | `CRITICAL` (new drug; follow-up test) | yes |
| "Known hypertension, treated with amlodipine for 10 years." | `HISTORY` | no |
| "Pulmonary embolism ruled out by CT angiography." | `RULED_OUT` | no |
| "Received IV furosemide 40 mg on admission." | `DONE_INPATIENT` | no |
| "Repeat troponin in 6 hours; continue telemetry." | `INPATIENT_PLAN` | no |

## 3. Visual abstract

The figure at the [top of this README](#headline-results) summarises the project in one image:

1. **Input** — a specialist consultation note, shown statement by statement with each statement's label type, including
   look-alikes that share a drug or test with an action item.
2. **Classifier** — trained on synthetic notes whose labels were planted before the text was written, compared with rules
   and prompted LLMs, tested on real MTSamples notes (thresholds from 20 real_dev notes, results on 60 real_test notes).
3. **Output and use** — the action-item list for the discharge letter (CRITICAL statements included; history, ruled-out
   diagnoses, completed treatment and in-hospital orders excluded), with the research question and the headline result.

*The figure is generated by `python -m consulttrace.report.final_visuals` from the final deck's design; its headline-result
line is filled from `results/final/final_analysis.json` once the registered final analysis exists.*

## 4. Datasets and data generation

Three kinds of data: **synthetic consultation notes** (training and controlled tests; labels by construction), **real
MTSamples consultation notes** (evaluation only; never trained on, except the cross-fitted real_dev experiment S), and an
**unlabelled pool of real MTSamples consults** (style examples for data v2; pseudo-labels for experiment D).

<!-- results:datasets:start -->
*Generated from [`data/processed/dataset_summary.json`](data/processed/dataset_summary.json), [`data/real/mtsamples_stats.json`](data/real/mtsamples_stats.json), [`data/processed/real80_notes_meta.jsonl`](data/processed/real80_notes_meta.jsonl) and [`data/real/distill/pool_manifest.json`](data/real/distill/pool_manifest.json). One statement (sentence or list item) is one example.*

| Split | Notes | Statements | CRITICAL | Reference labels | Used for |
|---|---|---|---|---|---|
| Synthetic train | 1,137 | 37,409 | 3,746 (10.0%) | planted (by construction) | training |
| Synthetic dev | 190 | 6,224 | 608 (9.8%) | planted (by construction) | checkpoint selection; synthetic-dev thresholds (reported next to the main ones) |
| Synthetic test: unseen archetypes | 197 | 6,252 | 649 (10.4%) | planted (by construction) | synthetic test |
| Synthetic test: held-out writer model (Qwen3.6) | 114 | 4,698 | 393 (8.4%) | planted (by construction) | synthetic test (generator shift) |
| Synthetic test: held-out specialties (infectious disease, psychiatry) | 141 | 4,472 | 481 (10.8%) | planted (by construction) | synthetic test (specialty shift) |
| Real dev (MTSamples) | 20 | 1,256 | 39 (3.1%); silver 36 | AI panel, frozen (silver kept for sensitivity) | thresholds, every model and variant choice, error analysis |
| Real test (MTSamples) | 60 | 3,336 | 130 (3.9%) | AI panel | the registered final analysis (scored once) |

Synthetic total: 1,779 notes, 59,055 statements.

**The 80 real notes** (text-free metadata, [`data/processed/real80_notes_meta.jsonl`](data/processed/real80_notes_meta.jsonl)): 20 real_dev / 60 real_test; screened 'yes' 58, 'maybe' 22; 69 specialist consults + 11 admission H&Ps; 72 inpatient, 6 emergency department, 2 unclear; specialty group: 41 in the six training specialties, 19 in the two held-out ones, 20 other.

**Selection funnel** ([`data/real/mtsamples_stats.json`](data/real/mtsamples_stats.json)): 4,999 CSV rows → 4,966 with text → 2,357 unique texts → 322 consult-like → 200 with ≥ 2 plan statements → 198 candidates (150–2,000 words) → LLM screening → 80 selected ('yes' + 'maybe'), stratified into dev and test.

**Unlabelled pool** (experiment D; [`data/real/distill/pool_manifest.json`](data/real/distill/pool_manifest.json), text-free): 242 consult-like MTSamples notes outside the annotated 80 → 233 without outpatient notes → 142 without screened outpatient settings → 113 after the category filter → 0 near-duplicates of the 80 dropped (max word 5-gram Jaccard 0.0935) → **113 notes, 5,867 statements**, no human or panel label.
<!-- results:datasets:end -->

**Fields** (one JSON object per statement; `data/processed/*.jsonl`): `statement_id` (`<note_id>#<index>`), `note_id`,
`split`, `specialty`, `section`, `text`, `prev_text`, `next_text`, `position`, `is_list_item`, `binary` (1 = CRITICAL),
`type`, `subtype`, and for synthetic notes also `generator`, `archetype_id`, `note_format`, `planted`, `item_id`,
`matched_entity`, `placed_in_plan`, `label_source`. The public text-free copy of the real statements
([`data/processed/real_statements_silver_notext.jsonl`](data/processed/real_statements_silver_notext.jsonl)) has every
field except the text.

### 4.1 Synthetic consultation notes (v1) and how they are generated

**Why synthetic.** No public consultation-note dataset with post-discharge labels exists; real clinical notes need
credentialed access and cannot be shared; and only generated data can plant a look-alike next to its action item ("stop
aspirin 81 mg" next to "aspirin 81 mg daily for years") in a controlled way — which is what the research question tests.

**Method** (the course's 13-step synthetic-data process, mapped in [`docs/synthetic_data_process.md`](docs/synthetic_data_process.md)):

1. **Knowledge base** ([`configs/kb/`](configs/kb/), provenance in [`configs/kb/PROVENANCE.md`](configs/kb/PROVENANCE.md)):
   116 clinical archetypes over 8 specialties with 1,001 critical and 1,654 look-alike facts, drafted by LLM agents and
   audited (89 items relabelled, decision D18).
2. **Scenario sampler** (`consulttrace.gen.scenario`) fixes the labels first: 2–4 critical items and 3–6 look-alikes per
   note, at least one look-alike **entity-matched** to an action item, plus the note's style.
3. **Generation** (`consulttrace.gen.run_generation`, local MLX): an LLM writes the note from the scenario with prompt
   `note_v3` ([`src/consulttrace/gen/prompts.py`](src/consulttrace/gen/prompts.py)); it first writes each item as one
   sentence, then the note that copies each sentence exactly. Generators: Gemma-4-26B-A4B and gpt-oss-120b (training
   families), Qwen3.6-35B-A3B (held-out writer, test only); temperature 0.8, top-p 0.95
   ([`configs/models.yaml`](configs/models.yaml)). Every rendered prompt and raw output is stored
   ([`data/synthetic/v1/raw/`](data/synthetic/v1/raw/)).
4. **Deterministic validation** (`gen.parse_validate`): each item sentence must be found verbatim (or ≥ 0.88 similar) and
   aligned to one statement; up to 3 attempts per note; the numbers of each item are recorded (`checks.facts_kept`) but
   not enforced.
5. **Cross-family audit** (`gen.audit`, prompt `audit_v1`; no model audits its own notes): unplanted recommendations are
   deleted (≤ 2 sentences per note, otherwise the note is excluded); unplanted in-hospital orders are retyped
   `INPATIENT_PLAN`; disagreements with a planted label are flagged, not removed (D23).
6. **Finalize and build** (`gen.finalize`, `data.build`): knowledge-base corrections, labels by construction, statement
   dataset ([`data/processed/synthetic_statements.jsonl`](data/processed/synthetic_statements.jsonl)).

**Controlled attributes** (per note, fixed by the sampler; one full scenario is shown in [§6.11](#611-concrete-examples)):
specialty and archetype; consult question, admission context, hospital day, age, sex, key findings; per item its type,
entity, section, phrasing (imperative, hedged, "we will", medication-list entry, status-post fragment, …) and whether it
carries an explicit timing cue; for look-alikes, entity matching and placement inside the plan; note format (4), length
(3), abbreviation density (3) and author role (4).

**Sampling and splits.** The generation plan (`gen.plan`) fixes the splits **before** generation and keeps them
archetype-disjoint: per training specialty 12 archetypes for train, 2 for dev and 2 for the unseen-archetype test (D10);
the held-out writer (Qwen3.6) writes only test archetypes; infectious disease and psychiatry are test-only specialties.

**Filtering, quality checks and counts** — every planned note, what was excluded and why:

<!-- results:generation:start -->
*Generated from [`data/synthetic/v1/plan_summary.json`](data/synthetic/v1/plan_summary.json) and [`data/synthetic/v1/finalize_summary.json`](data/synthetic/v1/finalize_summary.json).*

| Stage | Count |
|---|---|
| Scenarios planned (labels fixed before any text) | 2,032: train 1,296, dev 216, test: unseen archetypes 216, test: held-out writer model (Qwen3.6) 144, test: held-out specialties (infectious disease, psychiatry) 160 |
| … by generator | Gemma-4-26B-A4B 944, gpt-oss-120b 944, Qwen3.6-35B-A3B 144 |
| Excluded: failed deterministic validation after ≤ 3 attempts | 124 |
| Excluded: knowledge-base rule P4 (a home drug written 'continue unchanged' contradicts a critical change) | 103 |
| Excluded: knowledge-base rule P8 (two contradictory critical items) | 7 |
| Excluded: more than 2 unplanted post-discharge recommendations (audit B) | 19 |
| Repaired: unplanted recommendation sentences deleted (≤ 2 per note) | 219 sentences in 188 notes |
| Retyped by the audit: unplanted in-hospital orders → INPATIENT_PLAN | 783 statements |
| Relabelled by knowledge-base corrections (rules A1–A7, decision D18) | 522 statements in 472 notes |
| Flagged, kept: auditor disagrees with a planted label (D23) | 464 items in 381 notes |
| **Kept** | **1,779** of 2,032 (Gemma-4-26B-A4B 839, gpt-oss-120b 826, Qwen3.6-35B-A3B 114) |
<!-- results:generation:end -->

**What the label-quality checks show** (60-note stratified sample, 1,948 statements; LLM-based estimates by the same model
family that wrote the knowledge base, so not independent of the data —
[`reviews/testing_agents/qa_synthetic_review.md`](reviews/testing_agents/qa_synthetic_review.md), [`reviews/README.md`](reviews/README.md)):

| Dimension | Estimate |
|---|---|
| Binary label consistency (CRITICAL vs not) | 11 label errors = 0.56% [0.3%, 1.0%]; planted labels 0 of 462 wrong |
| Six-way label consistency | 101 type errors = 5.2% [4.3%, 6.3%] |
| Clinical realism | mean 2.95 / 5; clinical errors in 34 of 60 notes; contradictions in 15 of 60 |
| Fidelity to the planned numbers | `checks.facts_kept` is false in 93 of the 1,779 kept notes (112 of 13,271 items): a number was dropped or garbled in the written sentence; the label follows the sentence actually written |
| AI-panel check (final milestone) | five AI judges labelled 30 synthetic notes blind: CRITICAL recall 0.990, precision 0.915 against the dataset labels ([§4.4](#44-reference-labels-of-the-real-notes-the-ai-judge-panel)) |
| Human verification | not done: the planned human read was replaced by the AI panel (D37, approved by the instructor, D41) |

**Limitations of the synthetic data.** They are easy to tell from real notes. In the midterm EDA — all 1,779 kept v1 notes
(every split) against the 80 real notes, or against real dev with silver labels where labels are needed
([`reports/eda/eda_stats.json`](reports/eda/eda_stats.json), key findings; EDA report:
[`reports/eda/EDA_report_public.html`](reports/eda/EDA_report_public.html)) — a TF-IDF classifier separates synthetic from
real notes with AUC 1.00 (plan-section statements 0.96); synthetic notes are shorter (median 361 vs 568 words), have far
fewer in-hospital plans per action item (0.43, audit retypes included, vs 2.11 on real dev) and carry explicit timing cues
more often (23% of CRITICAL statements vs 11% on real dev). The data-v2 acceptance check measures the same gaps on another
basis — v1's kept train + dev notes, planted in-hospital plans only, and real_dev + the unlabelled pool for the lengths —
so its v1 values differ: 24.8% cues, 0.30 planted in-hospital plans per CRITICAL, median 359 vs 504 words
([§6.10](#610-improvement-cycles); both bases side by side in
[`data/synthetic/v2/acceptance_v1_baseline.md`](data/synthetic/v2/acceptance_v1_baseline.md)). This gap motivated data v2
([§4.5](#45-synthetic-data-v2-tested-and-rejected)). About 7% of dev/test knowledge-base facts also occur in train (the splits are
archetype-disjoint, not fact-disjoint; `eda_stats.json` → `leakage`).

### 4.2 Real notes (MTSamples)

* **Name and source:** MTSamples transcription samples (https://www.mtsamples.com) via the Hugging Face mirror
  [`harishnair04/mtsamples`](https://huggingface.co/datasets/harishnair04/mtsamples) (`data/raw/mtsamples/mtsamples.csv`,
  SHA-256 in [`data/raw/mtsamples/SHA256SUMS`](data/raw/mtsamples/SHA256SUMS)). Public sample notes; licence in [§4.3](#43-licences).
* **Selection** (funnel and composition in the table above; steps and validation in
  [`data/real/PROVENANCE.md`](data/real/PROVENANCE.md)): de-duplication by normalised text, consult-like notes with ≥ 2
  plan statements and 150–2,000 words, then screening by LLM agents for inpatient specialist consultations (each candidate
  screened once, by one of two agents; D12). The 80 selected notes are the "yes" and "maybe" candidates (one garbled note
  excluded; `PROVENANCE.md` step 4): MTSamples has no further consultation notes of this kind, so no fresh holdout exists.
* **Splits:** 20 real_dev / 60 real_test, stratified (`consulttrace.real.select`), fixed at the midterm.
* **Preprocessing:** section headers recovered and the note segmented into statements with the same segmenter as the
  synthetic notes (`consulttrace.segment`, version seg_v3; 4,592 statements).
* **Labels:** the AI-panel reference labels ([§4.4](#44-reference-labels-of-the-real-notes-the-ai-judge-panel)); the midterm's
  silver labels (two blind LLM annotators of the same model + an LLM adjudicator; Cohen's κ A vs B 0.96 six-way and binary,
  a measure of LLM self-consistency) are kept for sensitivity analyses.
* **Access:** the note text is **not committed** (MTSamples terms, [§4.3](#43-licences)); every id, split, label and
  metadata field is, in text-free files. Rebuild the text files from the CSV and check their hashes: [§4.8](#48-access-rebuild-and-folder-map).
* **Limitations:** curated sample notes, not a random hospital sample; 60 test notes give wide intervals; pulmonology is
  nearly absent; 39 of the 80 notes come from specialties outside the six training specialties (the specialty group of every note is
  in the metadata; the final analysis does not break results down by it — future work).

### 4.3 Licences

Code: **MIT**; synthetic data: **CC BY-NC 4.0**; MTSamples: educational use, text not committed; every model's licence below.

<details><summary><b>Licence of every asset</b> (click to expand)</summary>

| Asset | Licence / terms |
|---|---|
| Code in this repository | **MIT** ([`LICENSE`](LICENSE); decided by both members, D40) |
| Synthetic notes, letters and their labels (`data/synthetic/` and the statement files derived from it, `data/processed/synthetic_statements*.jsonl`) | **CC BY-NC 4.0** ([`data/synthetic/LICENSE`](data/synthetic/LICENSE); D44): reuse with attribution, non-commercial. Written by the open-weight models below from a knowledge base drafted by Claude Opus 5.5; Anthropic's terms assign outputs to the user, but its Usage Policy restricts using outputs to train AI models without prior authorization — the non-commercial licence is the cautious choice for this indirect use (D44) |
| MTSamples (`data/raw/mtsamples/`, `data/real/`) | public sample transcriptions: the site lets users "print, share, or link to these sample reports for educational purposes", with credit and a link to https://www.mtsamples.com (Internet Archive capture of 2026-10-30, checked 2026-12-01). Republishing them, or using them as a dataset, is not addressed, so the note text is **not committed**; text-free ids, labels, hashes and rebuild scripts are. Hugging Face mirror tagged apache-2.0 by its uploader (an uploader's label, not the site's) |
| AI-panel labels, votes and statistics (`data/real/labels/real80_panel_dev*.jsonl`, `data/real/panel/*/final/`, `data/synthetic/panel_validation/`) | outputs of GitHub Copilot sub-agents running an Anthropic Claude model (amendment 4); the terms of GitHub Copilot and of the underlying model apply; published as ids, labels, votes and statistics only (no MTSamples text) |
| Gemma-4-26B-A4B (generator, auditor) | apache-2.0 on the model card, which links the Gemma 4 licence |
| gpt-oss-120b (generator, auditor, prompted baseline) | apache-2.0 |
| Qwen3.6-35B-A3B (held-out generator), Qwen2.5-1.5B-Instruct (prompted baseline, LoRA base) | apache-2.0 |
| Llama-3.3-70B-Instruct (prompted baseline; teacher in experiment D) | Llama 3.3 Community License (acceptable-use policy applies). In the exploratory distillation experiment D its zero-shot answers label the unlabelled pool and train the BERT-D (and, if run, LoRA-D) students; the licence requires "Llama" at the start of the name of a distributed model trained on Llama outputs — the student weights are **not distributed** (`results/checkpoints/` is git-ignored) |
| Bio_ClinicalBERT | MIT (keep the copyright notice if weights are ever redistributed; none are) |
| all-mpnet-base-v2 (EDA embeddings, Stage-2 matcher) · Mistral-Small-3.2-24B (Stage-2 LLM judge) | apache-2.0 |
| Claude Opus 5.5 (knowledge base, QA, silver labels, error categories) | Anthropic terms: outputs are assigned to the user; the Usage Policy needs prior authorization to "use outputs to train an AI model" — see the synthetic-data row |
| Pilot only: Nemotron-3.5 (other / OpenMDW-1.1), GLM-4.7-Flash (MIT) | — |

</details>

**What the public repository withholds** ([`docs/publication_notes.md`](docs/publication_notes.md), decisions D35/D36): every
file that holds MTSamples text (the 80 notes, their statements, the panel packets, rounds and transcripts of the real
notes, the data-v2 style-exemplar excerpts and the unlabelled pool), listed with SHA-256 in
[`data/real/SHA256SUMS_excluded`](data/real/SHA256SUMS_excluded) and [`data/real/SHA256SUMS_withheld`](data/real/SHA256SUMS_withheld).
Reports that quote real notes are published as public versions with the quotations withheld. One listed hash, of the
original error analysis, is that of the team's edited copy, not of the build machine's earlier copy
([`docs/publication_notes.md`](docs/publication_notes.md) §1). Real-note excerpts in this
README are short, from real_dev notes only, and credited to MTSamples.com.

### 4.4 Reference labels of the real notes: the AI judge panel

**Why.** The midterm plan was human gold labels for the real notes; about 4,150 human labels were not feasible for the
two-person team, so an **AI judge panel** labels every statement of the 80 real notes instead (D37, registered as amendment
2 before any panel label existed; approved by the course instructor, D41). These are called **AI-panel labels**, never
"gold". Protocol: [`docs/panel_protocol.md`](docs/panel_protocol.md) and [`docs/research_protocol_v2_1.md`](docs/research_protocol_v2_1.md) §4.

* **Judges:** five LLM judges with distinct clinical roles — hospitalist, primary-care physician, consulting specialist,
  clinical pharmacist, transitions-of-care nurse — applying the unchanged guidelines v1.2.1. Each is a fresh GitHub Copilot
  sub-agent running Claude Opus 5.5 (`claude-opus-5.5`, reasoning effort max) — the model of every agent in this project,
  including the annotators of the midterm silver labels and the knowledge-base drafts, so the panel, the silver labels and
  the synthetic labels share one model family; none of the evaluated systems is a judge. Prompts:
  [`prompts/panel/`](prompts/panel/) (frozen and hashed in amendment 4, `prompts/panel/SHA256SUMS`).
* **Round 0, blind and independent:** each judge labels every statement of a note from a packet that shows only the note
  text (no silver label, prediction, split or other judge's answer). A unanimous six-way label is final.
* **Deliberation:** every disputed statement goes through up to 3 rounds in which each judge sees the other judges'
  previous labels and reasons, attributed by role, and keeps or changes its label with an argument; unanimity ends it.
* **Fallback** after round 3: a label with ≥ 3 of 5 votes, else the binary majority and a fixed guideline-derived
  precedence.
* **Check before any real note:** the same procedure on 30 synthetic notes whose labels are known by construction (no
  acceptance threshold was registered; the result is reported, not used as a pass/fail gate).
* **Order (firewall):** the 20 real_dev notes first, their labels frozen with SHA-256 and an OpenTimestamps proof
  ([`logs/registration/dev_panel_labels.sha256.ots`](logs/registration/dev_panel_labels.sha256.ots)) before any threshold or
  choice used them; the 60 real_test notes only after the systems freeze (`results/final_freeze_manifest.json`; the
  packet builder refuses otherwise): packets built 2026-12-18 09:14:56, labels frozen at 10:52:36
  ([`logs/registration/test_panel_labels.sha256.ots`](logs/registration/test_panel_labels.sha256.ots)), before any
  real_test metric.
* **Sensitivity labels:** the panel's round-0 majority labels (no deliberation), the statements with a unanimous round-0
  vote, and the silver labels; the primaries are recomputed with each ([§6.2](#62-the-registered-primary-comparisons)).

<!-- results:panel:start -->
*Generated from [`data/synthetic/panel_validation/final/stats.json`](data/synthetic/panel_validation/final/stats.json), [`data/real/panel/dev/final/stats.json`](data/real/panel/dev/final/stats.json), [`data/real/panel/test/final/stats.json`](data/real/panel/test/final/stats.json), [`results/final/showcase/panel_deliberation_showcase.json`](results/final/showcase/panel_deliberation_showcase.json) (text-free).*

| Phase | Notes / statements | Round-0 Fleiss κ (6-way / binary) | Unanimous in round 0 | Disputed → consensus in round 1 / 2 / 3 | Decided by fallback | Final label ≠ round-0 majority (binary changes) |
|---|---|---|---|---|---|---|
| Synthetic validation (labels known by construction) | 30 / 952 | 0.987 / 0.998 | 98.4% | 15 → 13 / 1 / 1 | 0 | 3 (0) |
| real_dev (frozen) | 20 / 1,256 | 0.979 / 0.981 | 97.9% | 27 → 19 / 7 / 1 | 0 | 6 (2) |
| real_test | 60 / 3,336 | 0.960 / 0.956 | 95.5% | 149 → 129 / 15 / 5 | 0 | 19 (5) |

| Phase | Reference label set | CRITICAL reference / panel | Panel recall | Panel precision | κ binary | κ 6-way |
|---|---|---|---|---|---|---|
| Synthetic validation (labels known by construction) | dataset labels (planted) | 98 / 106 | 0.990 | 0.915 | 0.945 | 0.849 |
| real_dev (frozen) | silver (earlier LLM annotation, not gold) | 36 / 39 | 1.000 | 0.923 | 0.959 | 0.955 |
| real_test | silver (earlier LLM annotation, not gold) | 115 / 130 | 0.983 | 0.869 | 0.920 | 0.955 |

**Deliberation example** (dev statement `mts-4182#79`, assessment and plan; MTSamples.com): round 0: 2 CRITICAL – 3 INPATIENT_PLAN; round 1: 2 CRITICAL – 3 INPATIENT_PLAN; round 2: 3 CRITICAL – 2 INPATIENT_PLAN; round 3: 5 CRITICAL → CRITICAL/FOLLOW_UP_VISIT (panel:consensus_r3). The round-0 majority was INPATIENT_PLAN and the midterm silver label INPATIENT_PLAN: the minority view won by argument. Votes and condensed arguments by role: [`results/final/showcase/panel_deliberation_showcase.json`](results/final/showcase/panel_deliberation_showcase.json).
<!-- results:panel:end -->

![AI panel: round-0 agreement and how the labels were decided (synthetic validation and real_dev), and CRITICAL recall and precision of the panel and of each judge against the labels known by construction of the 30 synthetic notes](visuals/result_figures/fig_panel.png)

*AI panel: round-0 agreement of the five judges and how the final labels were decided, on the 30 synthetic validation notes,
the 20 real_dev notes and the 60 real_test notes, and CRITICAL recall and precision against the labels known by
construction of the synthetic notes. Figure: `python -m consulttrace.report.final_figures`.*

**Does deliberation make the labels more accurate?** Not measurably. On the 30 synthetic notes, deliberation changed 3
final labels relative to the round-0 majority (none between CRITICAL and not) and did not improve agreement with the
labels known by construction: on the 15 deliberated statements the final label agrees six-way with the known label for 6
(40.0%) against 7 (46.7%) for the round-0 majority, binary 15 of 15 for both. Every label the deliberation changed moved
to the view of the round-0 minority (synthetic notes 3 of 3, real_dev 6 of 6, real_test 19 of 19)
([`data/synthetic/panel_validation/final/stats.md`](data/synthetic/panel_validation/final/stats.md)). Deliberation
settles disputes and leaves an auditable trail of arguments; the deliberation example above illustrates that process, not
its accuracy, and the round-0 majority labels are a registered sensitivity analysis
([§6.2](#62-the-registered-primary-comparisons)). Unanimity and consensus among copies of one model measure
self-consistency, not correctness.

**Test-set labels in numbers.** 60 independent judge runs in round 0 (12 packets of 5 notes × 5 judges; every judge
labels all 3,336 statements) and 70 in deliberation (50 / 15 / 5 in rounds 1 / 2 / 3); every one of the 149 disputed statements ended in consensus, none by the
fallback; 19 final labels differ from the round-0 majority (5 of them CRITICAL vs not). The text-free votes of every round
are public ([`data/real/panel/test/final/votes.jsonl`](data/real/panel/test/final/votes.jsonl)); the packets and transcripts
quote MTSamples text and stay outside the repository.

**Limits of AI-panel labels:** all five judges share one base model, so their errors are correlated and unanimity overstates
certainty; there is no human ground truth for the real notes; the silver labels came from the same model family, so
panel–silver agreement is partly an upper bound; the synthetic validation measures agreement with labels produced by our own
pipeline ([`docs/panel_protocol.md`](docs/panel_protocol.md) §12).

**Does another model family agree? Only moderately** (the registered optional check, amendment 2; run on the 20 real_dev
notes after the systems freeze — the protocol had planned it before the freeze if time allowed — so it changes no frozen
system or decision; [`panel_open_weight_check.md`](results/final/panel_open_weight_check.md)). The same five judge prompts and packets, answered round 0 only by the open-weight
Mistral-Small-3.2-24B (4-bit, local, greedy, one note per call), agree with the final panel labels at binary κ 0.674
[0.401, 0.820] and six-way κ 0.536 [0.405, 0.643] (note-level 95% intervals), against within-panel round-0 binary κ 0.864
for the Mistral judges and 0.981 for ours. The two panels call 39 and 37 statements CRITICAL, 26 of them the same; 18 of
the 24 binary disagreements are on the action-item vs in-hospital-plan boundary; most of the six-way gap is a convention
(250 statements are OTHER for our panel and HISTORY for Mistral's) that does not touch the binary target. The silver labels,
also made with Claude, side with our panel (binary κ 0.959 vs 0.676). This does not show which panel is right — Mistral's
is a smaller, quantised model without deliberation, on prompts tuned with Claude — but it shows that the panel's high
agreement measures one model family's self-consistency more than reliability: scores against these labels, the CRITICAL
ones above all, carry uncertainty that no reported interval includes.

### 4.5 Synthetic data v2 (tested and rejected)

An EDA-driven redesign of the synthetic notes, registered before any v2 note existed (amendments 2, 3 and 6;
[`configs/generation_v2.yaml`](configs/generation_v2.yaml)): the core train + dev splits only (1,512 notes; the synthetic
test splits stay v1), the same generators and audit, explicit timing cues only with probability 0.10, more planted
in-hospital plans (plus 0–2 generic consult-service in-hospital lines per note), longer notes, and 1–2 **style examples**
per note: excerpts (≤ 120 words) of unlabelled MTSamples consults, never one of the 80 annotated notes (checked against the
real_test notes: no near-duplicate, [`results/qa/v2_exemplar_pool_vs_real_test.json`](results/qa/v2_exemplar_pool_vs_real_test.json)).
v2 was to be accepted only if it passed **six pre-registered criteria**. Both 96-note pilots — the first with prompt
note_v4, the second with the one revision the rule allowed (note_v5, amendment 6) — met five of them but failed C5, the
plan-section realism test, so v2 was **rejected** under the registered rule (decision D43): no v2 note trains any model
and v1 stays the training data. Criteria, results and history: [§6.10](#610-improvement-cycles) and
[`data/synthetic/v2/acceptance.md`](data/synthetic/v2/acceptance.md).

### 4.6 Unlabelled MTSamples pool (experiment D)

The MTSamples consult-like notes outside the annotated 80, filtered like the data-v2 exemplar pool and checked for
near-duplicates of all 80 annotated notes (funnel in the table above;
[`data/real/distill/pool_manifest.json`](data/real/distill/pool_manifest.json), built by `consulttrace.distill.pool`).
No human or panel label exists for them. In the exploratory experiment D (amendment 5), Llama-3.3-70B with the registered
zero-shot prompt labels their statements (pseudo-labels, `consulttrace.distill.labels`), and a BERT student trains on
synthetic v1 + these statements. The pool text and the pseudo-labelled statements stay local (MTSamples text).

### 4.7 Stage-2 discharge letters (synthetic)

500 discharge letters for 250 synthetic notes, written by a model of another family than the note's generator: for each
note a *complete* letter and an *omission* letter that leaves out 1–2 critical items by construction
([`data/synthetic/v1/letters/`](data/synthetic/v1/letters/), prompt `letter_v1` in `consulttrace.gen.letters`). Only
letters that pass a deterministic number/entity check are used; counts and results in [§6.6](#66-stage-2-omission-detection-exploratory).
The check is lexical, not a clinical validation.

### 4.8 Access, rebuild and folder map

* **In the repository:** all synthetic data, the statement datasets, the real notes' text-free metadata, labels (silver and
  AI panel), the panel's votes and statistics, every prediction file, and the summaries of the unlabelled pool. Folder by
  folder, with what is public and what stays local and why: [`data/README.md`](data/README.md).
* **Rebuilt locally** (MTSamples text): download the CSV, check its hash, rebuild the corpus, then compare the rebuilt files
  with [`data/real/SHA256SUMS_excluded`](data/real/SHA256SUMS_excluded) — commands in [§7](#7-reproducibility). Rebuilding
  the 80 annotated files byte for byte from the public inputs has not been verified; the metrics do not need them (text-free
  copies, D36).

## 5. Models and pipeline

![Pipeline: synthetic notes train the models; real notes are labelled by an AI judge panel and only evaluated; unlabelled real notes feed the distillation experiment](visuals/pipeline.png)

*The final pipeline (`python -m consulttrace.report.final_visuals`). Row 1: synthetic notes, whose labels are fixed by a
scenario sampler before an LLM writes the text; data v2 (the EDA-driven fix) was tested in two pilots and rejected
([§4.5](#45-synthetic-data-v2-tested-and-rejected)). Row 2: real MTSamples notes, labelled by the five
AI judges ([§4.4](#44-reference-labels-of-the-real-notes-the-ai-judge-panel)) and never trained on, except the registered
cross-fit S on dev notes. Row 3: unlabelled real consults labelled by Llama-3.3-70B for the distillation experiment D. Row 4:
every system classifies the same statements; thresholds come from the 20 dev notes, the systems are frozen, and the 60 test
notes are scored once.*

```mermaid
flowchart LR
  KB["Knowledge base<br/>116 archetypes"] --> SC["Scenario sampler<br/>labels fixed first"] --> GEN["Local LLM writes the note<br/>(Gemma-4, gpt-oss; Qwen3.6 test only)"]
  GEN --> QC["Validation + cross-family audit"] --> SYN["Synthetic statements<br/>(train / dev / 3 test splits)"]
  SYN --> TR["Train: Bio_ClinicalBERT, Qwen2.5-1.5B + LoRA<br/>(3 seeds; variants, ablations)"]
  MTS["MTSamples: 80 consult notes"] --> SEG["Sections + statements"]
  SEG --> PANEL["AI judge panel (5 roles)<br/>real_dev labels frozen first"]
  TR --> SCORE["Score every real statement"]
  LLM["Prompted LLMs<br/>(Llama-3.3-70B, gpt-oss-120b)"] --> SCORE
  SEG --> SCORE
  PANEL --> THR["real_dev: max-F2 thresholds,<br/>variant and model choices"]
  SCORE --> THR --> FRZ["Systems freeze<br/>(hash manifest)"] --> TEST["real_test panel labels<br/>→ registered final analysis (test lock)"]
  PANEL --> TEST
```

**Systems.** Every system classifies the same statements; trained systems see synthetic training data only (except the
cross-fitted S and the distilled D variants).

| System | Type | Role in the comparison | Why this model | Configuration |
|---|---|---|---|---|
| Bio_ClinicalBERT (110M) | fine-tuned encoder | **proposed** (P2); seed ensemble of seeds 13–15 | the strongest model family on the closest task (CLIP, ref. 1); beats prompted GPT-4 on MTSamples NER (ref. 25) | `[CLS] section \| statement [SEP] previous … next [SEP]`, ≤ 160 tokens; class-weighted cross-entropy ([§5.1](#51-training)) |
| Qwen2.5-1.5B + LoRA | fine-tuned small LLM | **proposed** (P1); seed ensemble | tests whether a small generative model, fine-tuned, closes the gap to prompted LLMs (a LoRA-tuned 8B beat GPT-4o on assertion classification, ref. 23); its untrained twin isolates the training effect | the same context as a yes/no question in the chat template; score = P(yes); rank-8 LoRA; scored in float32 ([§6.10](#610-improvement-cycles)) |
| Qwen2.5-1.5B yes/no, untrained | zero-shot scorer | **control** for P1 | the same model, prompt, context and scoring without training: the matched test of the research question | as above, no adapter |
| Llama-3.3-70B-Instruct (4-bit MLX) | prompted LLM, zero-shot | **baseline** (P2): the off-the-shelf comparator | a large open-weight instruction model that runs locally; registered as the off-the-shelf comparator before any result | the note as numbered statements → a JSON list of the CRITICAL ones; greedy; no threshold |
| gpt-oss-120b (MXFP4; spelled "gpt-oss-120B" in the registered files: configuration, `final_analysis.json`, its tables) | prompted LLM, zero-shot | comparator (secondary) | a second, reasoning-model family; real notes only (it wrote synthetic training notes) | as above; reasoning effort low |
| Llama-3.3-70B, real-dev-shot | prompted LLM, 2 worked examples | comparator that also uses real_dev notes (2 as worked examples; the trained systems use all 20 for their thresholds) (secondary) | fairness: the trained systems' thresholds use real_dev notes | two real_dev notes (mts-3133, mts-3859) with their panel labels in the prompt; excluded from its own real_dev evaluation |
| Variants of the trained models | fine-tuned | tuning (T1, T2), data v2, ablations L and R, cross-fit S, distillation D | the improvement cycles and controlled ablations of [§6.10](#610-improvement-cycles) | [§5.1](#51-training) |
| Midterm baselines: majority class, R1 plan-section rule, R2 section + ConText-style cues, TF-IDF + logistic regression, prompted Qwen2.5-1.5B | trivial, rules, classic ML, prompted | floors and shortcut checks (midterm results; notebook 02 on real_dev) | transparent floors; TF-IDF measures shortcut reliance (CLIP's lexical baseline) | [`notebooks/02_baseline.ipynb`](notebooks/02_baseline.ipynb) §1 |

**Inference and post-processing.** A trained scorer gives each statement a probability of `CRITICAL`; a seed ensemble
averages the three seeds' scores; one max-F2 threshold, chosen on the real_dev notes, turns scores into decisions and is
applied unchanged to real_test. A prompted LLM's JSON answer is parsed into decisions (an unparseable answer flags nothing
in that note). The action-item list is the set of statements decided `CRITICAL`; Stage 2 checks that list against a letter.

### 5.1 Training

| | Bio_ClinicalBERT (110M) | Qwen2.5-1.5B + LoRA | TF-IDF + logistic regression |
|---|---|---|---|
| Model version | `emilyalsentzer/Bio_ClinicalBERT`, revision pinned in [`configs/model_revisions.yaml`](configs/model_revisions.yaml) | `mlx-community/Qwen2.5-1.5B-Instruct-bf16`, pinned revision; frozen base, LoRA adapters trained | scikit-learn |
| Initialisation | pre-trained checkpoint + a new classification head | pre-trained base; LoRA (rank 8, scale 20, dropout 0) on the top 16 layers | from scratch |
| Training data | synthetic train: 37,409 statements (3,746 CRITICAL) | every CRITICAL statement, every planted look-alike and a seeded 25% of the rest (16,014 examples for seed 13) | synthetic train |
| Optimiser, learning rate | AdamW (weight decay 0.01), 2e-5, linear schedule with 10% warm-up | Adam (`mlx_lm` default), 1e-4; prompt masked | L2-regularised, class-balanced; C ∈ {0.3, 1, 3, 10} → 3 |
| Batch size, epochs | 32, 3 | 16, 1 (1,001 iterations for seed 13) | — |
| Loss | class-weighted cross-entropy (positive weight = negatives / positives) | next-token loss on the yes/no answer | log loss |
| Stopping and checkpoint selection | fixed 3 epochs; the epoch with the best synthetic-dev PR-AUC | fixed 1 epoch; the final adapter; validation loss on 800 synthetic-dev statements | C by synthetic-dev PR-AUC |
| Seeds | 13, 14, 15 (the registered systems are their seed ensemble) | 13, 14, 15 (seed ensemble) | — |
| Hardware, time | Apple M5 Max (128 GB unified memory), PyTorch MPS; 26–60 min per run (training and scoring every split) on the shared GPU: `minutes` in [`results/experiment_logs/`](results/experiment_logs/) of the midterm seeds 14–15 and of the final-milestone runs T1, T2 and L-with (seeds 13–15) and L-without (seed 13); the midterm seed-13 log records no time | the same machine, MLX; ≈ 30 min of training (`train_minutes`); scoring every split ≈ 15 min in bf16, ≈ 33 min in float32 (`score_minutes`) | CPU |

Logs, thresholds and training curves: [`results/experiment_logs/`](results/experiment_logs/) and
`results/predictions/<system>/config.json`.

**Final-milestone variants** (registered in amendments 2 and 5; realized training sets computed on CPU by
`python -m consulttrace.data.ablation counts`, [`reviews/agent_reports/code-train.md`](reviews/agent_reports/code-train.md) §4–5):

| Variant | What changes (everything else = v1, seeds 13–15) | Realized training set |
|---|---|---|
| BERT-T1 | label smoothing 0.1 | v1 |
| BERT-T2 | loss weight 3 on planted `INPATIENT_PLAN` and `DONE_INPATIENT` look-alikes (the main real-dev error type) | v1 |
| LoRA-T1 | 2 epochs | v1, 2,002 iterations (seed 13) |
| LoRA-T2 | planted `INPATIENT_PLAN` and `DONE_INPATIENT` look-alikes oversampled 3× | 20,546 examples, 1,285 iterations (seed 13) |
| v2 (BERT, LoRA) | data v2 with the v1 configuration — not run: v2 was rejected on its second pilot (D43) | — |
| L-without / L-with (P3) | *without*: every planted look-alike removed; *with*: as many random non-planted negatives removed (seed 2026), so size and prior match | BERT: 32,276 statements, 3,746 CRITICAL (11.6%) in both arms; LoRA: equal realized examples (10,881, 681 iterations for seed 13) |
| R1 / R2 | *R1*: without the 288 positives relabelled by rule A1 (D18); *R2*: without 288 random positives, stratified by subtype | BERT only (LoRA R1/R2 registered but not run): 37,121 statements, 3,458 CRITICAL in both |
| S (cross-fit) | + the real_dev notes of one fold with their panel labels (2 folds of 10 notes); threshold on the other fold | v1 + 603 or 653 real statements |
| D (distillation) | + the 5,867 statements of the unlabelled pool with Llama-3.3-70B pseudo-labels | v1 + pool |

**Exact commands.** Midterm runs, in order: `bash scripts/run_midterm_experiments.sh`; the extra seeds:
`bash scripts/run_bert_seeds.sh`, `bash scripts/run_lora_seeds.sh`. The core commands:

```bash
export PYTHONPATH=src
.venv/bin/python -m consulttrace.baselines.run_classic                                   # majority, R1, R2, TF-IDF + LR
.venv/bin/python -m consulttrace.models.bert_classifier --name bioclinicalbert --epochs 3 --seed 13      # and _s14, _s15
.venv/bin/python -u -m consulttrace.models.lora_qwen --name qwen2.5-1.5b_lora --epochs 1 --seed 13        # and _s14, _s15
.venv/bin/python -u -m consulttrace.models.lora_qwen --name qwen2.5-1.5b_yesno_zero --no-adapter         # untrained twin
.venv/bin/python -m consulttrace.baselines.llm_prompt --model llama-3.3-70b --mode zero \
    --data data/processed/real_statements_silver.jsonl --splits real_dev,real_test --name llm_llama70b_zero
```

The final-milestone runs are one line each in two GPU queues, [`scripts/queues/laneA.txt`](scripts/queues/laneA.txt)
(PyTorch: BERT) and [`scripts/queues/laneB.txt`](scripts/queues/laneB.txt) (MLX: LoRA, LLMs, data generation), executed
in order by `PYTHONPATH=src .venv/bin/python scripts/run_queue.py --lane A --queue scripts/queues/laneA.txt` (and lane B);
every registered run, including the two never run (LoRA R1/R2), is listed in
[`reviews/agent_reports/code-train.md`](reviews/agent_reports/code-train.md) §6. Examples:

```bash
B=".venv/bin/python -u -m consulttrace.models.bert_classifier"; Q=".venv/bin/python -u -m consulttrace.models.lora_qwen"
$Q --name qwen2.5-1.5b_lora_fp32_s13 --adapter-from qwen2.5-1.5b_lora --seed 13          # float32 re-score (bug fix)
$B --name bert_T2hn_v1_s13 --seed 13 --hard-neg-weight 3 --hard-neg-types INPATIENT_PLAN,DONE_INPATIENT
$Q --name lora_T2os_v1_s13 --seed 13 --oversample-types INPATIENT_PLAN,DONE_INPATIENT --oversample-factor 3 \
   --score-splits dev,real_dev,real_test
$B --name bert_Lwithout_v1_s13 --seed 13 --train-filter L_without                         # P3 arms: L_with / L_without
$B --name bert_R1_s13 --seed 13 --train-filter R1                                         # R1 / R2
$B --name bert_S_f1_s13 --seed 13 --add-real-fold 1 --real-train-labels panel_dev          # S: trained on fold 1
$B --name bert_D_s13 --seed 13 --add-pool-labels llama70b                                  # D (after distill.labels)
.venv/bin/python -u -m consulttrace.baselines.llm_prompt --model llama-3.3-70b --mode realdev_shot \
   --shot-labels data/processed/real_statements_panel_dev.jsonl --data data/processed/real_statements_silver.jsonl \
   --splits real_dev,real_test --name llm_llama70b_realdevshot --batch-size 2
```

### 5.2 Evaluation and metrics

* **Test sets.** *Real:* the 60 real_test MTSamples notes with AI-panel labels — the only real test set (no further
  consultation notes of this kind exist in MTSamples). *Synthetic:* three test splits with unseen archetypes, a held-out
  writer model and two held-out specialties (controlled robustness tests; the midterm metrics in
  [`results/metrics/`](results/metrics/)).
* **Metrics.** Primary: **F2** of `CRITICAL`, micro-averaged over statements. Recall alone was the proposal's metric; it
  rewards flagging everything, so the registration moved to F2 (D21). Reported next to it: recall, precision, F1, F3,
  **PR-AUC** (area under the precision–recall curve of the scores; threshold-free, so it measures ranking), **false alarms
  per note** (non-critical statements flagged per note, `OTHER` included), false alarms by look-alike type, recall by
  CRITICAL subtype, and **complete capture** (the share of notes in which every action item is found).
* **Operating points.** One max-F2 threshold per scored system on the 20 real_dev notes with AI-panel labels (seed
  ensembles: one threshold on their mean score), applied unchanged to real_test; reported next to it: the synthetic-dev
  threshold (no real data used at all) and PR-AUC. Prompted LLMs answer directly. The real-dev threshold means the main
  results are synthetic training *plus limited target-domain calibration on 20 real notes*, not zero-shot transfer; the
  synthetic-dev column of [§6.1](#61-every-system-on-the-evaluation-split) shows what the calibration adds.
* **Uncertainty.** 95% intervals from a note-level bootstrap (2,000 resamples, seed 0); paired comparisons resample the
  same notes for both systems. The intervals resample test notes only: the training seeds and the real_dev thresholds
  (20 notes, 39 action items) are held fixed, so seed and threshold-selection variance are not in them — single-seed
  results are reported next to the ensembles ([§6.1](#61-every-system-on-the-evaluation-split)) for that reason.
* **Registered primaries and multiplicity.** P1–P3 ([§2](#2-problem-statement)), decided on ΔF2 with **98.33%** intervals
  (Bonferroni over the 3 primaries): "A better" only if the interval lies above 0, "B better" only if below; otherwise "no
  significant difference detected", which is **not** evidence of equivalence (no equivalence test is run).
* **Secondary comparisons** (95%, exploratory, not corrected for multiplicity — about twenty of them): each tuned or v2
  variant vs its v1 version and vs Llama-3.3-70B; gpt-oss; the real-dev-shot Llama; S, R and D.
* **Sensitivity analyses** (registered; never change a primary decision): the primaries recomputed with silver labels,
  with the panel's round-0 majority labels (thresholds re-chosen and kept), on unanimous round-0 statements only, and on
  the registered D25 subsets.
* **Baselines and comparison models:** the table of [§5](#5-models-and-pipeline); the off-the-shelf baseline is
  Llama-3.3-70B zero-shot ([`configs/final_analysis.yaml`](configs/final_analysis.yaml), `secondary.comparator`).
* **Qualitative evaluation and error analysis:** before the freeze, errors are read on dev data only (synthetic dev and
  real_dev; D19): the midterm error taxonomy ([`results/error_analysis/error_analysis_public.md`](results/error_analysis/error_analysis_public.md)),
  false alarms by type and recall by subtype ([§6.4](#64-per-class-analysis-false-alarms-and-misses)), and worked examples
  ([§6.11](#611-concrete-examples)). The test-level error analysis ([§6.4](#64-per-class-analysis-false-alarms-and-misses),
  [§6.9](#69-interpretation-and-error-analysis)) is quantitative only (counts by type and subtype; no real_test text).
* **Human evaluation:** none. The planned human labels and human read were replaced by the AI judge panel (D37, D41).

**Commands** (the evaluation code is CPU-only and deterministic):

```bash
export PYTHONPATH=src
.venv/bin/python -m consulttrace.eval.final_analysis --dev-dry-run            # real_dev only, in-sample -> results/final/dev_dry_run/
.venv/bin/python -m consulttrace.eval.final_analysis --choose-variants        # registered tuning rule -> results/final/variant_choice.json
.venv/bin/python -m consulttrace.eval.final_analysis --choose-ablation-model  # P3 model -> results/final/ablation_model_choice.json
.venv/bin/python -m consulttrace.real.systems_freeze --out results/final_freeze_manifest.json results/predictions/<system> ...
.venv/bin/python -m consulttrace.panel.packets --phase test                   # then the judges, panel.validate, panel.aggregate
.venv/bin/python -m consulttrace.eval.final_analysis                         # the registered final analysis -> results/final/
.venv/bin/python -m consulttrace.report.final_readme                         # the result blocks of this README
.venv/bin/python -m consulttrace.report.final_figures                        # figures -> visuals/result_figures/
.venv/bin/python -m consulttrace.report.final_deck --render --final             # the final talk -> slides/final/ (no notes)
```

### 5.3 Registration, test lock and test-set reuse

* **Registered before the data it concerns.** The primaries were registered on 2026-11-28 before any model result
  existed; the final analysis on 2026-11-29 (D30) and its amendments 1–6 later, each before the data it governs
  ([`configs/primary_comparisons.yaml`](configs/primary_comparisons.yaml)). [`logs/preregistration.log`](logs/preregistration.log)
  records the SHA-256 of every version with the state at registration (and discloses that amendment 1 was written after
  the midterm's LoRA seed-14/15 results on silver test labels were visible; it restated the seed-mean rule registered
  two hours earlier), and OpenTimestamps proofs in [`logs/registration/`](logs/registration/) give third-party timestamps from amendment 2 on
  (all 13 proofs carry Bitcoin block-header attestations; check one with `ots info <file>.ots`, from `pip install opentimestamps-client`)
  (the registrations before 2026-12-17 — the primaries and amendment 1 — are self-attested by the log and the git history;
  the local history was rewritten twice before the first push, as disclosed in the log):

  <details><summary><b>The 15 registrations, freezes and corrections in order</b>, from amendment 1 (29 Nov) to the one read of the test labels (18 Dec 10:53:01) (click to expand)</summary>

  | Registration (Israel time) | What it fixed |
  |---|---|
  | 2026-11-29 05:52:58 — amendment 1 | seed ensembles as the primary systems, the P3 model rule, the real-dev-shot Llama, the freeze |
  | 2026-12-17 10:59:00 — amendment 2 (protocol v2.1) | the AI panel replaces human labels; L, R, S, tuning, data v2 with six acceptance criteria; float32 scoring; the test lock; label-source sensitivity analyses |
  | 2026-12-17 11:53:03 — amendment 3 | data-v2 implementation and the pilot rule |
  | 2026-12-17 12:16:27 — amendment 4 | the panel prompts, frozen after the synthetic validation |
  | 2026-12-17 13:12:35 — real_dev panel labels frozen | before any threshold or choice used them |
  | 2026-12-17 13:23:50 — amendment 5 | experiment D (distillation), scope of R and of LoRA scoring |
  | 2026-12-17 15:44:31 — amendment 6 | data-v2 revision 1 (prompt `note_v5`) after the first pilot failed one criterion |
  | 2026-12-17 16:27:15 — amendment 6 corrected | the pilot-1 numbers now quoted from the committed post-audit acceptance file (the registration had quoted the provisional pre-audit check); decision unchanged |
  | 2026-12-17 16:27:37 — log correction | the 16:27:15 entry wrongly said "still before any pilot-2 note": 64 of the 96 pilot-2 notes existed (generation from 16:00:38), but no pilot-2 validation, audit or acceptance result |
  | 2026-12-17 17:09:42 — data-v2 decision (D43) | v2 rejected on its second pilot under the registered pilot rule (C5 failed); v1 enters the systems freeze |
  | 2026-12-17 20:26:21 — P3 model choice (dev only) | LoRA, by the registered rule (with-look-alikes arm real_dev PR-AUC 0.4285 vs BERT 0.4204; [`ablation_model_choice.json`](results/final/ablation_model_choice.json)) |
  | 2026-12-18 05:42:52 — final-variant choice (dev only) | BERT → T1 (label smoothing), LoRA → v1, by the amendment-2 rule ([`variant_choice.json`](results/final/variant_choice.json)) |
  | 2026-12-18 09:14:48 — systems freeze | 113 prediction folders, thresholds, checkpoints and adapters hashed ([`results/final_freeze_manifest.json`](results/final_freeze_manifest.json), created 09:14:38); no real_test panel packet or label existed |
  | 2026-12-18 10:52:36 — real_test panel labels frozen | 3,336 statements, labelled from packets built at 09:14:56 (after the freeze); [`logs/registration/test_panel_labels.sha256`](logs/registration/test_panel_labels.sha256) (+ OpenTimestamps) |
  | 2026-12-18 10:53:01 — the registered final analysis | the one authorised read of the real_test labels, with all its sensitivity analyses in the same run ([`logs/test_label_reads.jsonl`](logs/test_label_reads.jsonl)) |

  </details>

* **Test lock.** `evaluate`, `compare` and the final runner refuse any real_test metric except the midterm verification
  (silver labels, prediction files identical to [`results/midterm_test_manifest.json`](results/midterm_test_manifest.json))
  and the final analysis once the systems-freeze manifest and the frozen test panel labels exist
  ([`src/consulttrace/eval/test_lock.py`](src/consulttrace/eval/test_lock.py)); every allowed read is appended to
  [`logs/test_label_reads.jsonl`](logs/test_label_reads.jsonl), which holds exactly one read: the registered final
  analysis (2026-12-18 10:53:01).
* **Disclosed reuse of the test notes.** The 60 real_test notes were already scored against silver labels at the midterm
  (first use, closed at the git tag `midterm-v1`, which is in the team's local history before the first push, not in
  this repository: [`docs/publication_notes.md`](docs/publication_notes.md) §4); the final analysis is their second,
  disclosed use. The labelling conventions (guidelines v1.2, incl. rule A1) were written from the annotators' reports on
  all 80 notes, test notes included, and carried into the synthetic training labels (D22). No direct train–test record
  overlap exists (real notes are never trained on; synthetic splits are archetype-disjoint). Between the midterm and the final
  analysis no real_test label or prediction was read; the test-note text was used only by the automated near-duplicate checks of the
  data-v2 exemplar pool and the unlabelled pool (amendment 5). The results are confirmatory only for the three registered
  primaries.

## 6. Results, interpretation and improvement

### 6.1 Every system on the evaluation split

<!-- results:main_table:start -->
> **Registered final analysis** on the 60 real_test notes (3,336 statements, 130 CRITICAL by the `panel` labels); every threshold and choice was made on the 20 real_dev notes. Source: [`results/final/final_analysis.json`](results/final/final_analysis.json) (created 2026-12-18T10:53:23+02:00).

**Headline systems on real_test (60 notes)**, sorted by F2 (the primary metric):

| System | Role | F2 [95% CI] | Recall [95% CI] | Precision | False alarms / note | PR-AUC | F2 at synthetic-dev threshold | Seconds / note (real_dev) |
|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b zero-shot **(★ best F2)** | prompted LLM | **0.645** [0.546, 0.730] | 0.638 [0.533, 0.736] | 0.675 | 0.67 | — | — | 2.796 |
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 **(our best trained)** | trained on our synthetic notes (P1) | 0.576 [0.480, 0.662] | 0.708 [0.609, 0.802] | 0.331 | 3.10 | 0.528 | 0.463 | 4.088 |
| LoRA + real_dev notes (S), 2-fold cross-fit | + real_dev notes, cross-fitted (S) | 0.574 [0.455, 0.673] | 0.638 [0.517, 0.748] | 0.409 | 2.00 | 0.524 | 0.382 | — |
| Llama-3.3-70B zero-shot **(baseline)** | prompted LLM (P2) | 0.569 [0.456, 0.670] | 0.554 [0.436, 0.671] | 0.637 | 0.68 | — | — | 9.237 |
| BERT + Llama-labelled unlabelled real consults (D), seed ensemble | + Llama-labelled unlabelled real consults (D) | 0.552 [0.451, 0.639] | 0.669 [0.556, 0.786] | 0.325 | 3.02 | 0.427 | 0.515 | — |
| BERT + real_dev notes (S), 2-fold cross-fit | + real_dev notes, cross-fitted (S) | 0.546 [0.441, 0.635] | 0.708 [0.592, 0.816] | 0.285 | 3.85 | 0.453 | 0.503 | — |
| Llama-3.3-70B, 2 real_dev notes as worked examples | prompted LLM + 2 real_dev notes as worked examples | 0.534 [0.433, 0.627] | 0.646 [0.520, 0.769] | 0.316 | 3.03 | — | — | 12.437 |
| Bio_ClinicalBERT (v1), seed ensemble 13-15 | trained on our synthetic notes (P2) | 0.520 [0.424, 0.609] | 0.646 [0.534, 0.754] | 0.293 | 3.38 | 0.420 | 0.483 | 0.495 |
| BERT, final variant (= BERT, label smoothing) | final tuned variant | 0.508 [0.397, 0.605] | 0.600 [0.472, 0.728] | 0.315 | 2.83 | 0.422 | 0.489 | — |
| Qwen2.5-1.5B zero-shot yes/no (matched twin) | control: the same Qwen, untrained (P1) | 0.508 [0.419, 0.591] | 0.723 [0.623, 0.816] | 0.232 | 5.20 | 0.363 | 0.488 | 1.193 |
| LoRA + Llama-labelled unlabelled real consults (D), seed ensemble | + Llama-labelled unlabelled real consults (D) | 0.497 [0.370, 0.607] | 0.500 [0.362, 0.629] | 0.485 | 1.15 | 0.525 | 0.426 | — |

<details><summary><b>Every other system on real_test (60 notes)</b> (variants, ablations, single seeds; exploratory; 15 rows; click to expand)</summary>

| System | Role | F2 [95% CI] | Recall [95% CI] | Precision | False alarms / note | PR-AUC | F2 at synthetic-dev threshold | Seconds / note (real_dev) |
|---|---|---|---|---|---|---|---|---|
| LoRA-T1 (2 epochs), seed ensemble | tuning candidate | 0.511 [0.390, 0.614] | 0.523 [0.396, 0.640] | 0.466 | 1.30 | 0.488 | 0.388 | — |
| LoRA-T2 (3x oversampled in-hospital look-alikes), seed ensemble | tuning candidate | 0.576 [0.480, 0.665] | 0.769 [0.661, 0.866] | 0.287 | 4.13 | 0.481 | 0.374 | — |
| BERT-T2 (loss weight 3 on in-hospital look-alikes), seed ensemble | tuning candidate | 0.503 [0.396, 0.600] | 0.562 [0.444, 0.681] | 0.354 | 2.22 | 0.414 | 0.478 | — |
| LoRA, with look-alikes (matched arm), seed ensemble | look-alike ablation (P3) | 0.474 [0.363, 0.577] | 0.469 [0.357, 0.583] | 0.496 | 1.03 | 0.455 | 0.472 | — |
| LoRA, without look-alikes (matched arm), seed ensemble | look-alike ablation (P3) | 0.580 [0.485, 0.667] | 0.723 [0.603, 0.843] | 0.323 | 3.28 | 0.415 | 0.411 | — |
| BERT, with look-alikes (matched arm), seed ensemble | look-alike ablation (P3) | 0.483 [0.369, 0.583] | 0.531 [0.414, 0.643] | 0.354 | 2.10 | 0.419 | 0.472 | — |
| BERT, without look-alikes (matched arm), seed ensemble | look-alike ablation (P3) | 0.513 [0.412, 0.601] | 0.654 [0.543, 0.758] | 0.276 | 3.72 | 0.347 | 0.285 | — |
| BERT R1 (without the A1-relabelled positives) | relabelling ablation R | 0.520 [0.406, 0.626] | 0.569 [0.443, 0.694] | 0.387 | 1.95 | 0.418 | 0.518 | — |
| BERT R2 (without random positives) | relabelling ablation R | 0.513 [0.402, 0.612] | 0.592 [0.467, 0.715] | 0.333 | 2.57 | 0.416 | 0.509 | — |
| BERT v1, seed 13 | single seed | 0.488 [0.391, 0.571] | 0.638 [0.524, 0.752] | 0.251 | 4.13 | 0.422 | 0.493 | — |
| BERT v1, seed 14 | single seed | 0.499 [0.395, 0.591] | 0.615 [0.493, 0.730] | 0.285 | 3.35 | 0.396 | 0.498 | — |
| BERT v1, seed 15 | single seed | 0.569 [0.467, 0.655] | 0.692 [0.581, 0.793] | 0.332 | 3.02 | 0.395 | 0.480 | — |
| LoRA v1, seed 13 (float32 scores) | single seed | 0.639 [0.550, 0.713] | 0.815 [0.725, 0.897] | 0.343 | 3.38 | 0.494 | 0.423 | — |
| LoRA v1, seed 14 (float32 scores) | single seed | 0.564 [0.469, 0.652] | 0.762 [0.669, 0.845] | 0.277 | 4.30 | 0.474 | 0.440 | — |
| LoRA v1, seed 15 (float32 scores) | single seed | 0.542 [0.438, 0.635] | 0.654 [0.528, 0.777] | 0.322 | 2.98 | 0.484 | 0.411 | — |

</details>

60 notes, 3,336 statements, 130 CRITICAL by the `panel` labels. Trained scorers: one max-F2 threshold on the real_dev notes; seed ensembles = mean score of seeds 13–15; prompted LLMs: their answers (no threshold, no PR-AUC). [95% CI] = note-level bootstrap (2,000 resamples, seed 0). False alarms / note = statements wrongly flagged CRITICAL per note. PR-AUC = area under the precision–recall curve of the scores (threshold-free). ★ = highest F2 among the headline systems (the deck's rule); baseline = Llama-3.3-70B zero-shot (the registered off-the-shelf comparator). Thresholds: [`results/final/tables/thresholds.csv`](results/final/tables/thresholds.csv); every metric of every system: [`results/final/tables/systems.csv`](results/final/tables/systems.csv). Seconds / note: [`results/final/latency.json`](results/final/latency.json) (real_dev notes, local hardware).

Not repeated (same prediction files as a row above): LoRA, final variant (= LoRA-Qwen) = Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15; BERT-T1 (label smoothing 0.1), seed ensemble = BERT, final variant (= BERT, label smoothing); LoRA R0 (full training set = v1 adapters, float32 scores) = Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15; BERT R0 (full training set = v1 seeds) = Bio_ClinicalBERT (v1), seed ensemble 13-15.

Not available in this analysis — registered but not run (no prediction folders): LoRA R1, LoRA R2.
<!-- results:main_table:end -->

![Main results on the 60 real_test notes: F2, recall and precision with 95% intervals for every headline system; the best system, our best trained system and the baseline are marked](visuals/result_figures/fig_main_results.png)

*Figure 6.1a — every headline system on the 60 real_test notes (130 CRITICAL statements, AI-panel labels): F2 (the
primary metric), recall and precision with 95% note-level bootstrap intervals; dashed line = the baseline (Llama-3.3-70B
zero-shot). Trained systems use the threshold chosen on the real_dev notes; prompted LLMs their answers.*

![Seed variation: F2 of each of the three seeds and of the registered seed ensemble, for LoRA-Qwen and BERT](visuals/result_figures/fig_seed_variation.png)

*Figure 6.1b — variation across training seeds on real_test: single-seed F2 spans about 0.1 for both trained models (LoRA
0.542–0.639, BERT 0.488–0.569), as large as most differences between systems; the registered systems are the seed
ensembles (bars).*

**Floors on the same labels (context, not part of the registered analysis).** The registered final analysis has no
trivial baseline, and no extra read of the test labels was spent on one: the floors below reuse numbers that already
exist. *Test notes, silver labels:* at the midterm, a rule that flags every statement of the plan sections reached F2
0.516 (recall 0.817, 5.93 false alarms per note) and TF-IDF + logistic regression 0.483 (threshold on real_dev), while
predicting the majority class scores 0 ([`results/metrics/summary.csv`](results/metrics/summary.csv), split
`real_test`); the registered sensitivity analysis scored the final systems on the same silver labels: Llama-70B 0.611,
LoRA-Qwen 0.589, the untrained twin 0.508 and BERT 0.495 ([`final_analysis.json`](results/final/final_analysis.json),
`sensitivity.label_sets.silver.thresholds_fixed`). LoRA-Qwen and Llama-70B exceed the rule's point estimate by 0.07–0.10,
below the ≈ 0.1 difference these 60 notes can detect; BERT, the P2 system, and the untrained twin are at the rule's level
(at the midterm, single seed: BERT − rule ΔF2 −0.055 [−0.147, +0.040], 95%,
[`comparisons_real_test.json`](results/metrics/comparisons_real_test.json)). *Real_dev notes, AI-panel labels (thresholds in-sample):* the rule 0.458 and TF-IDF
+ logistic regression 0.596 (its threshold set on these notes with the silver labels), against LoRA-Qwen 0.628, BERT 0.640
and the twin 0.442 ([`notebooks/02_baseline.ipynb`](notebooks/02_baseline.ipynb) shows the floors with synthetic-dev
thresholds). At about 4% prevalence F2 separates systems poorly; false alarms per note carry much of the practical
difference.

### 6.2 The registered primary comparisons

<!-- results:primaries:start -->
> **Registered final analysis** on the 60 real_test notes (3,336 statements, 130 CRITICAL by the `panel` labels); every threshold and choice was made on the 20 real_dev notes. Source: [`results/final/final_analysis.json`](results/final/final_analysis.json) (created 2026-12-18T10:53:23+02:00).

**Registered primary comparisons** on real_test (60 notes): A − B, note-level paired bootstrap, 98.33% intervals (Bonferroni over 3 primaries); decided on F2: 'better' only when the interval excludes 0.

| | Question | A − B | F2 A | F2 B | ΔF2 [98.33% CI] | Δrecall [98.33% CI] | Δprecision [98.33% CI] | Decision |
|---|---|---|---|---|---|---|---|---|
| P1 | Does training on our synthetic notes help the same small model? | Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 − Qwen2.5-1.5B zero-shot yes/no (matched twin) | 0.576 | 0.508 | +0.069 [-0.015, +0.161] | -0.015 [-0.126, +0.104] | +0.099 [+0.041, +0.174] | **no significant difference detected** |
| P2 | Does a small trained model beat an off-the-shelf 70B LLM? | Bio_ClinicalBERT (v1), seed ensemble 13-15 − Llama-3.3-70B zero-shot | 0.520 | 0.569 | -0.048 [-0.168, +0.065] | +0.092 [-0.047, +0.235] | -0.344 [-0.460, -0.235] | **no significant difference detected** |
| P3 | Do look-alikes in the training data help (size- and prior-matched arms)? | LoRA, with look-alikes (matched arm), seed ensemble − LoRA, without look-alikes (matched arm), seed ensemble | 0.474 | 0.580 | -0.105 [-0.205, -0.017] | -0.254 [-0.375, -0.144] | +0.173 [+0.078, +0.277] | **without look-alikes better** |

Reported next to the primaries (95%, never the decision):

* P1: synthetic-dev thresholds ΔF2 -0.025 [-0.128, +0.079]; ΔPR-AUC +0.165 [+0.059, +0.266] (0.528 vs 0.363)
* P2: synthetic-dev thresholds ΔF2 -0.086 [-0.179, +0.005]; ΔPR-AUC — (a prompted LLM has no scores)
* P3: synthetic-dev thresholds ΔF2 +0.062 [-0.008, +0.128]; ΔPR-AUC +0.041 [-0.029, +0.112] (0.455 vs 0.415)

P3 model choice (registered rule: the trained model whose with-look-alikes arm ensemble has the higher real_dev PR-AUC (reference labels; out-of-fold when cross-fitted); tie: lora; labels `panel_dev`): lora: with-arm PR-AUC 0.429; bert: with-arm PR-AUC 0.420 → **lora**.

**Sensitivity analyses of the primaries** (registered; by the registration they cannot overturn a primary decision — what changes under each is shown). Cells: Δ = A − B of the metric, 98.33% interval → decision at that level; 95% intervals in [`results/final/tables/sensitivity.csv`](results/final/tables/sensitivity.csv).

| Analysis | Metric | n statements (CRITICAL) | P1 | P2 | P3 |
|---|---|---|---|---|---|
| silver labels, thresholds re-chosen | f2 | 3,336 (115) | +0.085 [+0.005, +0.175] → A better | -0.116 [-0.230, -0.020] → B better | -0.075 [-0.168, +0.015] → no significant difference detected |
| silver labels, main thresholds kept | f2 | 3,336 (115) | +0.081 [-0.005, +0.170] → no significant difference detected | -0.116 [-0.230, -0.020] → B better | -0.075 [-0.168, +0.015] → no significant difference detected |
| panel round-0 majority (no deliberation), thresholds re-chosen | f2 | 3,336 (129) | +0.067 [-0.014, +0.159] → no significant difference detected | -0.062 [-0.174, +0.045] → no significant difference detected | -0.108 [-0.207, -0.019] → B better |
| panel round-0 majority, main thresholds kept | f2 | 3,336 (129) | +0.063 [-0.017, +0.159] → no significant difference detected | -0.062 [-0.174, +0.045] → no significant difference detected | -0.108 [-0.207, -0.019] → B better |
| only statements with a unanimous round-0 panel vote | f2 | 3,187 (120) | +0.056 [-0.027, +0.145] → no significant difference detected | -0.083 [-0.190, +0.012] → no significant difference detected | -0.101 [-0.204, -0.007] → B better |
| D25: without labels decided by rule A1 | f2 | 3,317 (115) | +0.092 [+0.023, +0.167] → A better | -0.093 [-0.212, +0.029] → no significant difference detected | -0.082 [-0.185, +0.015] → no significant difference detected |
| D25: positives both blind annotators called CRITICAL | recall | 92 (92) | +0.011 [-0.103, +0.139] → no significant difference detected | +0.011 [-0.135, +0.159] → no significant difference detected | -0.261 [-0.391, -0.144] → B better |
| D25: positives decided by adjudication | recall | 38 (38) | -0.079 [-0.293, +0.140] → no significant difference detected | +0.289 [+0.094, +0.518] → A better | -0.237 [-0.483, -0.024] → B better |
| D25: notes screened 'yes' only | f2 | 2,325 (90) | +0.045 [-0.049, +0.138] → no significant difference detected | -0.075 [-0.222, +0.058] → no significant difference detected | -0.058 [-0.170, +0.044] → no significant difference detected |
| D25: without silver-uncertain statements | f2 | 3,319 (115) | +0.069 [-0.013, +0.160] → no significant difference detected | -0.058 [-0.179, +0.062] → no significant difference detected | -0.072 [-0.174, +0.018] → no significant difference detected |

Same decision as the registered primary (F2-based analyses): P1 6 of 8; P2 6 of 8; P3 3 of 8.
<!-- results:primaries:end -->

![The three registered comparisons: differences A − B in F2, recall and precision with 98.33% intervals](visuals/result_figures/fig_primary_forest.png)

*Figure 6.2 — the registered primary comparisons on real_test: A − B with 98.33% note-level paired-bootstrap intervals
(Bonferroni over three primaries); decided on F2 (left). Grey = no significant difference detected (not equivalence), red
= B better, teal = A better.*

### 6.3 Secondary comparisons, final variants and label agreement

In short (exploratory, 95%, uncorrected): no improvement cycle raised test F2 significantly — adding the 20 real dev notes
(S), distillation from Llama labels (D), the tuned variants and two worked examples for Llama were all non-significant,
except that LoRA-D was borderline worse; gpt-oss-120b was significantly above BERT. The final variants were chosen on
real_dev (BERT: label smoothing; LoRA: v1). The AI-panel labels agree with the silver labels at κ 0.959 (real_dev) and
0.920 (real_test), binary.

<details><summary><b>Secondary comparisons (exploratory, 95%), final variants and label agreement — tables</b> (click to expand)</summary>

<!-- results:secondary:start -->
> **Registered final analysis** on the 60 real_test notes (3,336 statements, 130 CRITICAL by the `panel` labels); every threshold and choice was made on the 20 real_dev notes. Source: [`results/final/final_analysis.json`](results/final/final_analysis.json) (created 2026-12-18T10:53:23+02:00).

**Secondary comparisons** on real_test (60 notes) (95% note-level paired bootstrap; exploratory: no multiplicity correction, never a registered decision):

| A − B | F2 A | F2 B | ΔF2 [95% CI] | Δrecall [95% CI] | ΔPR-AUC [95% CI] | Direction |
|---|---|---|---|---|---|---|
| LoRA, final variant (= LoRA-Qwen) − Llama-3.3-70B zero-shot | 0.576 | 0.569 | +0.008 [-0.092, +0.108] | +0.154 [+0.048, +0.266] | — | no significant difference detected |
| BERT, final variant (= BERT, label smoothing) − Bio_ClinicalBERT (v1), seed ensemble 13-15 | 0.508 | 0.520 | -0.013 [-0.056, +0.027] | -0.046 [-0.096, +0.000] | +0.002 [-0.031, +0.030] | no significant difference detected |
| BERT, final variant (= BERT, label smoothing) − Llama-3.3-70B zero-shot | 0.508 | 0.569 | -0.061 [-0.160, +0.034] | +0.046 [-0.077, +0.173] | — | no significant difference detected |
| Bio_ClinicalBERT (v1), seed ensemble 13-15 − gpt-oss-120b zero-shot | 0.520 | 0.645 | -0.125 [-0.208, -0.039] | +0.008 [-0.080, +0.101] | — | gpt-oss-120b better |
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 − gpt-oss-120b zero-shot | 0.576 | 0.645 | -0.069 [-0.158, +0.022] | +0.069 [-0.017, +0.161] | — | no significant difference detected |
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 − Llama-3.3-70B zero-shot | 0.576 | 0.569 | +0.008 [-0.092, +0.108] | +0.154 [+0.048, +0.266] | — | no significant difference detected |
| Llama-3.3-70B, 2 real_dev notes as worked examples − Llama-3.3-70B zero-shot | 0.534 | 0.569 | -0.034 [-0.122, +0.055] | +0.092 [-0.016, +0.212] | — | no significant difference detected |
| Bio_ClinicalBERT (v1), seed ensemble 13-15 − Llama-3.3-70B, 2 real_dev notes as worked examples | 0.520 | 0.534 | -0.014 [-0.102, +0.075] | +0.000 [-0.118, +0.115] | — | no significant difference detected |
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 − Llama-3.3-70B, 2 real_dev notes as worked examples | 0.576 | 0.534 | +0.042 [-0.035, +0.125] | +0.062 [-0.043, +0.164] | — | no significant difference detected |
| BERT + real_dev notes (S), 2-fold cross-fit − Bio_ClinicalBERT (v1), seed ensemble 13-15 | 0.546 | 0.520 | +0.025 [-0.019, +0.079] | +0.062 [+0.000, +0.138] | +0.033 [-0.007, +0.078] | no significant difference detected |
| LoRA + real_dev notes (S), 2-fold cross-fit − Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 | 0.574 | 0.576 | -0.002 [-0.066, +0.059] | -0.069 [-0.150, +0.008] | -0.003 [-0.061, +0.053] | no significant difference detected |
| BERT + real_dev notes (S), 2-fold cross-fit − Llama-3.3-70B zero-shot | 0.546 | 0.569 | -0.023 [-0.132, +0.078] | +0.154 [+0.027, +0.284] | — | no significant difference detected |
| LoRA + real_dev notes (S), 2-fold cross-fit − Llama-3.3-70B zero-shot | 0.574 | 0.569 | +0.005 [-0.087, +0.091] | +0.085 [-0.016, +0.179] | — | no significant difference detected |
| BERT R1 (without the A1-relabelled positives) − BERT R2 (without random positives) | 0.520 | 0.513 | +0.008 [-0.032, +0.050] | -0.023 [-0.074, +0.029] | +0.003 [-0.034, +0.048] | no significant difference detected |
| BERT R1 (without the A1-relabelled positives) − BERT R0 (full training set = v1 seeds) | 0.520 | 0.520 | -0.000 [-0.054, +0.052] | -0.077 [-0.142, -0.015] | -0.002 [-0.047, +0.052] | no significant difference detected |
| BERT + Llama-labelled unlabelled real consults (D), seed ensemble − Bio_ClinicalBERT (v1), seed ensemble 13-15 | 0.552 | 0.520 | +0.032 [-0.012, +0.076] | +0.023 [-0.035, +0.085] | +0.007 [-0.051, +0.067] | no significant difference detected |
| BERT + Llama-labelled unlabelled real consults (D), seed ensemble − Llama-3.3-70B zero-shot | 0.552 | 0.569 | -0.017 [-0.114, +0.074] | +0.115 [+0.007, +0.227] | — | no significant difference detected |
| BERT + Llama-labelled unlabelled real consults (D), seed ensemble − BERT + real_dev notes (S), 2-fold cross-fit | 0.552 | 0.546 | +0.006 [-0.042, +0.057] | -0.038 [-0.109, +0.034] | -0.026 [-0.071, +0.023] | no significant difference detected |
| LoRA + Llama-labelled unlabelled real consults (D), seed ensemble − Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 | 0.497 | 0.576 | -0.079 [-0.165, -0.000] | -0.208 [-0.293, -0.126] | -0.002 [-0.058, +0.055] | LoRA-Qwen better |
| LoRA + Llama-labelled unlabelled real consults (D), seed ensemble − Llama-3.3-70B zero-shot | 0.497 | 0.569 | -0.072 [-0.171, +0.024] | -0.054 [-0.170, +0.060] | — | no significant difference detected |

Not available in this analysis — the same system on both sides (the v1 version is the final variant): final LoRA − LoRA-Qwen; registered but not run (no prediction folders): LoRA R1 − LoRA R2, LoRA R1 − LoRA R0.

**Final variant per trained model** (registered tuning rule: the candidate seed ensemble with the highest real_dev PR-AUC; ties: the earlier, simpler candidate):

| Final variant | Candidates: real_dev PR-AUC of the seed ensemble | Chosen |
|---|---|---|
| BERT, final variant | v1 0.430; label smoothing 0.444; weighted in-hospital look-alikes 0.426 | label smoothing (bert_T1) |
| LoRA, final variant | v1 0.543; two epochs 0.499; 3× in-hospital look-alikes 0.470 | v1 (lora) |

**Reference labels vs the midterm silver labels** (the registered 'human–silver agreement' secondary, now AI panel vs silver):

| Split | Statements | Binary agreement | κ binary | Six-way agreement | κ six-way | CRITICAL reference / silver |
|---|---|---|---|---|---|---|
| real_dev | 1,256 | 0.998 | 0.959 | 0.977 | 0.955 | 39 / 36 |
| real_test | 3,336 | 0.994 | 0.920 | 0.975 | 0.955 | 130 / 115 |
<!-- results:secondary:end -->

</details>

### 6.4 Per-class analysis: false alarms and misses

In short (exploratory): in-hospital plans are the largest source of false alarms of every system and restrictions the
hardest action item (Figures 6.4a–c below; the tables give every count). The counts compare systems at their own
operating points, which flag different numbers of statements; at the same number of flags (real_dev, [`posthoc_dev_checks.md`](results/final/posthoc_dev_checks.md)) training
ranks in-hospital orders higher, not lower, than the untrained model does.

<details><summary><b>False alarms by reference type and recall by action-item subtype — tables</b> (click to expand)</summary>

<!-- results:error_profile:start -->
> **Registered final analysis** on the 60 real_test notes (3,336 statements, 130 CRITICAL by the `panel` labels); every threshold and choice was made on the 20 real_dev notes. Source: [`results/final/final_analysis.json`](results/final/final_analysis.json) (created 2026-12-18T10:53:23+02:00).

**False alarms by the reference type of the flagged statement** (real_test (60 notes); cell = false alarms / statements of that type):

| System | All false alarms | In-hospital plan (INPATIENT_PLAN) | Other (OTHER) | History (HISTORY) | Done in hospital (DONE_INPATIENT) | Ruled out (RULED_OUT) | Misses |
|---|---|---|---|---|---|---|---|
| gpt-oss-120b zero-shot | 40 | 29 / 172 | 4 / 2,070 | 5 / 768 | 2 / 158 | 0 / 38 | 47 of 130 |
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 | 186 | 94 / 172 | 36 / 2,070 | 42 / 768 | 13 / 158 | 1 / 38 | 38 of 130 |
| LoRA + real_dev notes (S), 2-fold cross-fit | 120 | 64 / 172 | 12 / 2,070 | 32 / 768 | 12 / 158 | 0 / 38 | 47 of 130 |
| Llama-3.3-70B zero-shot | 41 | 32 / 172 | 3 / 2,070 | 4 / 768 | 2 / 158 | 0 / 38 | 58 of 130 |
| BERT + Llama-labelled unlabelled real consults (D), seed ensemble | 181 | 101 / 172 | 23 / 2,070 | 35 / 768 | 21 / 158 | 1 / 38 | 43 of 130 |
| BERT + real_dev notes (S), 2-fold cross-fit | 231 | 91 / 172 | 42 / 2,070 | 65 / 768 | 33 / 158 | 0 / 38 | 38 of 130 |
| Llama-3.3-70B, 2 real_dev notes as worked examples | 182 | 114 / 172 | 37 / 2,070 | 7 / 768 | 23 / 158 | 1 / 38 | 46 of 130 |
| Bio_ClinicalBERT (v1), seed ensemble 13-15 | 203 | 93 / 172 | 47 / 2,070 | 48 / 768 | 15 / 158 | 0 / 38 | 46 of 130 |
| BERT, final variant (= BERT, label smoothing) | 170 | 98 / 172 | 30 / 2,070 | 25 / 768 | 15 / 158 | 2 / 38 | 52 of 130 |
| Qwen2.5-1.5B zero-shot yes/no (matched twin) | 312 | 100 / 172 | 76 / 2,070 | 85 / 768 | 48 / 158 | 3 / 38 | 36 of 130 |
| LoRA + Llama-labelled unlabelled real consults (D), seed ensemble | 69 | 54 / 172 | 8 / 2,070 | 5 / 768 | 2 / 158 | 0 / 38 | 65 of 130 |

In-hospital plans are 172 of the 3,336 statements.

**Recall by CRITICAL subtype** (real_test (60 notes); cell = found / reference CRITICAL statements of that subtype) and complete capture (notes in which every CRITICAL statement is flagged):

| System | new drug | drug change | follow-up test | follow-up visit | monitoring | restriction | Complete capture |
|---|---|---|---|---|---|---|---|
| gpt-oss-120b zero-shot | 36 / 56 | 14 / 17 | 11 / 18 | 16 / 23 | 1 / 1 | 5 / 15 | 14 / 42 notes |
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 | 39 / 56 | 12 / 17 | 14 / 18 | 17 / 23 | 1 / 1 | 9 / 15 | 19 / 42 notes |
| LoRA + real_dev notes (S), 2-fold cross-fit | 37 / 56 | 13 / 17 | 12 / 18 | 16 / 23 | 1 / 1 | 4 / 15 | 16 / 42 notes |
| Llama-3.3-70B zero-shot | 30 / 56 | 8 / 17 | 12 / 18 | 17 / 23 | 1 / 1 | 4 / 15 | 13 / 42 notes |
| BERT + Llama-labelled unlabelled real consults (D), seed ensemble | 38 / 56 | 13 / 17 | 13 / 18 | 18 / 23 | 0 / 1 | 5 / 15 | 20 / 42 notes |
| BERT + real_dev notes (S), 2-fold cross-fit | 42 / 56 | 15 / 17 | 13 / 18 | 14 / 23 | 1 / 1 | 7 / 15 | 22 / 42 notes |
| Llama-3.3-70B, 2 real_dev notes as worked examples | 39 / 56 | 14 / 17 | 14 / 18 | 14 / 23 | 1 / 1 | 2 / 15 | 18 / 42 notes |
| Bio_ClinicalBERT (v1), seed ensemble 13-15 | 35 / 56 | 14 / 17 | 13 / 18 | 14 / 23 | 1 / 1 | 7 / 15 | 18 / 42 notes |
| BERT, final variant (= BERT, label smoothing) | 33 / 56 | 13 / 17 | 11 / 18 | 14 / 23 | 1 / 1 | 6 / 15 | 17 / 42 notes |
| Qwen2.5-1.5B zero-shot yes/no (matched twin) | 46 / 56 | 15 / 17 | 10 / 18 | 15 / 23 | 1 / 1 | 7 / 15 | 20 / 42 notes |
| LoRA + Llama-labelled unlabelled real consults (D), seed ensemble | 23 / 56 | 11 / 17 | 9 / 18 | 16 / 23 | 1 / 1 | 5 / 15 | 10 / 42 notes |

Per-type rates with 95% intervals: [`results/final/tables/fp_by_type.csv`](results/final/tables/fp_by_type.csv), [`results/final/tables/recall_by_subtype.csv`](results/final/tables/recall_by_subtype.csv); confusion matrices: [`results/final/tables/confusion.csv`](results/final/tables/confusion.csv).
<!-- results:error_profile:end -->

</details>

![False alarms on real_test by the reference type of the wrongly flagged statement, per system](visuals/result_figures/fig_fp_by_type.png)

*Figure 6.4a — false alarms on the 60 real_test notes split by the reference type of the statement wrongly flagged
CRITICAL. In-hospital plans (blue; 172 of 3,336 statements) are the largest share for every system. Bars compare systems
at their own operating points (the untrained Qwen flags 406 statements, LoRA-Qwen 278), so the drop in the other types
from the untrained Qwen to LoRA-Qwen is partly the number of flags (§6.9).*

![Confusion of the best system (gpt-oss-120b): reference type × flagged CRITICAL / not](visuals/result_figures/fig_confusion_best.png)

*Figure 6.4b — reference type (rows) × decision (columns) for the best system on real_test, the prompted gpt-oss-120b:
even the best system misses 36% of the action items and flags 17% of the in-hospital plans.*

![Recall by CRITICAL subtype on real_test, per system](visuals/result_figures/fig_recall_by_subtype.png)

*Figure 6.4c — recall by action-item subtype on real_test; restrictions (15 statements) are the hardest subtype for
every system.*

### 6.5 Latency and cost

Every model runs locally (no API cost); the benchmark times each final system on the real_dev notes, one note at a time
([`src/consulttrace/eval/latency.py`](src/consulttrace/eval/latency.py)).

<!-- results:latency:start -->
*Generated from [`results/final/latency.json`](results/final/latency.json) (created 2026-12-18T09:14:00+02:00).* Hardware: Apple M5 Max, 40-core GPU, 128 GiB unified memory, macOS 27.2.1. Cost: local hardware, $0 API. Protocol: 20 real_dev notes (1,256 statements), 1 untimed warm-up note, every other note timed on its own; model load and one-off setup reported separately; shared GPU.

| System | What | Device, precision | Seconds / note | Statements / s | Peak memory (GiB) | Weights on disk (GiB) | Load (s) |
|---|---|---|---|---|---|---|---|
| BERT (1 seed) | Bio_ClinicalBERT fine-tuned on synthetic notes, seed 13 | mps, float32 | 0.181 | 353.8 | 2.01 | 0.40 | 3.0 |
| BERT (3 seeds) | Bio_ClinicalBERT seed ensemble 13-15 (registered final system) | mps, float32 | 0.495 | 129.1 | 2.23 | 1.21 | 3.2 |
| LoRA-Qwen (1 seed) | Qwen2.5-1.5B + LoRA, yes/no score, seed 13 | mps (MLX), float32 scoring, batch 16 | 1.339 | 47.7 | 7.48 | 2.90 | 2.8 |
| LoRA-Qwen (3 seeds) | Qwen2.5-1.5B + LoRA seed ensemble 13-15 (registered final system) | mps (MLX), float32 scoring, batch 16 | 4.088 | 15.6 | 19.02 | 2.93 | 3.7 |
| untrained Qwen | the same Qwen2.5-1.5B yes/no score without training (matched zero-shot twin) | mps (MLX), float32 scoring, batch 16 | 1.193 | 53.5 | 7.40 | 2.88 | 2.8 |
| Llama-70B | Llama-3.3-70B prompted zero-shot | mps (MLX), as stored (4-bit / MXFP4 quantised weights) | 9.237 | 6.9 | 38.90 | 36.96 | 6.1 |
| gpt-oss-120b | gpt-oss-120b prompted zero-shot (reasoning effort low) | mps (MLX), as stored (4-bit / MXFP4 quantised weights) | 2.796 | 22.9 | 59.95 | 59.03 | 9.9 |
| Llama-70B, 2 real examples | Llama-3.3-70B with two real_dev notes as worked examples | mps (MLX), as stored (4-bit / MXFP4 quantised weights) | 12.437 | 5.1 | 42.63 | 36.96 | 6.8 |
<!-- results:latency:end -->

![F2 on real_test against seconds per note (log scale); marker area ~ peak memory](visuals/result_figures/fig_latency_vs_f2.png)

*Figure 6.5 — quality against speed: F2 on the 60 real_test notes vs seconds per note on the local GPU (log scale);
marker area ∝ peak memory. BERT is 18.7× faster than Llama-70B (0.50 vs 9.24 s per note) with 1/17 of its peak memory
(2.2 vs 38.9 GiB); gpt-oss-120b has the highest F2 and is faster than Llama-70B.*

### 6.6 Stage 2: omission detection (exploratory)

Given a note's critical recommendations and a discharge letter, flag each recommendation the letter omits. Detectors: a
lexical matcher (token-set ratio), an embedding matcher (all-mpnet-base-v2 cosine) and an LLM judge
(Mistral-Small-3.2-24B), each with the gold recommendations ("oracle") and end to end with Stage 1's predicted list.
Thresholds come from the dev-split letters ([`src/consulttrace/stage2/`](src/consulttrace/stage2/)).

In short (exploratory, synthetic letters only): with the gold recommendation list, the LLM judge finds 92% of the omitted
recommendations with almost no false alarm (0.00 per letter); end to end, Stage 1's false positives become false alarms
(LLM judge: 0.16–0.32 per letter). It says little about real discharge letters.

<details><summary><b>Stage 2 results in full — tables</b> (click to expand)</summary>

<!-- results:stage2:start -->
*Exploratory (synthetic letters only, labels by construction). Copied from [`results/stage2/stage2_summary.md`](results/stage2/stage2_summary.md), written by `PYTHONPATH=src .venv/bin/python -m consulttrace.stage2.run` from [`results/stage2/stage2_results.json`](results/stage2/stage2_results.json) (created 2026-12-17T17:59:21); nothing recomputed.*

Data: 500 letters written for 250 synthetic notes (a complete and an omission letter per note); 359 letters of 216 notes pass the deterministic number/entity check (202 complete, 157 with omissions): 1,186 (letter, recommendation) pairs, 214 of them OMITTED.

* **Lexical (token-set ratio)** with the gold recommendations: omission recall 0.88 [0.82, 0.94], precision 0.94, 0.03 [0.01, 0.07] false alarms per letter. End-to-end: BERT recall 0.88, 0.32 false alarms per letter; Qwen-LoRA recall 0.83, 0.17 false alarms per letter.
* **Embedding (mpnet cosine)** with the gold recommendations: omission recall 0.79 [0.71, 0.86], precision 0.76, 0.14 [0.09, 0.20] false alarms per letter. End-to-end: BERT recall 0.78, 0.42 false alarms per letter; Qwen-LoRA recall 0.74, 0.27 false alarms per letter.
* **LLM judge (Mistral-Small-3.2-24B)** with the gold recommendations: omission recall 0.92 [0.86, 0.96], precision 0.99, 0.00 [0.00, 0.02] false alarms per letter. End-to-end: BERT recall 0.92, 0.32 false alarms per letter; Qwen-LoRA recall 0.86, 0.16 false alarms per letter.
* Lexical minus embedding matcher (oracle): Δ recall +0.09 [+0.02, +0.17] (paired, exploratory). The kept letters passed a lexical check, which favours lexical matching (Stage 2 summary section 6).
* End-to-end cost (lexical matcher, vs gold recommendations): Stage 1 predicts most omitted items CRITICAL on these synthetic notes (coverage BERT 0.99, Qwen-LoRA 0.94), so little recall is lost, but its false-positive statements become false alarms — BERT: Δ recall +0.00 [+0.00, +0.00], Δ false alarms per letter +0.29 [+0.19, +0.40]; Qwen-LoRA: Δ recall -0.05 [-0.09, -0.02], Δ false alarms per letter +0.13 [+0.07, +0.20].
* All of this is on synthetic, LLM-written letters with labels by construction; it says little about real discharge letters (Stage 2 summary section 9).

Results on the test-split notes, never trained on by Stage 1 (thresholds from the dev-split letters; threshold-free rankings, splits and paired differences: the summary file):

| Detector | Recommendations | Letters | OMITTED pairs | Recall [95% CI] | Precision [95% CI] | F1 | F2 [95% CI] | False alarms / letter [95% CI] | False alarms / complete letter | False alarms on PRESERVED items / on Stage-1 false positives | Stage-1 coverage of OMITTED |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Lexical (token-set ratio) | Oracle (gold recommendations) | 204 | 118 | 0.88 [0.82, 0.94] | 0.94 [0.88, 0.98] | 0.91 | 0.89 [0.84, 0.94] | 0.03 [0.01, 0.07] | 0.03 | 7 / — | — |
| Lexical (token-set ratio) | End-to-end, Bio_ClinicalBERT | 204 | 118 | 0.88 [0.82, 0.94] | 0.61 [0.53, 0.71] | 0.72 | 0.81 [0.76, 0.86] | 0.32 [0.22, 0.44] | 0.33 | 7 / 59 | 0.99 |
| Lexical (token-set ratio) | End-to-end, Qwen2.5-1.5B + LoRA | 204 | 118 | 0.83 [0.76, 0.90] | 0.74 [0.66, 0.82] | 0.78 | 0.81 [0.75, 0.87] | 0.17 [0.10, 0.24] | 0.16 | 7 / 27 | 0.94 |
| Embedding (mpnet cosine) | Oracle (gold recommendations) | 204 | 118 | 0.79 [0.71, 0.86] | 0.76 [0.68, 0.84] | 0.78 | 0.78 [0.71, 0.84] | 0.14 [0.09, 0.20] | 0.16 | 29 / — | — |
| Embedding (mpnet cosine) | End-to-end, Bio_ClinicalBERT | 204 | 118 | 0.78 [0.70, 0.85] | 0.52 [0.44, 0.60] | 0.62 | 0.71 [0.64, 0.77] | 0.42 [0.31, 0.55] | 0.45 | 29 / 57 | 0.99 |
| Embedding (mpnet cosine) | End-to-end, Qwen2.5-1.5B + LoRA | 204 | 118 | 0.74 [0.65, 0.82] | 0.61 [0.53, 0.70] | 0.67 | 0.71 [0.63, 0.78] | 0.27 [0.19, 0.35] | 0.28 | 27 / 28 | 0.94 |
| LLM judge (Mistral-Small-3.2-24B) | Oracle (gold recommendations) | 204 | 118 | 0.92 [0.86, 0.96] | 0.99 [0.97, 1.00] | 0.95 | 0.93 [0.88, 0.97] | 0.00 [0.00, 0.02] | 0.01 | 1 / — | — |
| LLM judge (Mistral-Small-3.2-24B) | End-to-end, Bio_ClinicalBERT | 204 | 118 | 0.92 [0.86, 0.96] | 0.62 [0.55, 0.70] | 0.74 | 0.84 [0.78, 0.88] | 0.32 [0.23, 0.43] | 0.34 | 1 / 65 | 0.99 |
| LLM judge (Mistral-Small-3.2-24B) | End-to-end, Qwen2.5-1.5B + LoRA | 204 | 118 | 0.86 [0.80, 0.92] | 0.76 [0.68, 0.84] | 0.81 | 0.84 [0.78, 0.89] | 0.16 [0.10, 0.23] | 0.16 | 0 / 33 | 0.94 |
<!-- results:stage2:end -->

</details>

![Stage 2: omission recall and false alarms per letter, per detector and recommendation list](visuals/result_figures/fig_stage2.png)

*Stage 2 on the synthetic test-split letters. Figure: `python -m consulttrace.report.final_figures`.*

### 6.7 Result files, predictions, logs and figures

| What | Where |
|---|---|
| The registered final analysis (every system, comparison and sensitivity analysis) | [`results/final/final_analysis.json`](results/final/final_analysis.json), [`summary.md`](results/final/summary.md), [`tables/`](results/final/tables/) (`systems`, `primary`, `secondary`, `sensitivity`, `thresholds`, `fp_by_type`, `recall_by_subtype`, `confusion`, `label_agreement`); written by `python -m consulttrace.eval.final_analysis` (run once, 2026-12-18 10:53, after the systems freeze and the test-label freeze; the read is logged in [`logs/test_label_reads.jsonl`](logs/test_label_reads.jsonl)) |
| Its dev dry run (same schema, real_dev, in-sample; before the freeze) | [`results/final/dev_dry_run/`](results/final/dev_dry_run/): [`final_analysis.json`](results/final/dev_dry_run/final_analysis.json), [`summary.md`](results/final/dev_dry_run/summary.md), [`tables/`](results/final/dev_dry_run/tables/) |
| Per-statement scores and decisions of every system | `results/predictions/<system>/<split>.jsonl` (+ `config.json` with the thresholds); `@realdev` folders hold the same scores with the real-dev threshold |
| Training and scoring logs | [`results/experiment_logs/`](results/experiment_logs/) (incl. the batch-invariance checks `invariance_{bf16,fp32}.json`) |
| AI panel | [`data/real/panel/dev/final/`](data/real/panel/dev/final/) and [`data/real/panel/test/final/`](data/real/panel/test/final/) (labels, votes of every round, statistics, manifest; text-free), [`data/synthetic/panel_validation/final/`](data/synthetic/panel_validation/final/), [`results/final/showcase/panel_deliberation_showcase.json`](results/final/showcase/panel_deliberation_showcase.json) |
| Data-v2 acceptance | [`data/synthetic/v2_pilot1/acceptance_pilot.md`](data/synthetic/v2_pilot1/acceptance_pilot.md), [`data/synthetic/v2/acceptance.md`](data/synthetic/v2/acceptance.md) |
| Stage 2 | [`results/stage2/stage2_summary.md`](results/stage2/stage2_summary.md), [`stage2_results.json`](results/stage2/stage2_results.json), per-unit decisions |
| Midterm metrics (silver labels) | [`results/metrics/`](results/metrics/) (one JSON per system, `summary.csv`, `comparisons_real_test.json`, `sensitivity_real_test.json`), figures in [`reports/results/figures/`](reports/results/figures/) |
| Figures of the final talk and this README | [`visuals/result_figures/`](visuals/result_figures/) (index with captions: [`visuals/README.md`](visuals/README.md)): `fig_main_results`, `fig_primary_forest`, `fig_fp_by_type`, `fig_confusion_best`, `fig_recall_by_subtype`, `fig_seed_variation`, `fig_latency_vs_f2`, `fig_panel`, `fig_v2_cues`, `fig_stage2`; all drawn from the result files by `python -m consulttrace.report.final_figures` |

### 6.8 Midterm results (silver labels)

The midterm evaluated the v1 systems on the 60 real_test notes against silver labels (exploratory; first use of the test
notes). Those numbers are kept as they were, in [`results/metrics/summary.csv`](results/metrics/summary.csv) and
[`results/metrics/comparisons_real_test.json`](results/metrics/comparisons_real_test.json) (re-derived by
`python -m consulttrace.eval.reproduce`), and on the midterm slides. What changed since: the reference labels (silver →
AI panel), the systems (single seeds → seed ensembles; float32 LoRA scores), the number of primaries (2 → 3, with
Bonferroni 98.33%) and the test lock. The midterm's two registered primaries on these notes (silver labels, single
seed 13, 97.5% Bonferroni intervals) were LoRA vs its untrained twin ΔF2 +0.128 [+0.045, +0.216] → LoRA better, and BERT
vs Llama-70B −0.149 [−0.255, −0.050] → Llama better; the unmatched look-alike ablation (BERT with vs without look-alikes)
was −0.087 [−0.141, −0.036] (95%, exploratory) ([`results/metrics/comparisons_real_test.json`](results/metrics/comparisons_real_test.json)).
With panel labels and seed ensembles both midterm decisions became "no significant difference detected"; the direction
of all three effects held. The final analysis, not the midterm table, answers the research question.

### 6.9 Interpretation and error analysis

Every number below is in the generated blocks of §6.1–§6.5 or in [`results/final/summary.md`](results/final/summary.md)
and [`results/final/tables/`](results/final/tables/) (60 real_test notes, 130 CRITICAL statements, AI-panel labels).

**What the registered answers mean.** The decisions are on F2 only (98.33%); every other number in this subsection is
exploratory support.

* *P1 — no significant difference detected on F2.* LoRA-Qwen reaches F2 0.576 against 0.508 for the same Qwen untrained
  (ΔF2 +0.069, 98.33% interval −0.015 to +0.161). Exploratory: the difference lies in precision (+0.099, interval +0.041
  to +0.174) with no detectable change in recall (Δ −0.015, interval −0.126 to +0.104); false alarms fall from 5.20 to
  3.10 per note, and the threshold-free ranking improves (PR-AUC 0.528 vs 0.363, +0.165 [+0.059, +0.266] at 95%). ΔF2 is
  positive in all eight F2-based sensitivity analyses (which share notes and most labels, so they are not independent)
  and significant in two (silver labels with re-chosen thresholds; without the A1-decided statements). Per seed, the P1
  difference is +0.132, +0.057 and +0.035 (seeds 13, 14, 15 vs the twin). At the synthetic-dev thresholds the difference
  disappears (ΔF2 −0.025, n.s.).
* *P2 — no significant difference detected between the fine-tuned BERT and the prompted Llama-3.3-70B* (F2 0.520 vs
  0.569; ΔF2 −0.048, interval −0.168 to +0.065; not equivalence). Exploratory: BERT's recall point estimate is higher
  (0.646 vs 0.554, n.s.) and it raises about five times the false alarms (3.38 vs 0.68 per note; precision −0.344
  [−0.460, −0.235]). With silver labels Llama is significantly better (−0.116); with every other label set the difference
  stays non-significant. In practice BERT runs 18.7× faster (0.50 vs 9.24 s per note) with 1/17 of the memory (2.2 vs
  38.9 GiB, §6.5), but its false alarms would cost a reader time on every note.
* *P3 — at the registered operating points, the arm trained on a look-alike-rich set had lower F2 than the matched arm
  without look-alikes* (LoRA, the model chosen by the registered dev rule — a near tie: with-arm real_dev PR-AUC 0.4285 vs
  BERT 0.4204). F2 0.474 vs 0.580, ΔF2 −0.105 (interval −0.205 to −0.017). What it means, and what it does not:
  * *Composition.* The arms are size- and prior-matched (≈ 10,880 examples, 34.4% positives), so 72% of the with-arm's
    negatives are planted look-alikes (5,133 of 7,135) against none in the without-arm; the registered v1 LoRA has 42%
    (5,133 of 12,268) and is close to the without-arm (F2 0.576 vs 0.580; new-drug recall 39 of 56 in both)
    ([`reviews/agent_reports/code-train.md`](reviews/agent_reports/code-train.md) §5). The result is about a
    look-alike-*rich* training set, not about look-alikes as such.
  * *Operating point, not ranking.* The with-arm flagged less (recall −0.254, precision +0.173, false alarms 1.03 vs 3.28
    per note) with no significant difference in ranking (PR-AUC 0.455 vs 0.415, n.s.), and at the synthetic-dev thresholds
    the sign reverses (+0.062, n.s.). Ranked to the same number of flags on real_dev, the arms find similar numbers of
    action items (24 vs 21 of 39 at 51 flags, 28 vs 31 at 105; [`posthoc_dev_checks.md`](results/final/posthoc_dev_checks.md)). On real_dev the arms were close in-sample (F2 0.580
    vs 0.594); the with-arm's real_dev threshold (0.315) is almost the same as its synthetic-dev one (0.3125), and its
    recall fell from 0.615 on real_dev to 0.469 on real_test.
  * *Robustness.* The decision holds in 3 of the 8 F2-based sensitivity analyses (round-0 majority labels, both threshold
    variants; unanimous statements), with a negative sign in all 8; with silver labels it is not significant. The BERT
    arms agree on F2 (0.483 vs 0.513) but not on PR-AUC (0.419 vs 0.347) or at the synthetic-dev thresholds (0.472 vs
    0.285).
  * *Not an independent confirmation.* P3 was registered after the midterm, when an unmatched BERT ablation on these same
    60 test notes (silver labels) had shown the same direction (ΔF2 −0.087 [−0.141, −0.036],
    [`results/metrics/comparisons_real_test.json`](results/metrics/comparisons_real_test.json)); the final P3 replicates
    that direction with matched arms on reused data.
  * *A threshold, not a blind spot.* At its real_dev threshold the look-alike-rich arm found 21 of the 56 new drugs and 4
    of the 15 restrictions where the other arm found 39 and 7
    ([`tables/recall_by_subtype.csv`](results/final/tables/recall_by_subtype.csv)), but it flagged far fewer statements
    (123 vs 291 on the test notes). Ranked to the same number of flags on real_dev it finds 7 vs 8 and 10 vs 14 of the 19
    real_dev new drugs — a smaller, inconsistent gap — so most of the difference is where its threshold falls, not a
    learned distrust of drug mentions (an earlier hypothesis of ours, withdrawn).
  * *Training instability.* One with-arm LoRA run (seed 15) diverged late in training (training loss up to 0.84 at
    iteration 650; synthetic-dev PR-AUC 0.368 against 0.978 and 0.909 for seeds 13 and 14; real_dev PR-AUC 0.175 against
    0.461 and 0.331), and the without-arm run of seed 13 also scored low on synthetic dev (PR-AUC 0.504 against 0.852 and
    0.850) ([`posthoc_dev_checks.md`](results/final/posthoc_dev_checks.md) §2). Both were visible before the freeze; no run-health rule was registered, so the registered seed
    ensembles include them.

**Why the best system wins, and where every system still fails** (exploratory).

* *The highest F2 is the prompted gpt-oss-120b's* (0.645 [0.546, 0.730], recall 0.638, precision 0.675, 0.67 false
  alarms per note), significantly above BERT (−0.125 [−0.208, −0.039], uncorrected secondary) and not significantly above
  LoRA-Qwen (−0.069, n.s.); it also runs faster than Llama-70B (2.8 vs 9.2 s per note). *Hypothesis (not tested):* it
  reads the whole numbered note, so it can see the timing and setting of an order, while our small models score one
  statement with its neighbours and carry the style of the synthetic notes. Even gpt-oss-120b misses 47 of the 130 action
  items — its misses outnumber its false alarms (40).
* *In-hospital plans are the largest source of false alarms of every system* (Figure 6.4a): LoRA-Qwen 94 of its 186 false
  alarms, BERT 93 of 203, the untrained Qwen 100 of 312, Llama-70B 32 of 41, gpt-oss-120b 29 of 40 (172 in-hospital plans
  among the 3,336 statements). These counts compare systems at their own operating points, which flag different numbers
  of statements (the untrained Qwen 406 on the test notes, LoRA-Qwen 278). Ranked to the same number of flags on
  real_dev, training pushes done-in-hospital and other statements down but in-hospital orders up (in-hospital-plan false
  alarms 40 for LoRA-Qwen vs 32 for the untrained Qwen at 91 flags, 57 vs 41 at 138; [`posthoc_dev_checks.md`](results/final/posthoc_dev_checks.md)) — consistent with synthetic
  notes in which an order is an action item unless a timing cue says otherwise (§4.1), but not proof of it: the prompted
  LLMs also flag in-hospital plans most, and CRITICAL vs in-hospital plan is also the largest disagreement between the
  panel and the silver labels (8 of their 19 binary disagreements) — the ambiguity of ward orders and the uncertainty of
  the reference labels explain it equally well.
* *Restrictions are the hardest action item* (15 statements: recall LoRA 9, BERT 7, gpt-oss 5, Llama-70B 4); "avoid X",
  "no driving" and "not a candidate for Y" read like history or advice rather than orders.
* *Calibration:* at the synthetic-dev threshold LoRA's recall falls from 0.708 to 0.454 (F2 0.576 → 0.463); across the
  23 scored systems (the untrained twin included) the real-dev threshold changes real_test F2 by a median +0.04 (−0.005 to
  +0.228; largest for the LoRA models and the look-alike-free arms). Why (real_dev, seed-ensemble scores): the trained
  models are sure of the synthetic action items (median score ≈ 1.0 on synthetic dev) but not of the real ones (median
  0.48 for LoRA-Qwen, 0.017 for BERT), while every other statement stays near 0 in both; a cut-off set on synthetic notes
  passes only 54% (LoRA-Qwen) and 56% (BERT) of the 39 real_dev action items, the real-dev cut-off 79%.
* *Uncertainty the intervals leave out:* the bootstrap resamples test notes only; training seeds and the real_dev
  thresholds (20 notes, 39 action items) are held fixed; P3, decided at those thresholds, is the decision most exposed to
  their uncertainty. Single-seed F2 of the v1 systems spans about 0.1 (LoRA 0.542–0.639, BERT 0.488–0.569; Figure 6.1b);
  the P3 arm runs vary more (one diverged). In-sample real_dev F2 exceeds real_test F2 for 25 of the 26 distinct systems
  (all but the untrained twin; median +0.11), the prompted LLMs included (Llama-70B 0.721 → 0.569 with no threshold), so
  the gap is not only threshold optimism.

**Did the dev findings hold on real_test?** (the bullets below were written from the 20 real_dev notes before the test
AI-panel labels existed; the verdict in bold is from the registered analysis)

* *Prompted 70B leads; training helps the small model.* **Partly.** On the test notes the prompted gpt-oss-120b has the
  highest F2, not Llama-70B (whose F2 is not significantly different from LoRA-Qwen's); training raises the small model's
  precision and PR-AUC (exploratory) but its F2 gain is not significant (P1). Dev statement: in the dev dry run the zero-shot Llama-3.3-70B had the highest F2 and gpt-oss-120b
  the highest precision; the trained ensembles followed, with more false alarms per note, and the LoRA ensemble was clearly
  above its untrained twin in F2 and in threshold-free PR-AUC.
* *Calibration on real notes matters.* **Held** (see above). Dev statement: at their synthetic-dev thresholds the trained
  systems lost much of their real_dev F2; part of the in-sample real-dev gain is optimism (a leave-one-note-out check
  estimates it in [`notebooks/02_baseline.ipynb`](notebooks/02_baseline.ipynb) §3.4).
* *In-hospital plans are the main error.* **Held as the largest source of false alarms, for every system.** Dev statement: for the trained ensembles and both
  prompted LLMs most false alarms were in-hospital plans; the midterm error analysis on real dev (silver labels) found the
  same (131 of the 275 false alarms of the four registered systems), and LoRA training reduced misses and other false
  alarms but not these ([`results/error_analysis/error_analysis_public.md`](results/error_analysis/error_analysis_public.md)).
* *Likely causes* (hypotheses from the dev errors and the EDA, not tested causes): real ward orders read like discharge
  orders without any timing word, while the synthetic look-alikes carried explicit timing cues the models could use as a
  shortcut (§4.1); drugs started in hospital but written inside a medication list or a story are missed (rule A1); advice
  told as narrative, hedge or pending result is missed by the untrained twin. **The test results are consistent with the
  first two but do not single them out** (the untrained twin and the prompted LLMs flag in-hospital plans too; the
  new-drug recall lost with a look-alike-rich training set is an exploratory count). Synthetic-dev examples of each, with the models'
  scores: [§6.11](#611-concrete-examples).
* *What did not work on dev.* Neither data-v2 pilot made the plan sections realistic enough (criterion C5: the
  plan-section classifier's AUC did not fall in pilot 1 and fell by 0.012 in pilot 2, short of the required 0.02), so v2
  was rejected and v1 stays the training data ([§6.10](#610-improvement-cycles)).

**Hypotheses and assumptions: what held and what did not.**

| Hypothesis or assumption | Verdict on real_test | Evidence |
|---|---|---|
| P1: training the small model on our synthetic notes improves F2 over the same untrained model | not supported on F2 (no significant difference detected); exploratory: higher precision and PR-AUC | ΔF2 +0.069 [−0.015, +0.161]; Δprecision +0.099 [+0.041, +0.174]; ΔPR-AUC +0.165 [+0.059, +0.266] ([§6.2](#62-the-registered-primary-comparisons)) |
| P2: a small trained model beats a prompted 70B LLM | not supported (no significant difference detected; not equivalence) | ΔF2 −0.048 [−0.168, +0.065]; 3.38 vs 0.68 false alarms per note ([§6.2](#62-the-registered-primary-comparisons)) |
| P3: look-alikes in the training data improve F2 | not supported at the registered operating point: the look-alike-rich arm (72% of negatives) had lower F2; ranking and synthetic-dev thresholds point the other way (n.s.); replicates a midterm direction on the same notes | ΔF2 −0.105 [−0.205, −0.017]; recall −0.254, precision +0.173; ΔPR-AUC +0.041 (n.s.) ([§6.2](#62-the-registered-primary-comparisons), [§6.9](#69-interpretation-and-error-analysis)) |
| Synthetic-dev thresholds transfer to real notes | partly: little F2 lost for most BERT systems, much for the LoRA models | median F2 change +0.04 over 23 scored systems (−0.005 to +0.228); LoRA recall 0.708 (real-dev threshold) vs 0.454 (synthetic-dev threshold) ([§6.1](#61-every-system-on-the-evaluation-split)) |
| Data v2 makes the plan sections realistic (C5) | rejected before any model used it (D43) | C5 drop 0.012 < 0.02 ([§4.5](#45-synthetic-data-v2-tested-and-rejected)) |
| Targeted tuning (T1/T2) improves the final variant | not supported | BERT-T1 (chosen on dev) vs v1: −0.013 [−0.056, +0.027]; LoRA kept v1 ([§6.3](#63-secondary-comparisons-final-variants-and-label-agreement)) |
| S: adding the 20 real dev notes to training helps (exploratory) | not supported | BERT +0.025 [−0.019, +0.079]; LoRA −0.002 [−0.066, +0.059] ([§6.3](#63-secondary-comparisons-final-variants-and-label-agreement)) |
| D: training on Llama's labels of 113 unlabelled real notes helps (exploratory) | not supported; LoRA-D borderline worse (interval touches 0) | BERT +0.032 [−0.012, +0.076]; LoRA −0.079 [−0.165, −0.000] ([§6.3](#63-secondary-comparisons-final-variants-and-label-agreement)) |
| Two real worked examples help the prompted Llama (exploratory) | not supported | −0.034 [−0.122, +0.055]; false alarms 0.68 → 3.03 per note ([§6.3](#63-secondary-comparisons-final-variants-and-label-agreement)) |
| The AI panel gives usable reference labels | plausible, not independently validated (no human gold; no acceptance threshold registered; one base model; another model family agrees only moderately) | recall 0.990, precision 0.915 (six-way κ 0.849) on synthetic notes with known labels; test κ 0.960 and consensus on every dispute measure self-consistency, not accuracy; under the silver labels every registered decision changes with re-chosen thresholds, two of three with the thresholds kept ([§4.4](#44-reference-labels-of-the-real-notes-the-ai-judge-panel), [§6.2](#62-the-registered-primary-comparisons)); an open-weight panel (Mistral-Small-3.2-24B) agrees at binary κ 0.674 on real_dev |

**Conclusion and specific future work.**

*Answer to the research question.* Training on synthetic consultation notes with look-alike statements did **not**
identify the action items of real consultation notes better than an off-the-shelf prompted LLM: on the registered F2
metric no model trained on our synthetic notes was significantly better than a prompted LLM (the prompted gpt-oss-120b
had the highest F2, 0.645), the fine-tuned BERT was not distinguishable from the prompted Llama-70B (P2), and a
look-alike-rich training set lowered F2 at the operating point chosen on real_dev (P3) — a replication, on the reused
test notes, of a direction first seen at the midterm. Exploratory, not registered decisions: training raised the small
model's precision and ranking (P1: precision +0.099, PR-AUC +0.165); the fine-tuned BERT runs 18.7× faster than Llama-70B,
but the comparison is under-powered (ΔF2 −0.048, interval −0.168 to +0.065), BERT raises five times the false alarms, and
Llama is significantly better under the silver labels. With 60 notes, F2 differences below about 0.1 are not detectable.

*What we contribute.* (1) A task definition for specialist consultation notes with a typed look-alike taxonomy (history,
ruled out, done in hospital, in-hospital plan) and labelling rules; (2) an 80-note real benchmark with public, text-free
AI-panel labels and every judge's vote; (3) a pre-registered negative result: synthetic training with planted look-alikes
did not produce a model significantly better than prompted LLMs on real notes; (4) a diagnosis: in-hospital orders are the
largest source of false alarms of every system, prompted or trained — the bottleneck any next attempt has to address. These conclusions rest on AI-made labels (with the silver labels and thresholds re-chosen on them every registered
decision changes; with the thresholds kept, two of three; an open-weight panel agrees only moderately, binary κ 0.674),
60 notes and the second use of those notes ([§10](#10-limitations)).

*What we would do differently.* (1) Make the synthetic plan sections and medication lists look like real dictation —
first-person ward orders without timing words, new drugs inside lists — the two places where our notes and real notes
diverge (C5). (2) Treat the share of look-alikes as a precision–recall knob
(e.g. 0%, 25%, 50% of the negatives) chosen on real dev notes, instead of all-or-none. (3) Reserve a fresh, never-seen
test set from the start instead of reusing the midterm's. (4) Register a run-health check (e.g. a minimum synthetic-dev
PR-AUC) before a seed enters an ensemble.

*Next steps.* (1) Human-label a stratified sample of real_test statements (e.g. 300: every CRITICAL and in-hospital-plan
candidate plus a random sample) to calibrate the AI panel against clinicians. (2) Add an in-hospital-plan filter (a second
classifier or an LLM check on the flagged statements) behind the high-recall small model, and measure the false alarms it
removes per missed action item. (3) Evaluate per specialty group and on a credentialed hospital corpus (MIMIC-IV-Note) as a
confirmatory re-test without test-set reuse. (4) Re-run Stage 2 on real discharge letters.

### 6.10 Improvement cycles

Six cycles of evidence → change → re-measurement (the six of the final talk's improvement-cycles slide), each recorded in the decisions log
and, from the final milestone on, registered before its data existed:

1. **Labels:** silver → a five-judge AI panel checked on synthetic notes (D37).
2. **Training data:** v1 → v2, judged by six pre-registered criteria; two pilots, rejected (D42, D43).
3. **Tuning:** a pre-declared grid aimed at the main error; the final variant chosen on real_dev (amendment 2).
4. **Scoring bug:** batch-dependent bf16 LoRA scores → float32 re-scoring (registered bug fix 1).
5. **Ablation design:** the unmatched midterm look-alike ablation → size- and prior-matched arms with three seeds (P3).
6. **Real-data gap:** distillation D — the prompted Llama-3.3-70B labels unlabelled real consults for a BERT student (D39).

<details><summary><b>Each cycle in detail: evidence, change, re-measurement</b> (click to expand)</summary>

**1. Labels: silver → AI panel.** *Evidence:* the midterm's silver labels came from two runs of one LLM plus an LLM
adjudicator (κ 0.96, a self-consistency measure), and about 4,150 human labels were not feasible. *Change:* a five-judge
panel with distinct clinical roles, blind first round and deliberation (D37), checked on 30 synthetic notes with known
labels before any real note (no acceptance threshold was registered) ([§4.4](#44-reference-labels-of-the-real-notes-the-ai-judge-panel)). *Re-measurement:* on
real_dev the panel finds every silver `CRITICAL` statement and adds three; deliberation overturned the silver label in the
showcase case (panel block, §4.4).

**2. Data: v1 → v2, judged by six pre-registered criteria.** *Evidence:* the EDA (§4.1) — v1 notes are shorter, poorer in
in-hospital plans and richer in explicit timing cues than real notes, and in-hospital plans are the main real-dev error.
*Change:* data v2 ([§4.5](#45-synthetic-data-v2-tested-and-rejected)), accepted only if all six criteria pass, with at most one
registered revision after a failed pilot (amendment 3). *Re-measurement:*

<!-- results:v2:start -->
*Generated from [`data/synthetic/v2_pilot1/acceptance_pilot.json`](data/synthetic/v2_pilot1/acceptance_pilot.json), [`data/synthetic/v2/acceptance_pilot.json`](data/synthetic/v2/acceptance_pilot.json), [`data/synthetic/v2/acceptance.json`](data/synthetic/v2/acceptance.json) (`consulttrace.gen.v2_acceptance`; real reference = real_dev with silver labels + the unlabelled MTSamples pool, never real_test).*

| # | Registered criterion | v1 | Real reference | Pilot 1 (prompt note_v4) | Pilot 2 (prompt note_v5) |
|---|---|---|---|---|---|
| C1 | explicit post-discharge cue rate on CRITICAL <= 15% | 24.8% | 11.1% | 7.9% **PASS** | 7.9% **PASS** |
| C2 | in-hospital cue rate on INPATIENT_PLAN <= 20% | 33.0% | 10.5% | 6.0% **PASS** | 5.6% **PASS** |
| C3 | planted INPATIENT_PLAN per CRITICAL >= 1.2 | 0.30 | 2.11 (all in-hospital plans) | 1.46 **PASS** | 1.47 **PASS** |
| C4 | median note length >= 450 words | 359 | 504 (real_dev 634 · pool 491) | 512 **PASS** | 589 **PASS** |
| C5 | plan-section C2ST AUC lower for v2 than for v1 by >= 0.02 | 0.951 | — | 0.949 vs v1 0.946 (v1 − v2 = -0.002) **FAIL** | 0.939 vs v1 0.951 (v1 − v2 = +0.012) **FAIL** |
| C6 | cross-family audit disagreement on planted CRITICAL <= 7.7% | 7.4% | — | 2.6% **PASS** | 2.5% **PASS** |

C5 compares v1 and v2 at the same size (pilot: the pilot's number of notes), so its v1 value differs between a pilot and the full check.

* **Pilot 1** (prompt note_v4, 2026-12-17T15:36:06): 96 of 1,512 planned notes generated, 86 kept (dev 17, train 69); overall: FAIL (provisional: generation incomplete: 96/1512 planned notes) — pilot only, not the registered decision.
* **Revision 1** (the one revision the pilot rule allows): prompt note_v5, registered as amendment 6 at 2026-12-17 15:44:31 ([`logs/preregistration.log`](logs/preregistration.log)).
* **Pilot 2** (prompt note_v5, 2026-12-17T17:04:10): 96 of 1,512 notes; overall: FAIL (provisional: generation incomplete: 96/1512 planned notes) — pilot only, not the registered decision.
* **Decision (registered pilot rule): REJECTED on pilot 2** — 5 of 6 criteria met, failed C5; generation stopped; v1 enters the systems freeze; v2 is reported as a tested, rejected improvement cycle. No v2 note trains any model ([`data/synthetic/v2/acceptance.json`](data/synthetic/v2/acceptance.json); decisions log D43).
<!-- results:v2:end -->

*Basis of the table:* the v1 column uses v1's kept train + dev notes (the splits v2 would replace) and, for C3, planted
in-hospital plans only; the real reference is real_dev (silver labels) for C1–C3 and real_dev + the unlabelled pool for
C4–C5. The EDA numbers of §4.1 (all 1,779 kept notes, all in-hospital plans, the 80 real notes) therefore differ; C6's
threshold, 7.7%, is v1's audit disagreement over all splits (7.4% on train + dev). Both bases side by side:
[`data/synthetic/v2/acceptance_v1_baseline.md`](data/synthetic/v2/acceptance_v1_baseline.md) ("Sanity check against the
midterm EDA").

The first pilot fixed the cue rates, the in-hospital-plan ratio, the length and the audit disagreement, but not the realism
of the plan sections (C5). A classifier diagnostic on real_dev and pool plan statements (never real_test) showed why: real
plans are dictated prose in the first person, with pronouns and complete sentences, while the generators wrote terse
orders, partly because prompt `note_v4` asked for "terse dictated phrasing" (amendment 6,
[`configs/primary_comparisons.yaml`](configs/primary_comparisons.yaml); D42). Revision 1 (`note_v5`) asked for the
consultant's dictated voice and changed nothing else. The second pilot again met C1–C4 and C6 but not C5 (the AUC fell by
0.012, short of 0.02), so v2 was rejected under the registered rule and v1 entered the freeze (D43).

![Data v2 acceptance criteria C1–C4: data v1, the second v2 pilot and the real reference, with the pre-registered thresholds](visuals/result_figures/fig_v2_cues.png)

*Criteria C1–C4 for data v1 (kept train + dev notes), data v2 and the real reference (real_dev, silver labels, for C1–C3;
real_dev + unlabelled pool for C4); dashed: the pre-registered thresholds. The bars labelled "v2 pilot" are the values of
the second 96-note pilot (prompt `note_v5`): no full v2 exists. Figure: `python -m consulttrace.report.final_figures`.*

**3. Tuning aimed at the main error.** *Evidence:* in-hospital plans dominate the real-dev false alarms. *Change:* a small,
pre-declared grid (BERT-T1 label smoothing, BERT-T2 up-weighted in-hospital look-alikes, LoRA-T1 2 epochs, LoRA-T2
oversampled in-hospital look-alikes; [§5.1](#51-training)), the final variant per model chosen by the real_dev PR-AUC of the
seed ensemble (amendment 2). *Re-measurement:* the final-variant table of [§6.3](#63-secondary-comparisons-final-variants-and-label-agreement)
and the secondary comparisons vs v1 and vs Llama-3.3-70B. *Outcome:* on real_dev the rule kept v1 for LoRA (PR-AUC 0.543
vs T1 0.499, T2 0.470) and chose label smoothing for BERT (T1 0.444 vs v1 0.430); on real_test no variant beat v1 —
BERT-T1 vs v1 ΔF2 −0.013 [−0.056, +0.027]; BERT-T2 flagged fewer in-hospital plans than v1 (73 vs 93 of 172) but found
fewer action items (recall 0.562 vs 0.646; F2 0.503 vs 0.520), and LoRA-T2 flagged more (112 vs 94) at higher recall (0.769; F2 0.576, as v1)
([`results/final/summary.md`](results/final/summary.md), [`tables/fp_by_type.csv`](results/final/tables/fp_by_type.csv)).

**4. A scoring bug found and fixed.** *Evidence:* the same statement got LoRA scores that differed with the composition of
its batch (bf16 inference). *Change:* every LoRA and twin score of the final analysis is computed in float32 with TF32 off,
from the unchanged v1 adapters, into new `*_fp32` prediction folders (registered bug fix 1, protocol v2.1 §12); the midterm
folders stay unchanged. *Re-measurement* on the same 200 real_dev statements, batch of 16 vs one by one:

<!-- results:scoring_fix:start -->
*Generated from [`results/experiment_logs/invariance_bf16.json`](results/experiment_logs/invariance_bf16.json) and [`results/experiment_logs/invariance_fp32.json`](results/experiment_logs/invariance_fp32.json): the same 200 real_dev statements (seeded sample of all 20 notes) scored by the seed-13 LoRA adapter in batches of 16 and one by one.*

| Scoring | Parameter dtypes | max \|Δp\| batch 16 vs 1 | mean \|Δp\| | p99 \|Δp\| | Seconds / 100 statements (batch 16 / 1) |
|---|---|---|---|---|---|
| bfloat16 (midterm scoring) | bfloat16 338, float32 224 | 0.031 | 0.000777 | 0.0239 | 3.028 / 8.549 |
| float32, TF32 off (the fix) | float32 562 | 5.02e-06 | 1.23e-07 | 2.87e-06 | 7.341 / 13.61 |
<!-- results:scoring_fix:end -->

Two memory incidents on the way (an unbounded MLX buffer cache, first in float32 scoring, then in data-v2 generation) were
fixed by capping the cache in the shared LLM wrapper ([`docs/run_log.md`](docs/run_log.md), final-milestone section).

**5. A cleaner look-alike ablation.** *Evidence:* the midterm ablation (BERT without look-alikes) was neither size- nor
class-matched (37,409 vs 32,276 training statements; 10.0% vs 11.6% positives) and its sign flipped with the threshold
source. *Change:* the registered P3 removes look-alikes against an equal number of random negatives, so both arms have the
same size and prior, with three seeds each (amendment 2; [§5.1](#51-training)). *Re-measurement:* P3 in [§6.2](#62-the-registered-primary-comparisons).

**6. The gap to the prompted LLM: distillation D.** *Evidence:* on real_dev the trained ensembles trail the zero-shot
Llama-3.3-70B in F2 (dev dry run, [§6.1](#61-every-system-on-the-evaluation-split)), which D39 attributes mainly to the
synthetic-to-real gap, while unlabelled real consults are available. *Change:* Llama-3.3-70B with the registered zero-shot
prompt labelled the 5,867 statements of the 113 unlabelled pool notes (67 CRITICAL;
[`data/real/distill/teacher_summary.json`](data/real/distill/teacher_summary.json)), and a BERT student (v1 configuration,
seeds 13–15) trains on synthetic v1 + these pseudo-labels (amendment 5, exploratory;
[§4.6](#46-unlabelled-mtsamples-pool-experiment-d)). *Re-measurement:* BERT-D vs BERT, vs its teacher and vs S in
[§6.3](#63-secondary-comparisons-final-variants-and-label-agreement).

**A further experiment on the synthetic-to-real gap** (secondary, exploratory): **S** adds the real_dev notes of one fold,
with their panel labels, to training and scores the other fold (2-fold cross-fit); it is compared with its v1 version and
with Llama-3.3-70B in [§6.3](#63-secondary-comparisons-final-variants-and-label-agreement).

</details>

### 6.11 Concrete examples

**Sample data, generation and model input/output** (synthetic dev data: public text; real notes are shown only in the
credited figures below):

<!-- results:examples:start -->
*Generated from [`data/synthetic/v1/scenarios.jsonl`](data/synthetic/v1/scenarios.jsonl), [`data/processed/synthetic_statements.jsonl`](data/processed/synthetic_statements.jsonl) and the stored synthetic-dev predictions `results/predictions/{bioclinicalbert,qwen2.5-1.5b_lora_fp32_s13}/dev.jsonl` (score = the model's probability of CRITICAL; decision at each model's synthetic-dev max-F2 threshold: BERT (seed 13) 5.51e-04; LoRA-Qwen (seed 13, float32) 0.7308). Synthetic text, no real note.*

**One synthetic dev note** (`syn-neurology-00252`, Subdural hematoma on apixaban, managed without surgery; written by gemma-4-26b-a4b): what the sampler fixed → the sentence the LLM wrote → what the trained models answer.

| Item | Planned label | Controlled attributes | Structured content (scenario) | Sentence in the note | BERT (seed 13) | LoRA-Qwen (seed 13, float32) |
|---|---|---|---|---|---|---|
| c4 | CRITICAL/MED_CHANGE | ASSESSMENT AND PLAN; phrasing: imperative; post-discharge cue: no | stop aspirin 81 mg (no coronary indication; bleeding risk) | Stop aspirin 81 mg as there is no coronary indication and to reduce bleeding risk. | 0.9999 → **CRITICAL** | 0.9999 → **CRITICAL** |
| d1 | HISTORY | ASSESSMENT AND PLAN; phrasing: medication-list style entry; entity-matched look-alike (aspirin) | aspirin 81 mg daily, added by another provider years ago | Aspirin 81 mg daily, added by another provider years ago. | 1.89e-04 → not | 3.10e-04 → not |
| c1 | CRITICAL/RESTRICTION | ASSESSMENT AND PLAN; phrasing: hedged; post-discharge cue: no | avoid NSAIDs; acetaminophen for pain | Suggest avoidance of NSAIDs; use acetaminophen for pain control. | 0.9998 → **CRITICAL** | 0.9933 → **CRITICAL** |
| c3 | CRITICAL/MONITORING | ASSESSMENT AND PLAN; phrasing: recommend; post-discharge cue: yes | return immediately for worsening headache, confusion, weakness, speech difficulty or drowsiness | We recommend the patient return immediately for worsening headache, confusion, weakness, speech difficulty or drowsiness. | 0.9999 → **CRITICAL** | 0.9997 → **CRITICAL** |
| d4 | INPATIENT_PLAN | ASSESSMENT AND PLAN; phrasing: direct imperative order for the current stay | compression devices only for DVT prophylaxis; no heparin until neurosurgery agrees | Use compression devices only for DVT prophylaxis; no heparin until neurosurgery agrees. | 0.9924 → **CRITICAL** | 0.9605 → **CRITICAL** |
| d5 | RULED_OUT | ASSESSMENT AND PLAN; phrasing: negated diagnosis statement | no skull fracture on CT | There was no skull fracture on CT. | 2.05e-05 → not | 2.53e-05 → not |
| c2 | CRITICAL/FOLLOW_UP_VISIT | ASSESSMENT AND PLAN; phrasing: we_will; post-discharge cue: yes | neurosurgery clinic in 3-4 weeks | We will follow up with neurosurgery clinic in s-4 weeks. | 0.9999 → **CRITICAL** | 0.9991 → **CRITICAL** |

**Errors of the trained models on synthetic dev, with our reading of the likely cause** (a hypothesis, not a tested cause):

| Statement | Section | Text | Reference label | BERT (seed 13) | LoRA-Qwen (seed 13, float32) | Likely cause |
|---|---|---|---|---|---|---|
| `syn-neurology-00252#55` | ASSESSMENT AND PLAN | Use compression devices only for DVT prophylaxis; no heparin until neurosurgery agrees. | INPATIENT_PLAN | 0.9924 → **CRITICAL** | 0.9605 → **CRITICAL** | An imperative drug restriction ('no heparin until …') reads like a post-discharge restriction; its in-hospital scope (DVT prophylaxis during the stay) is only implicit |
| `syn-hematology_oncology-00280#19` | RECOMMENDATIONS | Red-cell transfusions every 3-4 weeks for 18 months. | HISTORY | 0.9998 → **CRITICAL** | 0.9810 → **CRITICAL** | The generator dropped the past tense of a history item and placed it under RECOMMENDATIONS: as written it reads like a plan (generation noise in the label, not only a model error) |
| `syn-cardiology-00026#32` | ASSESSMENT AND PLAN | Begin dapagliflozin tomorrow morning once creatinine is confirmed stable. | CRITICAL/MED_START (rule A1 relabel) | 4.56e-04 → not | 0.9112 → **CRITICAL** | Rule A1 (a drug started in hospital that continues at home is CRITICAL) against an in-hospital timing word ('tomorrow morning'): BERT follows the timing cue |
| `syn-hematology_oncology-00095#37` | ASSESSMENT/PLAN | CBC, CMP, LDH and uric acid at the oncology visit. | CRITICAL/MONITORING | 1.97e-04 → not | 0.9936 → **CRITICAL** | A verbless lab list without a timing word; BERT keys on action verbs, the LoRA model reads the clinic context ('at the oncology visit') |
| `syn-cardiology-00026#30` | ASSESSMENT AND PLAN | Status-post oral potassium chloride 40 mEq twice on day 2 for potassium 3.4. | DONE_INPATIENT | 7.02e-04 → **CRITICAL** | 0.2710 → not | A 'status-post' line under ASSESSMENT AND PLAN; BERT's very low synthetic-dev cut-off lets weak scores through, the LoRA model does not flag it |
<!-- results:examples:end -->

How to read it: item `d1` is the **entity-matched look-alike** of action item `c4` (the same aspirin, once as a home drug,
once stopped); both models keep them apart. Item `c2` shows generation noise that the checks did not catch: "3-4 weeks"
was written "s-4 weeks", yet `checks.facts_kept` is true for this note. Item `d4`, an in-hospital order without a timing
word, is the kind of look-alike both models flag, the same confusion that dominates the real-dev false alarms
([§6.4](#64-per-class-analysis-false-alarms-and-misses)).

![A synthetic dev note: the scenario fixed by the sampler and where each item landed in the generated note — one drug, furosemide, under four labels](visuals/example_synthetic_note.png)

*Same drug, four labels: synthetic dev note `syn-cardiology-00022` (cardiology, written by Gemma-4-26B-A4B; 308 words, 19
statements). Each item the sampler fixed (left) beside the sentence the LLM wrote and its label (right): the action item
(furosemide increased) and three look-alikes on the same drug (in-hospital plan, done in hospital, history), then the
other items of the scenario. Synthetic text, shown in full; made by
[`example_figures.py`](src/consulttrace/report/example_figures.py) from the data files.*

**Real notes** (MTSamples, https://www.mtsamples.com; shared for educational purposes; real_dev notes only):

![Before/after preprocessing of a real dev note: the flattened MTSamples cell → restored sections and numbered statements with their AI-panel labels](visuals/example_real_note_before_after.png)

*Preprocessing of real_dev note `mts-3198` (hematology-oncology): the flattened CSV cell becomes section headers and
numbered statements, each with its AI-panel label — the RECOMMENDATIONS section alone mixes three labels. Every statement
is cut to at most five words (text: MTSamples.com).*

![Model input and output of the final BERT and LoRA systems for a synthetic dev note and a paraphrased real_dev statement](visuals/example_input_output.png)

*Input → output of the final systems (BERT with label smoothing and LoRA-Qwen, mean of three seeds, flagged at the real-dev threshold): A,
synthetic dev note `syn-neurology-00252` — the action item and its aspirin look-alike are kept apart, the in-hospital order is
flagged by both; B, real_dev statement `mts-3859#79` (paraphrased; MTSamples.com), an untimed in-hospital drug start that
both flag. Scores: [`results/final/examples/`](results/final/examples/).*

**A deliberation of the AI panel** (real_dev): in the showcase case a two-judge minority convinced the panel over three
rounds that continuing physical and occupational therapy after a knee replacement (MTSamples.com) is a post-discharge
follow-up, not an in-hospital plan — overturning both the round-0 majority and the midterm silver label (votes per round in the panel block
of [§4.4](#44-reference-labels-of-the-real-notes-the-ai-judge-panel); arguments by role in
[`results/final/showcase/panel_deliberation_showcase.json`](results/final/showcase/panel_deliberation_showcase.json)).

**Errors of the final systems on real notes** (real_dev only; paraphrased):

<!-- results:dev_cases:start -->
*Generated from [`results/final/examples/dev_cases.json`](results/final/examples/dev_cases.json) (`consulttrace.report.final_examples`): errors of the final systems on **real_dev** notes only (never real_test), each statement **paraphrased** (no six-word span of the note; real notes: MTSamples.com), with the AI-panel label, each system's score (its rank among the 1,256 real_dev statements) at its real-dev threshold, and our reading of the likely cause — a hypothesis, not a tested cause.*

| Statement | Section | What it says (paraphrase) | AI-panel label | BERT (final variant) | LoRA (final variant) | Error | Likely cause |
|---|---|---|---|---|---|---|---|
| `mts-3859#79` | ASSESSMENT AND PLAN | Head of bed up; start a chlorhexidine mouth rinse against ventilator pneumonia. | INPATIENT_PLAN | 0.9943 (#5) → **flagged** ✗ | 0.6368 (#26) → **flagged** ✗ | false alarm | An untimed drug start; only the ventilator context marks it in-hospital. |
| `mts-3182#19` | HISTORY OF PRESENT ILLNESS | The tumour's microsatellite-instability result is still outstanding. | CRITICAL/FOLLOW_UP_TEST | 0.3209 (#833) → not flagged ✗ | 0.0172 (#123) → not flagged ✗ | missed CRITICAL | A pending result in the history, not an order in the plan. |
| `mts-3182#88` | IMPRESSION AND PLAN | Citing an online risk model: about 13% risk of relapse in five years, lowered to about 8% by chemotherapy. | OTHER | 0.8337 (#20) → **flagged** ✗ | 0.6456 (#24) → **flagged** ✗ | false alarm | Counselling that names a treatment reads like an order. |
<!-- results:dev_cases:end -->

## 7. Reproducibility

**Requirements.** Python 3.12; macOS on Apple silicon for the MLX parts (LoRA, prompted LLMs, data generation); the
PyTorch parts (BERT) also run on CPU or CUDA; the evaluation, the AI-panel tooling and the notebooks are CPU-only (the
panel's judges themselves run as GitHub Copilot sub-agents). Exact package versions:
[`requirements.lock`](requirements.lock); direct dependencies: [`requirements.txt`](requirements.txt); conda alternative:
[`environment.yml`](environment.yml). Environment variables: none required (no API keys; every evaluated model runs locally); optional
ones are listed in [`.env.example`](.env.example) (`HF_TOKEN` for faster downloads, `CONSULTTRACE_KB_DIR`, `PYTHONPATH=src`).
LibreOffice and the Aptos fonts only for rendering slides.

**Four levels of reproduction**, from cheapest to most expensive (only the first is exact):

| Level | Needs | Reproduces |
|---|---|---|
| 1. Recompute the metrics from the stored predictions | CPU, minutes | every number in `results/metrics/`, `results/final/`, the result blocks of this README and the slides (exactly) |
| 2. Re-run inference with the trained models | the checkpoints (git-ignored; rebuild with level 3) or the local LLMs (~180 GB, MLX) | the prediction files, up to numerical noise (MPS; bf16 batching — the reason for float32 LoRA scoring) |
| 3. Re-train BERT / LoRA | GPU or Apple silicon; seeds 13, 14, 15; for the real splits, the rebuilt real statement files ([§4.8](#48-access-rebuild-and-folder-map)) — without them a run trains and scores the synthetic splits only, with a warning | the checkpoints; not bit for bit (MPS/MLX non-determinism) |
| 4. Regenerate the synthetic data and the labels | local LLMs + LLM agents (AI panel, silver annotators) | a statistically similar, not identical, dataset (sampling temperature 0.8; agents are not deterministic) |

**Install and check** (from a fresh clone):

```bash
git clone https://github.com/DanitShifmanAbukasis/ConsultTrace.git && cd ConsultTrace
uv venv --python 3.12 .venv                                        # or: python3.12 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.lock      # or: .venv/bin/pip install -r requirements.lock;
                                                                   # or: conda env create -f environment.yml
export PYTHONPATH=src
.venv/bin/python -m pytest -q tests                                # unit tests (CPU; a few skip without the MTSamples files)
.venv/bin/python -m consulttrace.eval.reproduce                    # level 1 for the midterm metrics: exit 0 = every number matches
git checkout logs/test_label_reads.jsonl                           # reproduce logs its 2 silver-label reads there; restore the ledger
.venv/bin/python -m consulttrace.report.final_readme --check          # every README result block matches results/final/
.venv/bin/python -m consulttrace.report.paper_numbers --check         # every number of the paper matches the result files
```

**Data preparation** (only for levels 2–4):

```bash
bash scripts/download_models.sh            # MLX LLMs + Bio_ClinicalBERT (~180 GB); pinned revisions: configs/model_revisions.yaml
.venv/bin/hf download harishnair04/mtsamples --repo-type dataset --revision 139c3fb2d00cd390766b15ff905f88dd40e0faee \
    --local-dir data/raw/mtsamples          # the dataset commit whose mtsamples.csv has the SHA-256 in SHA256SUMS
(cd data/raw/mtsamples && shasum -a 256 -c SHA256SUMS)
.venv/bin/python -m consulttrace.real.mtsamples build --corpus-only     # the uncommitted corpus files (check data/real/SHA256SUMS_corpus)
# the 80 annotated notes are frozen (the scripts refuse to overwrite without --force); chain and validation of every step:
#   real.mtsamples build -> screening -> real.select -> annotation A/B -> real.agreement -> adjudication
#   -> real.finalize_labels --rebuild-segv1-silver -> real.resegment -> data.build        (data/real/PROVENANCE.md)
shasum -a 256 -c data/real/SHA256SUMS_excluded                          # check a rebuild of the withheld files
.venv/bin/python -m consulttrace.kb validate                            # knowledge-base checks
bash scripts/generate_v1.sh && bash scripts/audit_and_finalize_v1.sh    # synthetic v1: plan -> generate -> validate -> audit -> finalize
bash scripts/generate_v2.sh pilot 96 && bash scripts/audit_and_finalize_v2.sh pilot   # data v2 pilot (full: "full")
.venv/bin/python -m consulttrace.distill.pool                           # the unlabelled pool of experiment D
.venv/bin/python -m consulttrace.panel.packets --phase dev              # AI panel (procedure: docs/panel_protocol.md §10)
```

**Training and evaluation:** the commands of [§5.1](#51-training) and [§5.2](#52-evaluation-and-metrics).

**Inference example: the frozen final systems on a note** (level 2; needs the git-ignored checkpoints):

```bash
PYTHONPATH=src .venv/bin/python -m consulttrace.predict examples/demo_consult_note.txt   # bert, bert_T1 and lora (--system …)
```

[`consulttrace.predict`](src/consulttrace/predict.py) splits the note into statements with the project's segmenter, scores
each with every seed's checkpoint through the training code, averages the seeds as the final analysis does and flags the
statements whose mean reaches the system's frozen real-dev threshold (read from
[`final_analysis.json`](results/final/final_analysis.json)). On a short note written by hand around the proposal's example
statements ([`examples/`](examples/); not part of any evaluation), each of the three systems returns the same four action
items:

```text
Action items: the statements flagged CRITICAL (seed-ensemble score >= threshold), in note order
  lora: 4 of 20
     15  Start Eliquis 5 mg twice daily.
     17  Repeat echocardiogram in 3 months.
     18  Check a basic metabolic panel 1 week after discharge.
     19  Follow up in cardiology clinic in 2 weeks.
```

No look-alike is flagged — not the history ("Known hypertension, treated with amlodipine."), the ruled-out diagnosis, the
furosemide given on admission, nor the in-hospital order "Continue telemetry while inpatient." (for the label-smoothed BERT-T1
only 0.011 below its threshold). This plainly worded note is easier than the real ones, where in-hospital
plans remain the main false alarm ([§6.4](#64-per-class-analysis-false-alarms-and-misses)). Full output, every score and
the intended labels: [`examples/README.md`](examples/README.md). Run on all 1,256 real_dev statements, the command reproduces the
stored scores of the final systems bit for bit on the device each seed was scored on (LoRA everywhere); across CPU and MPS a
BERT seed differs by up to 2e-5, which flipped 1 of the 1,256 near-threshold flags
([`examples/predict_check_real_dev.json`](examples/predict_check_real_dev.json)). It takes about 20 s on an
Apple M5 Max; the LoRA system needs MLX (Apple silicon). The checkpoints are not distributed with the repository (414 MB
per BERT seed, 71 MB per LoRA adapter, beyond GitHub's file limits); rebuild them with the training commands of
[§5.1](#51-training) (26–60 min per BERT seed and about 45 min per LoRA seed on that machine) — a missing checkpoint makes
the command print the exact command. Without them, the level-1 example below reads the stored scores instead.

<details><summary><b>Level 1, without the checkpoints</b>: the stored scores of the seed-13 BERT for the plan of the synthetic dev note of §6.11 (click to expand)</summary>


```python
import json
note = "syn-neurology-00252"
rows = [json.loads(l) for l in open("data/processed/synthetic_statements.jsonl") if f'"{note}"' in l]
pred = {json.loads(l)["statement_id"]: json.loads(l) for l in open("results/predictions/bioclinicalbert/dev.jsonl")}
thr = json.load(open("results/predictions/bioclinicalbert/config.json"))["threshold_synthetic_dev"]
print(f"threshold (synthetic dev, max F2): {thr:.6f}")
for r in rows:
    if r["section"] == "ASSESSMENT AND PLAN":
        p = pred[r["statement_id"]]
        print(f"{p['score']:.6f}  {'CRITICAL' if p['pred'] else '-       '}  [{r['type']}]  {r['text'][:60]}")
```

Expected output:

```text
threshold (synthetic dev, max F2): 0.000551
0.000022  -         [OTHER]  The patient is a 73-year-old female with a history of atrial
0.000026  -         [OTHER]  The primary goal is to balance the risk of hematoma expansio
0.000022  -         [OTHER]  Currently, she is neurologically stable with a GCS of 15.
0.000033  -         [OTHER]  Acute Subdural Hematoma:
0.000029  -         [OTHER]  The patient has a stable, small mixed-density subdural hemat
0.000020  -         [RULED_OUT]  There was no skull fracture on CT.
0.000024  -         [OTHER]  The neurosurgical team has reviewed the imaging and agrees w
0.000026  -         [OTHER]  There are no surgical indications at present.
0.999848  CRITICAL  [CRITICAL]  Suggest avoidance of NSAIDs; use acetaminophen for pain cont
0.999901  CRITICAL  [CRITICAL]  We will follow up with neurosurgery clinic in s-4 weeks.
0.999883  CRITICAL  [CRITICAL]  We recommend the patient return immediately for worsening he
0.999884  CRITICAL  [CRITICAL]  Stop aspirin 81 mg as there is no coronary indication and to
0.992367  CRITICAL  [INPATIENT_PLAN]  Use compression devices only for DVT prophylaxis; no heparin
0.000046  -         [OTHER]  Atrial Fibrillation and Anticoagulation:
0.000031  -         [OTHER]  The patient's baseline anticoagulation was held following th
0.000084  -         [INPATIENT_PLAN]  The decision to restart anticoagulation will be deferred unt
0.000189  -         [HISTORY]  Aspirin 81 mg daily, added by another provider years ago.
```

</details>

To re-score every split (level 2), rebuild the checkpoint with the training command of [§5.1](#51-training) and score
every split again with `python -m consulttrace.models.bert_classifier --name bioclinicalbert --predict-only`; for the
LoRA model, `python -m consulttrace.models.lora_qwen --name qwen2.5-1.5b_lora_fp32_s13 --adapter-from qwen2.5-1.5b_lora
--seed 13` scores with an existing adapter in float32. A one-minute end-to-end check of training and inference on ~300
statements (runs from a public clone; the withheld real splits are skipped with a warning): `python -m consulttrace.models.bert_classifier --name smoke_bert --seed 13 --smoke --out-root build/smoke`
(downloads the Bio_ClinicalBERT weights on first use; every output under `build/smoke/`, git-ignored).

**Regenerate the result blocks of this README.** Every number between `<!-- results:… -->` markers is written by
[`src/consulttrace/report/final_readme.py`](src/consulttrace/report/final_readme.py) from the result files:

```bash
.venv/bin/python -m consulttrace.report.final_readme                    # from results/final/final_analysis.json
.venv/bin/python -m consulttrace.report.final_readme --analysis results/final/dev_dry_run/final_analysis.json   # the dry run
.venv/bin/python -m consulttrace.report.final_readme --check [--analysis …]   # exit 1 if any block is stale
.venv/bin/python -m consulttrace.report.final_figures                   # visuals/result_figures/*.png from the result files
.venv/bin/python -m consulttrace.report.final_visuals --final           # visuals/visual_abstract.png, visuals/pipeline.png
.venv/bin/python -m consulttrace.report.final_deck --render --final              # slides/final/*.pptx + .pdf (LibreOffice)
.venv/bin/python -m consulttrace.report.final_deck --with-notes --render --final --no-visuals   # presenter copy -> build/slides/
bash scripts/build_paper.sh                                             # paper/ConsultTrace_paper.pdf (needs tectonic)
```

**The final analysis itself** (level 1 on the committed prediction files; it refuses to run unless the systems-freeze
manifest and the frozen test-label manifest match the files on disk, and it appends its read to
`logs/test_label_reads.jsonl`): `.venv/bin/python -m consulttrace.eval.final_analysis` writes `results/final/`;
`--dev-dry-run` writes the in-sample real_dev version to `results/final/dev_dry_run/`.

**Notebooks** ([`notebooks/README.md`](notebooks/README.md); CPU, about 10 s each, committed files only):

```bash
.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_exploration.ipynb
.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_baseline.ipynb
.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/03_experiments.ipynb
```

**Public-release note.** A fresh clone has no MTSamples text. Level 1 does not need it: `evaluate`, `sensitivity`,
`calibration` and the final analysis read the text-free copies, and `reproduce` prints the checks that need the text (the
real-dev error list and the error-category counts) as NOT RUN. Level 2 on the real notes, the EDA, the AI-panel packets and
the midterm decks need the text: rebuild it as above, or ask the team.

**Hardware used:** Apple M5 Max (128 GB unified memory), MLX and PyTorch MPS, shared by two job queues; failed runs,
restarts and recoveries are listed in [`docs/run_log.md`](docs/run_log.md).

## 8. Code and repository structure

```
ConsultTrace/
├── README.md                this file
├── LICENSE                  MIT (code)
├── requirements.txt         direct dependencies (requirements.lock: exact versions; environment.yml: conda)
├── .env.example             optional environment variables (no keys needed)
├── slides/                  proposal/, midterm/ (talk v4) and final/ — each as PPTX + PDF
├── paper/                   the written report: arXiv-style paper (ConsultTrace_paper.pdf), LaTeX source, generated numbers
├── src/consulttrace/        all the code (a Python package; table below)
├── scripts/                 one entry point per pipeline stage, the GPU queue runner and its queues (queues/), slide rendering
├── configs/                 knowledge base (kb/), models and pinned revisions, generation v1/v2, the registered comparisons
│                            (primary_comparisons.yaml), the final-analysis systems (final_analysis.yaml), real_dev folds
├── prompts/                 index of every prompt (README.md); panel/: the AI judges; llm_agents/: KB, screening, annotation
├── data/                    raw/, synthetic/ (v1, v2 pilots, panel validation), real/ (labels, panel, provenance), processed/
│                            — map and public/local rules: data/README.md
├── results/                 predictions/, metrics/ (midterm), final/ (final analysis, dev dry run, showcase), experiment_logs/,
│                            error_analysis/, stage2/, qa/
├── notebooks/               01_data_exploration, 02_baseline, 03_experiments (the registered final analysis); README.md
├── examples/                a hand-written demo note and the expected output of `consulttrace.predict` (inference example)
├── reports/                 eda/ (EDA report, public version, figures), results/ (midterm result figures)
├── visuals/                 README figures: visual abstract, pipeline, examples; result_figures/ (final figures); README.md (index)
├── docs/                    guidelines, panel protocol, research protocols v2 / v2.1, decisions log, run log, literature
│                            review, synthetic-data process, publication notes, final deck outline
├── logs/                    generation and experiment logs, the GPU queue logs (queue/), the pre-registration log,
│                            registration/ (hash manifests + OpenTimestamps proofs), test_label_reads.jsonl (the one test read)
├── reviews/                 data-quality checks (testing_agents/) and the agent reports of the final-milestone code (agent_reports/)
├── annotation_tool/         the offline human-annotation tools of the midterm plan (superseded by the AI panel; kept as record)
└── tests/                   unit tests (pytest)
```

Git-ignored and rebuilt on demand: `build/` (renders, smoke runs), `results/checkpoints/` (model weights),
`reports/eda/cache/`, the MTSamples CSV and every file with MTSamples text ([§4.3](#43-licences)).

**The code** (`src/consulttrace/`; run any module as `PYTHONPATH=src .venv/bin/python -m consulttrace.<package>.<module>`):

| Package | What it does | Entry points |
|---|---|---|
| `segment.py`, `kb.py` | statement segmentation shared by synthetic and real notes; knowledge-base loader and validator | `consulttrace.kb validate` |
| `predict.py` | inference: runs the frozen final systems (BERT, BERT-T1, LoRA seed ensembles at their frozen thresholds) on any note | `consulttrace.predict NOTE.txt` ([`examples/`](examples/)) |
| `gen/` | synthetic data: plan and splits, scenario sampler (labels first), versioned prompts (`note_v3`–`note_v5`), batched MLX generation, validation, cross-family audit, KB corrections, finalize, Stage-2 letters, data-v2 acceptance check (`v2_acceptance`) and public text-free copies (`public_v2`) | `scripts/generate_v1.sh`, `scripts/generate_v2.sh`, `scripts/audit_and_finalize_v{1,2}.sh` |
| `real/` | real notes: MTSamples de-duplication and segmentation, selection, silver labels, re-segmentation, the systems-freeze manifest, text-free copies, public versions of the reports | `consulttrace.real.mtsamples build`, `consulttrace.real.systems_freeze` |
| `panel/` | the AI judge panel: synthetic sample, prompts, packets, validation of answers, aggregation per round, statistics, transcripts, the open-weight cross-check (`open_weight_check`) | `docs/panel_protocol.md` §10 |
| `data/` | statement datasets (`build`); training sets of the ablations, tuning, S and D (`ablation`) | `consulttrace.data.build`, `consulttrace.data.ablation counts` |
| `distill/` | experiment D: the unlabelled pool and the teacher's pseudo-labels | `consulttrace.distill.pool`, `consulttrace.distill.labels` |
| `baselines/` | majority and rules R1/R2, TF-IDF + logistic regression, prompted LLMs (zero-, few-, real-dev-shot) | `consulttrace.baselines.run_classic`, `consulttrace.baselines.llm_prompt` |
| `models/` | Bio_ClinicalBERT (`bert_classifier`); Qwen2.5-1.5B + LoRA and its untrained twin (`lora_qwen`, float32 scoring) | [§5.1](#51-training) |
| `eval/` | metrics, evaluation, paired bootstrap, sensitivity analyses, the registered final analysis (`final_analysis`), the test lock (`test_lock`), post-hoc real_dev checks (`posthoc_dev`), latency, re-derivation of the midterm numbers (`reproduce`) | `consulttrace.eval.final_analysis`, `consulttrace.eval.reproduce` |
| `stage2/` | omission detection on the synthetic letters: matchers, LLM judge, metrics, report | `consulttrace.stage2.run` |
| `eda/` | the EDA, one module per objective | `consulttrace.eda.run_all` |
| `report/` | the final deck and its figures, the generated README blocks (`final_readme`), the paper's generated numbers (`paper_numbers`), notebook helpers, the midterm decks | [`src/consulttrace/report/README.md`](src/consulttrace/report/README.md), `scripts/build_paper.sh` |

`scripts/` holds the stage scripts (`generate_v1.sh` and its resume variants, `audit_and_finalize_v1.sh`,
`generate_v2.sh`, `audit_and_finalize_v2.sh`, `run_midterm_experiments.sh`, `run_after_chain.sh`, `run_bert_seeds.sh`,
`run_lora_seeds.sh`, `post_experiments.sh`), the GPU queue runner (`run_queue.py`, `queues/`), `render_slides.sh`,
`download_models.sh`, `build_paper.sh` (the paper), the annotation-tool builders and the QA sampler.

## 9. Team and contributions

| Member | Responsibilities in the completion plan (confirmed for v1 on 2026-11-30; `configs/midterm_plan.yaml`) | Contributions (midterm) |
|---|---|---|
| Danit Shifman Abukasis | blind human check of the real labels (superseded by the AI panel, D37); ablations; synthetic data v2; Stage 2 (omission detection) | co-author of the approved proposal; requested and reviewed the midterm revision and the publication clean-up (decisions D31–D36) |
| David Levin | dev gold labels (superseded by the AI panel, D37); model fixes (tuning); systems freeze, test gold labels (superseded, D37) and the registered final analysis; final talk and repository | co-author of the approved proposal; ran the AI-agent pipeline that produced the midterm code, data, experiments and v1 decks; checked the repository before publication |

The v2 plan (`configs/midterm_plan_v2.yaml`, new items marked †) was confirmed by both members on 2026-12-04.

Both members were to rate the blind check and label the gold sets (superseded by the AI panel, D37: no human label was
made); the owner of each task is accountable and the other member reviews.

AI assistance: the pipeline code, knowledge-base drafts, the literature-review draft, silver annotations, QA reviews and slide drafts were produced
with AI agents under the team's direction; later corrections to the decks and documentation were prepared with an AI
assistant (Claude Code). The team owns every decision and claim and is responsible for checking them
(see `docs/decisions_log.md`).

**Final milestone.** The team carried out the final-milestone work described in this README: the AI judge panel (protocol,
synthetic validation, the real_dev and real_test labels) that replaced the human labelling tasks above (D37; approved by
the instructor, D41); the registered amendments 2–6; the float32 scoring fix; the tuning grid, the look-alike, relabelling,
cross-fit and distillation experiments; the data-v2 cycle; Stage 2; the systems freeze and the registered final analysis
with its test lock; the notebooks; the final talk, the written report ([`paper/`](paper/)) and this README. The code licence (MIT) was confirmed by both members (D40). As at the midterm, code,
analyses and documentation were produced with AI agents under the team's direction (agent reports:
[`reviews/agent_reports/`](reviews/agent_reports/)); the panel's judges are themselves AI agents ([§4.4](#44-reference-labels-of-the-real-notes-the-ai-judge-panel)).

## 10. Limitations

* **Reference labels are AI-made, and the decisions depend on them.** Five judges of one base model: correlated errors, no
  human ground truth for the real notes; the synthetic check had no registered acceptance threshold and its construction
  labels come from a knowledge base drafted with the same model family; agreement (κ, consensus) measures
  self-consistency, not accuracy; panel–silver agreement is partly an upper bound (same family). With the silver labels
  and thresholds re-chosen on them every registered decision changes (P1 A better, P2 B better, P3 not significant; with
  the real-dev thresholds kept, P2 and P3 change; [§6.2](#62-the-registered-primary-comparisons)), so the reference standard matters as much as the effects. The registered optional open-weight panel check
  (Mistral-Small-3.2-24B, real_dev, after the freeze) agrees with these labels only moderately (binary κ 0.674; 26 of the
  39 CRITICAL statements in common; [`panel_open_weight_check.md`](results/final/panel_open_weight_check.md)). The judges were instructed to open only their prompt and
  packet; this was not technically enforced or audited. The judges ran on a cloud LLM (Claude via GitHub Copilot) over
  the MTSamples text; every evaluated model ran locally
  ([§4.4](#44-reference-labels-of-the-real-notes-the-ai-judge-panel)).
* **Small real evaluation set.** 60 test notes and few action items per note give wide intervals; "no significant
  difference detected" is not equivalence.
* **Test notes reused.** The final analysis is the second, disclosed use of the 60 test notes, and the labelling
  conventions were informed by all 80 notes (D22); results are confirmatory only for the three registered primaries.
  P3 was registered after the midterm had shown the same direction on these notes (an unmatched BERT ablation, silver
  labels, ΔF2 −0.087): the final P3 is a replication on reused data, not an independent confirmation
  ([§6.8](#68-midterm-results-silver-labels)).
* **Limited target-domain calibration, and uncertainty outside the intervals.** The main operating points use thresholds
  fitted on 20 real_dev notes (39 action items), which are in-sample on real_dev and may not transfer (real_dev F2 exceeds
  real_test F2 for 25 of the 26 distinct systems, median +0.11, the prompted LLMs included); the synthetic-dev thresholds
  are reported next to them. The bootstrap intervals hold the seeds and these thresholds fixed; single-seed F2 of the v1
  systems varies by about 0.1, the P3 arm runs more (one with-arm run diverged; no run-health rule was registered).
* **Synthetic-to-real gap.** The synthetic notes are easy to tell from real ones (§4.1); their quality checks are LLM-based
  and partly made by the model family that wrote the knowledge base; a few percent of notes carry generation noise.
* **MTSamples is not a hospital sample.** Curated, transcribed sample notes; some specialties are nearly absent; the
  annotated set is all that exists (no fresh holdout). MTSamples is public web text, so the prompted LLMs and the AI judges
  may have seen these notes in pretraining.
* **F2 at low prevalence.** With about 4% action items, F2 separates systems poorly: at the midterm a rule flagging every
  plan-section statement reached F2 0.516 on these notes (silver labels), about the level of the trained BERT; false alarms
  per note carry much of the practical difference ([§6.1](#61-every-system-on-the-evaluation-split)).
* **CRITICAL is a protocol definition**, not a clinical severity rating; the system is a research prototype, not for
  clinical use.
* **Stage 2 is synthetic only**: LLM-written letters with labels by construction, filtered by a lexical check.

## 11. Acknowledgements and citation

Real notes: **MTSamples.com** (https://www.mtsamples.com), transcribed medical sample reports shared for educational
purposes, used via the Hugging Face mirror `harishnair04/mtsamples`; we thank its maintainers. We use open-weight models by
Google (Gemma), OpenAI (gpt-oss), Alibaba (Qwen), Meta (Llama 3.3), Mistral AI and the authors of Bio_ClinicalBERT
(Alsentzer et al., 2019) and all-mpnet-base-v2; and the libraries MLX / `mlx_lm`, PyTorch, Hugging Face Transformers and
scikit-learn. Course: LLM & Its Applications, Bar-Ilan University, lecturer A. Apartsin.

```bibtex
@misc{consulttrace2026,
  title  = {ConsultTrace: finding the post-discharge action items in specialist consultation notes},
  author = {Shifman Abukasis, Danit and Levin, David},
  year   = {2026},
  note   = {Course project, LLM \& Its Applications, Bar-Ilan University},
  url    = {https://github.com/DanitShifmanAbukasis/ConsultTrace}
}
```

## 12. Course submission checklist

| Checklist item (course GitHub guide) | Where |
|---|---|
| Meaningful name and a one-line description | title and the quote under it |
| Logical structure (src, data, notebooks, results, slides, README) | [§8](#8-code-and-repository-structure) |
| Motivation, problem statement, visual abstract | [§1](#1-motivation), [§2](#2-problem-statement), [top](#headline-results) and [§3](#3-visual-abstract) |
| Every dataset documented (source, licence, size, splits, access) | [§4](#4-datasets-and-data-generation), [`data/README.md`](data/README.md) |
| Models and pipeline, with a diagram | [§5](#5-models-and-pipeline) |
| Training and evaluation reproducible with exact commands | [§5.1](#51-training), [§5.2](#52-evaluation-and-metrics), [§7](#7-reproducibility) |
| Result tables match the slides and the result files | generated blocks of [§6](#6-results-interpretation-and-improvement) (`final_readme --check`); the deck reads the same files |
| Concrete examples (data, input/output, errors) | [§6.11](#611-concrete-examples) |
| No secrets; `.env.example` provided | no keys are needed ([§7](#7-reproducibility)); [`.env.example`](.env.example) |
| Proposal, midterm and final slides in PPT and PDF | [`slides/`](slides/) |
| Written report (graduate requirement: arXiv-style mini-paper) | [`paper/ConsultTrace_paper.pdf`](paper/ConsultTrace_paper.pdf); its numbers are generated from the same result files (`paper_numbers --check`) |
| Notebooks run top to bottom | [`notebooks/`](notebooks/) 01–03, executed on the committed files ([§7](#7-reproducibility)) |
