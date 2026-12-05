# ConsultTrace — keeping specialist recommendations in hospital discharge letters

**ConsultTrace** trains and evaluates models that find the **post-discharge action items** in a hospital specialist's
consultation note — the recommendations the discharge letter must pass on to the primary-care physician (PCP) — and
tell them apart from **look-alike statements** that are not post-discharge action items (recurring history, ruled-out
diagnoses, treatments already given, in-hospital-only plans). Look-alikes are excluded from the action-item list only;
they may still be medically relevant and belong elsewhere in a discharge letter. Training data is synthetic and
controlled (labels planted before the text exists); evaluation includes 80 real MTSamples consultation notes.

> **CRITICAL** denotes an actionable post-discharge recommendation under our annotation protocol
> ([`docs/annotation_guidelines.md`](docs/annotation_guidelines.md)), rather than a clinically validated severity
> assessment. The trained models solve a **binary** task (CRITICAL vs not); the six-category taxonomy is used to generate
> the data and to analyse errors — no six-class model has been trained.

*Course: LLM & Its Applications, Bar-Ilan University (lecturer: A. Apartsin). Team: Danit Shifman Abukasis, David Levin.
Status: **midterm** — datasets built, EDA done, baselines and two fine-tuned models evaluated on
real notes against **silver (LLM) labels**; independent human annotation is pending and is the main remaining priority.
All real-note results are exploratory (see [§5.3](#53-test-set-independence-and-label-provenance)).*

## Main results at a glance

<!-- GLANCE_START -->
*Exploratory: real labels are silver (LLM annotators, independent human annotation pending), the real test set has 60 notes and was already scored during development. Generated from the result files by `consulttrace.report.readme_tables`.*

- **Data:** 1,779 synthetic consultation notes (59,055 statements; labels planted before the text was written) for training and controlled tests; 80 real MTSamples notes (4,592 statements): 20 dev, 60 test.
- **Real test F2** (primary metric, 60 notes): gpt-oss-120B zero-shot 0.67 · Qwen-1.5B + LoRA 0.64 · Llama-70B zero-shot 0.61 · R1: plan-section rule 0.52 · Qwen-1.5B zero-shot yes/no 0.51 · TF-IDF + logistic regr. 0.48 · Bio_ClinicalBERT (110M) 0.46.
- **Registered comparison — Same Qwen2.5-1.5B, trained on our synthetic notes vs untrained:** F2 0.51 → 0.64 (untrained → trained), ΔF2 +0.13 [+0.05, +0.22] (97.5% CI) → higher F2 for the trained model at the real-dev threshold; seed- and threshold-dependent: other seeds +0.07 / +0.04, synthetic-dev thresholds -0.01.
- **Registered comparison — Trained Bio_ClinicalBERT vs prompted Llama-3.3-70B:** F2 0.46 vs 0.61 (BERT vs Llama), ΔF2 -0.15 [-0.25, -0.05] (97.5% CI) → prompted Llama-70B better; other seeds -0.12 / -0.07.
- **Answer so far:** fine-tuning improves the small Qwen's ranking (PR-AUC, all 3 seeds) and its F2 at real-dev-calibrated thresholds; the size of the F2 gain depends on the seed and the threshold source; no trained model beats the large prompted LLMs — no significant difference was detected between the fine-tuned Qwen and gpt-oss-120B or Llama-70B (exploratory; not evidence of equivalence); look-alikes in training: the hypothesis is not supported at the real-dev operating point (BERT ΔF2 -0.09), but the result is threshold-dependent and the ablation is not size- or class-matched (exploratory).
- **Synthetic → real gap:** F2 on synthetic test notes vs real test notes — Bio_ClinicalBERT (110M) 0.96 → 0.46; Qwen-1.5B + LoRA 0.97 → 0.64.
- **Main error** (20 real dev notes, the four registered systems): in-hospital plans flagged as critical — 131 of 275 false alarms. Part of the reason: synthetic look-alikes carry timing words that real notes lack (EDA); data v2 writes real-style in-hospital look-alikes without them.
<!-- GLANCE_END -->

Tables, intervals and caveats: [§6](#6-results-midterm-exploratory-silver-labels) · the talk: [`slides/midterm/`](slides/midterm/).

## Where to find what

| To … | open |
|---|---|
| see the project proposal | [`slides/proposal/ConsultTrace_Project_Proposal.pptx`](slides/proposal/ConsultTrace_Project_Proposal.pptx) · [PDF](slides/proposal/ConsultTrace_Project_Proposal.pdf) |
| see the midterm talk (18 slides + 5 hidden backups) | [`slides/midterm/ConsultTrace_Midterm_short_v4.pptx`](slides/midterm/ConsultTrace_Midterm_short_v4.pptx) · [PDF](slides/midterm/ConsultTrace_Midterm_short_v4.pdf) |
| read the prospective research protocol for the final stage | [`docs/research_protocol_v2.md`](docs/research_protocol_v2.md) |
| read the exploratory data analysis (8 objectives, interpreted) | [`reports/eda/EDA_report_public.html`](reports/eda/EDA_report_public.html) (self-contained; download to view; public version: MTSamples quotations and the ids of blind-check and test statements withheld) · [`reports/eda/README.md`](reports/eda/README.md) (the same report, rendered by GitHub) |
| check a result number | [`results/metrics/summary.csv`](results/metrics/summary.csv) and [`results/metrics/`](results/metrics/) (one JSON per system, `comparisons_real_test.json`, `sensitivity_real_test.json`); figures in [`reports/results/figures/`](reports/results/figures/) |
| read the error analysis (real dev notes only) | [`results/error_analysis/error_analysis_public.md`](results/error_analysis/error_analysis_public.md) (public version, as above) |
| see the previous work (14 papers compared) | [`docs/literature_review.md`](docs/literature_review.md), [`docs/literature_table.csv`](docs/literature_table.csv) |
| see how the synthetic data was made (the course's 13 steps) | [`docs/synthetic_data_process.md`](docs/synthetic_data_process.md), [`docs/generator_pilot.md`](docs/generator_pilot.md) |
| read the labelling rules | [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md) (v1.2.1) |
| know why a decision was taken | [`docs/decisions_log.md`](docs/decisions_log.md) (D1–D30) |
| see what failed, and every change after the first results | [`docs/run_log.md`](docs/run_log.md) |
| run the human checks of the labels (offline HTML tools) | [`annotation_tool/`](annotation_tool/) ([quickstart](annotation_tool/human_annotation_quickstart.md), [full workflow](annotation_tool/README.md)) |
| see the quality checks of the synthetic labels and the knowledge base | [`reviews/README.md`](reviews/README.md) |
| read every prompt and LLM-agent instruction behind the data, labels and results | [`prompts/README.md`](prompts/README.md) |
| see what this public repository leaves out, and why (MTSamples text, pending human labels) | [`docs/publication_notes.md`](docs/publication_notes.md) |
| re-run or re-check the numbers | [§7](#7-reproducing-everything) |
| find a piece of code | [§8](#8-code-and-repository-structure) |

## 1. Motivation

During an admission, specialists (cardiology, nephrology, …) write consultation notes. Their recommendations reach
the family doctor only through the discharge letter. Letters written under time pressure — or drafted by an LLM — can
drop a critical recommendation ("start apixaban 5 mg twice daily", "repeat echo in 3 months") while copying in
history that looks similar. Consultation notes are noisy: in our 80 real notes, in-hospital orders outnumber
post-discharge recommendations (246 vs 151 statements), so "take the Recommendations section" is not enough.

## 2. Problem statement

* **Input:** one consultation note, segmented into statements (sentences / list items).
* **Output (what the models predict):** for every statement, `CRITICAL` or not — a **binary** decision. `CRITICAL` = an
  actionable post-discharge recommendation under our annotation protocol (not a clinical severity rating).
* **Annotation taxonomy (what the data carry):** `CRITICAL` (6 subtypes) or a non-critical type `HISTORY`, `RULED_OUT`,
  `DONE_INPATIENT`, `INPATIENT_PLAN`, `OTHER`. The taxonomy drives data generation and error analysis; no six-class model
  has been trained.
* **Primary metric:** F2 of `CRITICAL` statements — a recall-weighted F-score (β = 2): misses are penalised more than false alarms, but flagging everything does not win. Recall (with a 95% note-level bootstrap CI) is always reported next to it, plus precision, F1 and false positives per note (every non-critical statement flagged, `OTHER` included) and by look-alike type. The two primary comparisons were pre-registered (D21).
* **Research question:** does training on synthetic notes with look-alike distractors improve extraction from
  **real** notes beyond prompted off-the-shelf LLMs?
* **Stage 2 (optional extension, as in the approved proposal):** given notes + a discharge letter, label each critical
  recommendation `PRESERVED`/`OMITTED`. Pilot only: 500 synthetic letters written, 359 pass an automatic lexical/number
  check (143 source notes with both the complete and the omission variant passing); the check is not a semantic or
  clinical validation (`data/synthetic/v1/letters/`). Detectors run only if Stage 1 is on schedule.

| Statement (constructed example) | Label (annotation taxonomy) |
|---|---|
| "Start apixaban 5 mg twice daily; repeat echocardiogram in 3 months." | CRITICAL |
| "Known hypertension, treated with amlodipine for 10 years." | HISTORY |
| "Pulmonary embolism ruled out by CT angiography." | RULED_OUT |
| "Received IV furosemide 40 mg on admission." | DONE_INPATIENT |
| "Repeat troponin in 6 hours; continue telemetry." | INPATIENT_PLAN |

## 3. Visual abstract

![Visual abstract](visuals/visual_abstract_v2.png)

## 4. Datasets

<!-- DATASET_TABLE_START -->
| Split | Notes | Statements | CRITICAL | Used for |
|---|---|---|---|---|
| Synthetic train | 1,137 | 37,409 | 3,746 (10.0%) | training (6 specialties, 72 archetypes) |
| Synthetic dev | 190 | 6,224 | 608 (9.8%) | model selection and thresholds |
| Synthetic test (unseen archetypes) | 197 | 6,252 | 649 (10.4%) | test: archetypes never trained on |
| Held-out writer (Qwen3.6) | 114 | 4,698 | 393 (8.4%) | test: notes by a writer model not used for the training notes |
| Held-out specialties | 141 | 4,472 | 481 (10.8%) | test: infectious disease + psychiatry, never trained on |
| Real dev (MTSamples, silver labels) | 20 | 1,256 | 36 (2.9%) | thresholds, decisions, error analysis |
| Real test (MTSamples, silver labels) | 60 | 3,336 | 115 (3.4%) | the research question (scored only) |
<!-- DATASET_TABLE_END -->

One statement (a sentence or list item) is one example. The target is `CRITICAL` vs not; the look-alike type is kept for the
analysis. Labels: `CRITICAL` (6 subtypes: new drug, drug change, follow-up test, follow-up visit, monitoring, restriction) ·
`HISTORY` · `RULED_OUT` · `DONE_INPATIENT` · `INPATIENT_PLAN` · `OTHER` (definitions:
[`docs/annotation_guidelines.md`](docs/annotation_guidelines.md)). No duplicate notes and no missing labels; 2.7% of synthetic statements (1,580) and 6 real ones lie outside any recognised
section (EDA objective 1).

### 4.1 Synthetic consultation notes (v1)
* **Generation method** (synthetic-data guide steps 1–13): a clinical knowledge base (`configs/kb/`, 116 archetypes
  over 8 specialties, 1,001 critical and 1,654 distractor facts) → controlled scenario sampler (2–4 critical items,
  3–6 look-alike distractors with ≥1 entity-matched pair; note format, placement, phrasing, length and abbreviation
  density sampled per note) → local LLM writes the note (prompt `note_v3`) → deterministic validation → cross-family
  audit → statement dataset. Every prompt, seed, model and raw output is stored in `data/synthetic/v1/raw/`.
* **Generators:** Gemma-4-26B-A4B and gpt-oss-120b (training families), Qwen3.6-35B-A3B (held-out test family).
* **Splits (fixed before generation, archetype-disjoint):** train / dev / test_id (6 training specialties), test_ood_generator
  (Qwen3.6 on test archetypes), test_ood_specialty (infectious disease, psychiatry). Sizes: the table above
  (`data/processed/dataset_summary.json`).
* **Quality checks:** item sentence found verbatim (or ≥0.88 similar) once or twice (both occurrences labelled); aligned
  to one statement; ≤3 attempts; numbers of the structured item are *recorded* per note (`checks.facts_kept`) but not
  enforced (an internal review found that about 6% of passing notes drop at least one number); cross-family audit for label faithfulness and unplanted
  recommendations (contaminating sentences deleted, ≤2/note; label disagreements flagged, not removed — D23); clinical
  audit of the KB by an LLM QA agent (Claude Opus 5.5 — the model that wrote the KB and labels the real notes; 89 KB items
  relabelled, D18); blind review of a stratified 60-note sample by two LLM agents of the same model, 30 notes each, who then
  adjudicated their own disagreements after seeing the key (`reviews/testing_agents/qa_synthetic_review.md`).
* **What the QA numbers do and do not show** (60 notes, 1,948 statements; LLM-based estimates, not independently
  established accuracy):

  | Dimension | LLM-based QA estimate |
  |---|---|
  | Binary label consistency (CRITICAL vs not) | 11 label errors = 0.56% [0.3%, 1.0%]; 9 of 60 notes have ≥ 1; 30 blind disagreements (1.5%) before adjudication; planted labels 0/462 wrong |
  | Fine-grained (six-category) label consistency | 101 type errors = 5.2% [4.3%, 6.3%] |
  | Clinical realism | mean 2.95 / 5; clinical errors in 34 of 60 notes |
  | Internal consistency | contradictions in 15 of 60 notes |
  | Factual consistency with the planned scenario | `checks.facts_kept` is false in 93 of the 1,779 kept notes: at least one number of a planned item was dropped or garbled in the written sentence (112 of 13,271 items). This lowers fidelity to the scenario; it does not by itself make the label wrong, because the label is attached to the sentence actually written |
  | Human verification | **pending** — a human read of the same 15 notes by both members is prepared (`annotation_tool/`) |

  The same model (Claude Opus 5.5) wrote the KB, audited it, labelled the real notes, reviewed the synthetic labels and
  categorised the errors, so these checks are not independent of the data they check; two calls of one model are not two
  independent annotators. The data are for research on recommendation extraction, not for clinical use.
* **Example** (an actual dev note; left = what the sampler fixed, right = where each item landed):
  ![Synthetic example](visuals/example_synthetic_note.png)
* **Licence:** not yet decided — see §4.3 (the synthetic data derive from a Claude-written knowledge base and open-weight
  generators; the terms that apply are summarised in §4.3).

### 4.2 Real notes (MTSamples)
* **Source:** MTSamples transcription samples via the Hugging Face mirror `harishnair04/mtsamples`
  (`data/raw/mtsamples/mtsamples.csv`, SHA-256 `a92cb785…234612d4`, full hash in `data/raw/mtsamples/SHA256SUMS`); public sample notes, educational use.
* **Selection:** 4,999 rows → 4,966 with text → 2,357 unique texts (cross-category duplicates removed) → 322
  consult-like → 200 with ≥2 plan statements → 198 after a 150–2,000-word filter → 80 consult-type notes: 69 specialist
  consults + 11 admission H&Ps; 72 inpatient, 6 emergency department, 2 unclear; screened "yes" 58, "maybe" 22 (each
  candidate screened once by one of two LLM agents, 99 + 99; no double screening). 20 dev / 60 test, stratified. The primary
  comparisons are also reported on the "yes" notes only (pre-registered sensitivity analysis, D25).
* **Labels:** 4,592 statements; annotators A and B (blind, guidelines v1.1) → adjudication with rules v1.2 → "silver".
  Cohen's κ (A vs B, 4,559 statements before a segmentation fix): 0.96 (6-way), 0.96 (binary). Both annotators are LLM
  instances of the same model, so κ measures **LLM self-consistency**, not human agreement. Adjudication with rules
  v1.2 changed 28 labels both annotators had agreed on (23 to CRITICAL, mostly rule A1: drugs started in hospital that
  continue) — `data/real/annotation/agreement_vs_final.json`. **No human has checked these labels yet** (independent human
  annotation is pending): a blind human check of 10 real dev notes is planned before the midterm talk, in a label-free
  file; those blind labels become the 10 notes' gold. Gold labels for the rest come from the label-free **gold tool** (`annotation_tool/`): no pre-labels or
  silver hints, only each note's gold set — plan, impression, recommendation, assessment and medication sections; every
  statement that silver, A or B labelled other than OTHER/HISTORY, flagged uncertain, or on which A and B disagree; every
  statement a frozen system flags CRITICAL (so a system's false alarms can be overturned); and a seeded ~10% random
  sample of the rest (decoys, which also estimate silver's misses outside the set). Dev: 514 of 1,256 statements
  (version `5b2a933b3f`); test ≈ 1,359 of 3,336, fixed at the systems freeze. 25 notes are double-labelled (the 10
  blind-check notes + 15 test notes) for human–human κ. Dev first (week 10); the 60 test notes reach the raters only
  after every system is frozen (≈ Jan 9), then the registered final analysis scores them once (D30).
* **Label provenance terms used in this repository:** *synthetic construction labels* (planted before the text, plus
  rule-based defaults and the KB/audit relabels); *silver* (LLM annotators + LLM adjudicator); *human-verified* (checked by a
  team member); *gold* (fully human-annotated); *hybrid gold–silver* (human labels on part of the statements, silver on the
  rest). Under the current protocol, statements outside a note's gold set keep their silver label
  (`source: silver_outside_gold_set`, `src/consulttrace/real/finalize_labels.py`): about 1,359 of the 3,336 test statements
  would be human-labelled and about 1,977 would stay silver, so the final test set would be a **partially
  human-verified (hybrid gold–silver) benchmark**, not a fully human-annotated gold set. Full human annotation of the 60
  test notes is the preferred option if the timeline allows (`docs/research_protocol_v2.md`).
* **Before / after preprocessing** (a real dev note; text: MTSamples, https://www.mtsamples.com, shared for educational purposes):
  ![Real note before/after](visuals/example_real_note_before_after.png)
* **Limitations:** MTSamples are curated sample notes, not a random hospital sample; 60 test notes → wide CIs;
  pulmonology is nearly absent among real inpatient consults; 39 of the 80 notes come from specialties outside the six
  training specialties (19 held-out, 20 other) → results are reported per specialty group.

### 4.3 Licences

| Asset | Licence / terms |
|---|---|
| Code in this repository | **not chosen yet** — a team decision |
| Synthetic notes and letters (`data/synthetic/`) | **not decided yet**: written by the open-weight models below from a knowledge base written by Claude Opus 5.5. Anthropic's terms assign outputs to the user, but its Usage Policy restricts using outputs to train AI models without prior authorization — whether that covers this indirect use is an open question for the team |
| MTSamples (`data/raw/mtsamples/`, `data/real/`) | public sample transcriptions. The site lets users "print, share, or link to these sample reports for educational purposes", with credit and a link to https://www.mtsamples.com (re-checked on 2026-12-01 in the Internet Archive capture of 2026-10-30; the live site refuses scripted access). The wording in force until late 2025 also allowed "distribute" on condition of notifying the site; the current wording neither allows nor forbids republishing the reports or using them as a dataset. **Credit:** real notes from MTSamples.com (https://www.mtsamples.com), via the Hugging Face mirror `harishnair04/mtsamples` (tagged apache-2.0 by its uploader; the Kaggle copy is tagged CC0 — uploaders' labels, not the site's). The raw CSV and the corpus built from it are not committed (`.gitignore`; rebuild commands and SHA-256 in §7). **Whether the 80 notes, their statements and labels in `data/real/` (and every file that repeats their text) may be published is unresolved:** the proposed public release leaves them out and ships rebuild scripts, note ids and hashes instead (`data/real/SHA256SUMS_excluded`); reports that quote the real notes are published as public versions with the quotations withheld (`docs/publication_notes.md`) |
| Gemma-4-26B-A4B (generator, auditor) | apache-2.0 on the model card, which links the Gemma 4 licence |
| gpt-oss-120b (generator, auditor, baseline) | apache-2.0 |
| Qwen3.6-35B-A3B (held-out generator), Qwen2.5-1.5B-Instruct (baseline + LoRA) | apache-2.0 |
| Llama-3.3-70B-Instruct (baseline) | Llama 3.3 Community License (acceptable-use policy applies). Used only as a prompted baseline: its outputs trained no model (a distributed model trained on Llama outputs would need "Llama" at the start of its name) |
| Bio_ClinicalBERT | MIT (keep the copyright notice if weights are ever redistributed; none are) · all-mpnet-base-v2 (EDA embeddings): apache-2.0 |
| Claude Opus 5.5 (KB, QA, silver labels, error categories) | Anthropic terms: outputs are assigned to the user; the Usage Policy needs prior authorization to "use outputs to train an AI model" — see the synthetic-data row |
| Pilot only: Nemotron-3.5 (other / OpenMDW-1.1), GLM-4.7-Flash (MIT) | — |

## 5. Models and pipeline

![Pipeline: synthetic notes train the models; real notes are never trained on](visuals/pipeline.png)

*Top: synthetic notes, whose labels are fixed by a scenario sampler before an LLM writes the text. Middle: real MTSamples notes,
never trained on (20 dev notes set the cut-offs; 60 test notes are scored). Bottom: every system classifies the same statements; thresholds are set on dev data, never on test data.*

| System | Type | Notes |
|---|---|---|
| Majority class | trivial | always "not critical" |
| R1 Recommendations/Plan section | rule | the proposal's "Recommendations section" baseline |
| R2 section + ConText-style cues | rule | action / post-discharge / history / negation / done / in-hospital cues |
| TF-IDF + logistic regression | trained | word 1–2 + char 3–5 grams + section token; C by dev PR-AUC |
| Prompted LLMs | zero/few-shot | Llama-3.3-70B, gpt-oss-120b (real only), Qwen2.5-1.5B; numbered statements → JSON |
| Bio_ClinicalBERT | fine-tuned | statement + section ⟂ neighbours; class-weighted CE; best epoch by dev PR-AUC |
| Qwen2.5-1.5B + LoRA | fine-tuned | same context as a yes/no question; score = P(yes); rank-8 LoRA, 1 epoch (preliminary) |
| Qwen2.5-1.5B yes/no score | zero-shot | the same model, prompt and scoring **without** training — the matched control for the research question |
| Ablations | — | TF-IDF and Bio_ClinicalBERT trained **without** the planted distractor statements |

### 5.1 Training setup

| | Bio_ClinicalBERT (110M) | Qwen2.5-1.5B + LoRA | TF-IDF + logistic regression |
|---|---|---|---|
| Initialisation | `emilyalsentzer/Bio_ClinicalBERT` | `mlx-community/Qwen2.5-1.5B-Instruct-bf16`, frozen; LoRA adapters trained | from scratch |
| Input per statement | `[CLS] section \| statement [SEP] previous … next [SEP]`, ≤ 160 tokens | the same context as a yes/no question in the chat template; score = P(yes) | word 1–2 + character 3–5 grams + section token |
| Training data | synthetic train: 37,409 statements (3,746 critical) | every critical statement, every planted look-alike and a seeded 25% of the rest (16,014 examples) | synthetic train |
| Optimiser, learning rate | AdamW (weight decay 0.01), 2e-5, linear schedule with 10% warm-up | Adam (mlx_lm default), 1e-4; rank 8, scale 20, dropout 0, top 16 layers, prompt masked | L2-regularised, class-balanced |
| Batch size, epochs | 32, 3 | 16, 1 (1,001 iterations) | — |
| Loss | class-weighted cross-entropy | next-token loss on the answer | log loss |
| Model selection | best epoch by synthetic-dev PR-AUC | one epoch, fixed; validation loss on 800 synthetic-dev statements | C ∈ {0.3, 1, 3, 10} by synthetic-dev PR-AUC (C = 3) |
| Seeds | 13 (registered run), 14, 15 | 13 (registered run), 14, 15 | — |
| Hardware | Apple M5 Max, PyTorch MPS (the registered checkpoint was scored on CPU; `docs/run_log.md`) | Apple M5 Max, MLX (≈ 30 min) | CPU |

Configurations, thresholds and training curves: `results/experiment_logs/<system>.json` and `results/predictions/<system>/config.json`.
Exact commands (all of them, in order: `bash scripts/run_midterm_experiments.sh`):

```bash
PYTHONPATH=src .venv/bin/python -m consulttrace.baselines.run_classic                       # majority, R1, R2, TF-IDF + LR
PYTHONPATH=src .venv/bin/python -m consulttrace.models.bert_classifier --name bioclinicalbert --epochs 3 --seed 13
PYTHONPATH=src .venv/bin/python -u -m consulttrace.models.lora_qwen --name qwen2.5-1.5b_lora --epochs 1 --seed 13
PYTHONPATH=src .venv/bin/python -u -m consulttrace.models.lora_qwen --name qwen2.5-1.5b_yesno_zero --no-adapter   # untrained twin
```

### 5.2 Evaluation

* **Test sets.** Synthetic: unseen archetypes, a held-out writer model and two held-out specialties; the results table compares
  every system on the same seeded 60-note sample per split (the large LLMs' budget; full-split metrics of the other systems
  are in the metrics files). Real: the 60 MTSamples test notes (silver labels); the 20 real dev
  notes set thresholds and carry the error analysis; test errors are never read.
* **Metrics.** F2 of `CRITICAL` (primary; β = 2), recall with a 95% note-level bootstrap CI (1,000 resamples), precision, F1,
  false positives per note and by look-alike type, share of notes fully captured.
* **Thresholds.** Max-F2 on dev — synthetic dev, or the 20 real dev notes for the "@realdev" systems — never on test; prompted
  LLMs answer directly. The "@realdev" setting uses 20 silver-labelled real notes for calibration, so the main results are
  synthetic training *plus limited target-domain calibration*, not zero-shot transfer; with synthetic-dev thresholds the
  fine-tuning gain disappears (backup slides).
* **Comparisons.** Note-level paired bootstrap (2,000 resamples). Two primary comparisons were registered before any result of
  the compared systems ([`configs/primary_comparisons.yaml`](configs/primary_comparisons.yaml),
  [`logs/preregistration.log`](logs/preregistration.log)) and use Bonferroni 97.5% intervals; all others are exploratory (95%).
* **Error analysis and human evaluation.** Every real-dev error of the four registered systems, grouped by fixed rules and an
  LLM agent ([`results/error_analysis/`](results/error_analysis/)). Independent human annotation is pending: a blind check of
  10 dev notes and a read of 15 synthetic notes by both members, then gold labels
  ([`annotation_tool/human_annotation_quickstart.md`](annotation_tool/human_annotation_quickstart.md)).
* **Commands.** `python -m consulttrace.eval.evaluate --models …` (→ `results/metrics/<system>.json`, `summary.csv`),
  `python -m consulttrace.eval.compare --split real_test --pairs A:B …`, `python -m consulttrace.eval.sensitivity`; or
  re-derive every reported number at once with `python -m consulttrace.eval.reproduce` (§7).

### 5.3 Test-set independence and label provenance

No direct train–test record overlap was identified (the real notes are never trained on; synthetic splits are
archetype-disjoint). However, the annotation conventions (guidelines v1.2, incl. rule A1) were informed by the full
real-note collection, test notes included, and carried into the synthetic training labels (decision D22); and the current
60 test notes have already been evaluated during development (and one completion-plan change was first written with test
numbers in view, D29). We therefore treat all midterm results on the real notes as **exploratory**. Every real-note number
is measured against silver (LLM) labels. Planned remedies (`docs/research_protocol_v2.md`): freeze the annotation protocol
and the primary comparisons before further experiments, select models and thresholds on dev data only, use a fresh holdout
if one becomes available (MTSamples has no further consult-type notes, D30), and otherwise report the reuse of the test set
as a limitation.

**Model input → output** (the systems, and one real dev statement through Bio_ClinicalBERT and the prompted Llama-70B;
midterm talk, slide 10; statement text: MTSamples, https://www.mtsamples.com):
![Model input and output](visuals/example_input_output.png)

## 6. Results (midterm, exploratory; silver labels)

<!-- RESULTS_TABLE_START -->
| System | Synthetic test R / P | Held-out writer R / P | Held-out specialties R / P | **Real test F2** | Real recall [95% CI] | Real P | FP / note |
|---|---|---|---|---|---|---|---|
| Majority class (never critical) | 0.00 / — | 0.00 / — | 0.00 / — | **0.00** | 0.00 [0.00–0.00] | — | 0.0 |
| R1: plan-section rule | 0.89 / 0.40 | 0.85 / 0.35 | 0.87 / 0.44 | **0.52** | 0.82 [0.71–0.92] | 0.21 | 5.9 |
| R2: section + cue rule | 0.87 / 0.47 | 0.85 / 0.39 | 0.76 / 0.45 | **0.47** | 0.66 [0.55–0.78] | 0.21 | 4.7 |
| Qwen-1.5B zero-shot (JSON) | 0.73 / 0.41 | 0.72 / 0.49 | 0.72 / 0.44 | **0.29** | 0.53 [0.38–0.70] | 0.10 | 8.8 |
| Qwen-1.5B few-shot (JSON) | 0.35 / 0.45 | 0.37 / 0.46 | 0.45 / 0.43 | **0.13** | 0.14 [0.06–0.25] | 0.10 | 2.4 |
| Qwen-1.5B zero-shot yes/no | 0.83 / 0.51 | 0.87 / 0.49 | 0.80 / 0.51 | **0.51** | 0.77 [0.66–0.88] | 0.22 | 5.3 |
| Llama-70B zero-shot | 0.88 / 0.94 | 0.87 / 0.93 | 0.82 / 0.95 | **0.61** | 0.61 [0.49–0.73] | 0.62 | 0.7 |
| Llama-70B few-shot | 0.85 / 0.91 | 0.85 / 0.94 | 0.77 / 0.93 | **0.62** | 0.67 [0.55–0.78] | 0.49 | 1.4 |
| Llama-70B + our rules | n/a | n/a | n/a | **0.59** | 0.58 [0.46–0.70] | 0.61 | 0.7 |
| gpt-oss-120B zero-shot | n/a | n/a | n/a | **0.67** | 0.68 [0.57–0.78] | 0.63 | 0.8 |
| TF-IDF + logistic regr. | 0.94 / 0.90 | 0.95 / 0.89 | 0.92 / 0.87 | **0.48** | 0.61 [0.50–0.72] | 0.26 | 3.2 |
| TF-IDF + LR, no look-alikes | 0.93 / 0.75 | 0.95 / 0.77 | 0.92 / 0.75 | **0.50** | 0.66 [0.56–0.77] | 0.26 | 3.6 |
| Qwen-1.5B + LoRA | 0.97 / 0.97 | 0.97 / 0.95 | 0.91 / 0.93 | **0.64** | 0.85 [0.77–0.93] | 0.32 | 3.5 |
| Bio_ClinicalBERT (110M) | 0.97 / 0.92 | 0.99 / 0.90 | 0.98 / 0.81 | **0.46** | 0.63 [0.51–0.76] | 0.22 | 4.3 |
| BERT, no look-alikes | 0.91 / 0.88 | 0.96 / 0.88 | 0.92 / 0.84 | **0.55** | 0.70 [0.59–0.82] | 0.29 | 3.3 |

Primary metric: F2 of CRITICAL on the real test notes (a recall-weighted F-score, β = 2). R / P = recall / precision of CRITICAL statements. FP / note = false alarms per note (any non-critical statement flagged, OTHER included). Real labels are silver (see §4.2). Trained systems use synthetic train only; the real columns use thresholds from the 20 silver-labelled real dev notes (limited target-domain calibration, not zero-shot transfer). n/a: gpt-oss wrote synthetic training notes, so it is scored on real notes only. Synthetic columns: every system on the same seeded 60-note sample per split (the large LLMs' budget; full-split metrics for the other systems are in the metrics files). Full metrics: `results/metrics/*.json`, `results/metrics/summary.csv`. Real-test notes whose LLM reply could not be parsed (mostly cut off at the 200-token cap) are scored as not critical (nothing flagged in that note): this can only lower recall, so the recall of those rows is a lower bound; precision and F2 can move either way. Affected: Qwen-1.5B zero-shot (JSON) 11/60 notes; Qwen-1.5B few-shot (JSON) 2/60 notes.

**Paired comparisons on the 60 real test notes** (difference A − B, note-level paired bootstrap). ★ = primary, registered in `configs/primary_comparisons.yaml` before any result of the compared systems (decided on F2; all three intervals of a ★ row are Bonferroni-adjusted 97.5%); all other rows are exploratory (95%). A difference is called only when the interval excludes 0; an interval that includes 0 means no significant difference was detected, not that the systems are equivalent (no equivalence test was run).

| A − B | Δ recall | Δ precision | Δ F2 |
|---|---|---|---|
| ★ Same Qwen-1.5B: LoRA-trained vs zero-shot | +0.08 [-0.05, +0.22] | +0.10 [+0.05, +0.17] | +0.13 [+0.05, +0.22] |
| ★ BERT (110M, trained) vs Llama-70B zero-shot | +0.03 [-0.11, +0.15] | -0.40 [-0.51, -0.28] | -0.15 [-0.25, -0.05] |
| BERT vs gpt-oss-120B zero-shot | -0.04 [-0.14, +0.06] | -0.41 [-0.49, -0.32] | -0.21 [-0.29, -0.12] |
| Qwen-1.5B + LoRA vs Llama-70B zero-shot | +0.24 [+0.14, +0.35] | -0.30 [-0.40, -0.20] | +0.03 [-0.07, +0.12] |
| BERT with vs without look-alikes in training | -0.07 [-0.15, +0.00] | -0.07 [-0.11, -0.04] | -0.09 [-0.14, -0.04] |
| TF-IDF with vs without look-alikes in training | -0.05 [-0.12, +0.01] | +0.01 [-0.02, +0.03] | -0.02 [-0.07, +0.02] |
| Bio_ClinicalBERT (110M) vs R1: plan-section rule | -0.18 [-0.33, -0.04] | +0.01 [-0.04, +0.07] | -0.06 [-0.15, +0.04] |
| Bio_ClinicalBERT (110M) vs TF-IDF + logistic regr. | +0.03 [-0.08, +0.13] | -0.04 [-0.08, -0.00] | -0.02 [-0.09, +0.05] |
| BERT vs Llama-70B few-shot | -0.03 [-0.16, +0.08] | -0.27 [-0.35, -0.18] | -0.16 [-0.26, -0.07] |
| Qwen-1.5B + LoRA vs gpt-oss-120B zero-shot | +0.17 [+0.08, +0.28] | -0.31 [-0.41, -0.22] | -0.03 [-0.13, +0.07] |
| BERT vs Llama-70B told our labelling rules | +0.05 [-0.07, +0.18] | -0.39 [-0.49, -0.30] | -0.13 [-0.24, -0.02] |
| Llama-70B with vs without our labelling rules | -0.03 [-0.10, +0.06] | -0.00 [-0.07, +0.06] | -0.02 [-0.09, +0.05] |
| Bio_ClinicalBERT (110M) seed 14 vs Llama-70B zero-shot | +0.03 [-0.09, +0.14] | -0.36 [-0.46, -0.26] | -0.12 [-0.22, -0.03] |
| Bio_ClinicalBERT (110M) seed 15 vs Llama-70B zero-shot | +0.08 [-0.05, +0.20] | -0.33 [-0.43, -0.23] | -0.07 [-0.17, +0.02] |
| Qwen-1.5B + LoRA seed 14 vs Qwen-1.5B zero-shot yes/no | +0.05 [-0.05, +0.17] | +0.05 [+0.01, +0.10] | +0.07 [-0.00, +0.15] |
| Qwen-1.5B + LoRA seed 15 vs Qwen-1.5B zero-shot yes/no | -0.07 [-0.19, +0.06] | +0.08 [+0.03, +0.13] | +0.04 [-0.04, +0.13] |
<!-- RESULTS_TABLE_END -->

<!-- FINDINGS_START -->
**What the first results say** (exploratory: silver labels, 60 real test notes already scored during development; this block is generated from the result files by `consulttrace.report.readme_tables`):

- **Research question** — paired differences A − B on the real test notes:
  - ★ Same Qwen-1.5B: LoRA-trained vs zero-shot: F2 0.64 vs 0.51; ΔF2 +0.13 [+0.05, +0.22] → LoRA better (97.5% CI)
  - ★ BERT (110M, trained) vs Llama-70B zero-shot: F2 0.46 vs 0.61; ΔF2 -0.15 [-0.25, -0.05] → Llama-70B better (97.5% CI)
  - BERT with vs without look-alikes in training: F2 0.46 vs 0.55; ΔF2 -0.09 [-0.14, -0.04] → without better at the real-dev threshold; across thresholds (synthetic-dev thresholds +0.13, PR-AUC +0.05) → threshold-dependent (95% CI, exploratory)
  - Qwen-1.5B + LoRA vs Llama-70B zero-shot: F2 0.64 vs 0.61; ΔF2 +0.03 [-0.07, +0.12] → no significant difference detected (n = 60 notes) (95% CI, exploratory)
- **Pre-registered sensitivity analyses** (decisions D25/D26; secondary: they do not override the registered decision — note the synthetic-dev threshold check):
  - Label convention (LoRA pair / BERT pair): without the 19 A1-decided labels ΔF2 +0.16 / -0.21; Llama told our rules: BERT − Llama ΔF2 -0.13 (F2 0.46 vs 0.59)
  - Threshold checks (LoRA pair / BERT pair): synthetic-dev thresholds ΔF2 -0.01 / -0.12; real-dev threshold re-drawn 1,000×: LoRA gain > 0 in 98% (exploratory); ranking without a threshold (PR-AUC) LoRA 0.52 vs zero-shot 0.38
- **Robustness across BERT seeds** 13/14/15: ΔF2 vs Llama-70B -0.15 / -0.12 / -0.07 (95% CI excludes 0 in 2 of 3; exploratory — the registered decision uses seed 13).
- **Robustness across LoRA seeds** 13/14/15: ΔF2 vs the same Qwen zero-shot +0.13 / +0.07 / +0.04 (95% CI excludes 0 in 1 of 3; exploratory — the registered decision uses seed 13).
- **Seed ensembles — the final's registered systems (exploratory, silver):** LoRA − zero-shot +0.08 [+0.01, +0.15] (98.33%: [-0.01, +0.17]) · BERT − Llama -0.12 [-0.20, -0.04] (98.33%: [-0.23, -0.02]); LoRA's ranking gain is positive in every seed (ΔPR-AUC +0.14 / +0.12 / +0.12, point values).
- **Synthetic → real gap:** F2 on the synthetic test split vs the real test notes — Bio_ClinicalBERT (110M) 0.96 → 0.46; Qwen-1.5B + LoRA 0.97 → 0.64. Synthetic scores do not carry over fully to real notes; the two settings also differ in label provenance (planted vs LLM silver), prevalence, note style and threshold source.
- **Error analysis** (20 real dev notes only; test errors are never read): Real dev (20 notes, 36 critical statements): the four pre-registered systems make 275 false alarms and 30 misses; the largest category is in-hospital plans flagged as critical (131 of the 275 false alarms: BERT 28, LoRA 48, zero-shot Qwen 40, Llama 15). Matched pair: LoRA training cuts misses from 12 to 4 and false alarms on diagnoses, history and drug lists from 70 to 21, but in-hospital-plan false alarms rise from 40 to 48: training on synthetic notes does not reduce them. Details: `results/error_analysis/error_analysis_public.md`.
<!-- FINDINGS_END -->

Figures (generated from `results/metrics/` by `consulttrace.report.results_figures`): all paired comparisons
([`fig_comparisons_real_test_v2.png`](reports/results/figures/fig_comparisons_real_test_v2.png); v1: `fig_comparisons_real_test.png`), precision vs recall
([`fig_real_precision_recall.png`](reports/results/figures/fig_real_precision_recall.png)), false alarms by look-alike type
([`fig_fp_by_type_real.png`](reports/results/figures/fig_fp_by_type_real.png)), results by specialty group
([`fig_by_group_real.png`](reports/results/figures/fig_by_group_real.png)), robustness across splits
([`fig_robustness_splits.png`](reports/results/figures/fig_robustness_splits.png)) and the look-alike ablation
([`fig_ablation_fp_real.png`](reports/results/figures/fig_ablation_fp_real.png)). Every system's score and decision for every
statement: `results/predictions/<system>/<split>.jsonl`; training logs: `results/experiment_logs/`.

![The two registered comparisons and the look-alike ablation on the real test notes](reports/results/figures/fig_comparisons_rq_v2.png)

*The look-alike row is significant at the real-dev threshold (red: "without" better) but threshold-dependent: its sign reverses with synthetic-dev thresholds, and the ablation is not size- or class-matched (37,409 vs 32,276 training statements; 10.0% vs 11.6% positive; most removed look-alikes stay visible as neighbour context). The original hypothesis is not supported at this operating point; a controlled ablation is planned.*

## 7. Reproducing everything

System dependencies: Python 3.12 + [`uv`](https://github.com/astral-sh/uv); LibreOffice (headless, for slide
rendering; `scripts/render_slides.sh` uses `configs/fontconfig/fonts.conf`) and the Aptos fonts for identical figures;
macOS with Apple silicon for MLX (the PyTorch parts also run on CPU/CUDA). Exact package versions: `requirements.lock`.

**Four levels of reproduction** (from cheapest to most expensive; only the first is exact):

| Level | What it needs | What it reproduces |
|---|---|---|
| 1. Recompute the metrics from the stored predictions | CPU, minutes; `python -m consulttrace.eval.reproduce` | every number in `results/metrics/`, the slides and this README (exactly) |
| 2. Re-run inference with the trained models | the checkpoints (not in git; rebuild with level 3) or the local LLMs (~180 GB, MLX) | the prediction files, up to numerical differences (MPS/MLX, prompt batching) |
| 3. Re-train BERT / LoRA | GPU or Apple silicon, the fixed seeds (13, 14, 15) | the checkpoints; not bit-for-bit (MPS/MLX non-determinism) |
| 4. Regenerate the synthetic data and the silver labels | local LLMs + LLM agents | a statistically similar, not identical, dataset (sampling temperature 0.8; the agents are not deterministic) |

**Public-release note.** The files that contain MTSamples text (§4.3; listed with their SHA-256 in
[`data/real/SHA256SUMS_excluded`](data/real/SHA256SUMS_excluded); check a rebuild with `sha256sum -c data/real/SHA256SUMS_excluded`)
are not in the public repository. Level 1 does not need them: `evaluate`, `sensitivity` and `calibration` then read their
text-free copies (`data/processed/real_statements_silver_notext.jsonl`, `data/processed/real80_notes_meta.jsonl`; written by
`python -m consulttrace.real.text_free`), and `reproduce` recomputes every metric and prints the checks that need the text
(the real-dev error list and the error-category counts) as NOT RUN. Level 2 on the real notes, the EDA, the decks and the
annotation tools need the text: rebuild the files from the MTSamples CSV with the steps below and check the hashes, or ask
the team. Rebuilding them byte for byte from the public inputs (CSV, `data/real/screening/`,
`data/real/annotation/resegment_map.json`, the label files) has not been verified yet. The real-note predictions and silver
labels themselves are public (ids, scores, labels; no text). What else the public repository leaves out, and why:
[`docs/publication_notes.md`](docs/publication_notes.md).

**Check the reported numbers in about two minutes (CPU, no model):** the labels and generations need LLM agents and about
180 GB of local models, but the result numbers re-derive from the shipped predictions:
`PYTHONPATH=src .venv/bin/python -m consulttrace.eval.reproduce` re-runs evaluate → compare → sensitivity → calibration →
collect_errors → the shortcut-test contrasts in a scratch copy and diffs every `results/metrics/*.json` file and
`summary.csv`, the dev error lists, the error-taxonomy counts (recounted from the per-error categories, which an LLM agent
assigned) and the contrasts of the timing-word shortcut test; it fails if any file under `data/`, `configs/` or `reports/` changes. Not re-derived by it: the EDA numbers
(`python -m consulttrace.eda.run_all`, CPU, needs the embedding model) and the shortcut test's re-scoring of edited
statements (`python -m consulttrace.eval.shortcut_test`, needs the models). The LLM agents' instructions are in
`prompts/llm_agents/` (index: `prompts/README.md`). Registration timestamps rest on `logs/preregistration.log` (the SHA-256 of every registered version of
`configs/primary_comparisons.yaml`; the current file matches its last entry) and on the team's local git history (tag `midterm-v1`,
kept locally because the early history holds working files left out of this repository). The first upload of this repository
gives the registered file a third-party timestamp: upload it **before** any gold label, data-v2 note or tuning run. That
timestamp covers the prospective plan in `docs/research_protocol_v2.md`; it is not a retrospective pre-registration of the
experiments already run.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt    # or: -r requirements.lock for the exact versions
export PYTHONPATH=src
bash scripts/download_models.sh            # MLX LLMs + Bio_ClinicalBERT (~180 GB); pinned revisions: configs/model_revisions.yaml
.venv/bin/python -m pytest -q tests
# raw MTSamples CSV (not committed: redistribution is a team decision, README 4.3; the 80 notes used are in data/real/):
hf download harishnair04/mtsamples --repo-type dataset --local-dir data/raw/mtsamples
(cd data/raw/mtsamples && shasum -a 256 -c SHA256SUMS)
.venv/bin/python -m consulttrace.real.mtsamples build --corpus-only   # the uncommitted corpus files (EDA input): same notes
#   and ids as data/real/SHA256SUMS_corpus; only their statement counts follow today's segmenter (screening used v1)

# Real data: DONE AND FROZEN (the annotated files must not be regenerated; the scripts refuse without --force).
#   chain: real.mtsamples build -> screening (LLM agents) -> real.select -> A/B annotation (LLM agents) -> real.agreement
#          -> adjudication (LLM agent) -> real.finalize_labels --rebuild-segv1-silver -> real.resegment -> data.build
#   details and validation of every step: data/real/PROVENANCE.md
.venv/bin/python -m consulttrace.kb validate            # knowledge base checks (configs/kb/PROVENANCE.md)
bash scripts/generate_v1.sh                             # plan -> generate (4 tiers, <=3 attempts) -> validate
#   (after an interruption: bash scripts/generate_v1_resume_train.sh, or BATCH=16 bash scripts/generate_v1_resume_train_batch.sh)
bash scripts/run_midterm_experiments.sh                 # gate -> audit+KB corrections+finalize+build -> baselines, BERT,
                                                        #   LLMs, letters, Qwen zero-shot + LoRA -> evaluate -> compare -> dev errors
.venv/bin/python -m consulttrace.eda.run_all            # EDA figures + report
.venv/bin/python -m consulttrace.report.results_figures
.venv/bin/python -m consulttrace.report.results_figures_v2   # forest plots of the paired comparisons
.venv/bin/python -m consulttrace.report.build_short_deck_v4     # the midterm talk: 18 slides + 5 hidden backups, no speaker notes
#   (--with-notes writes a presenter copy with the talk script to build/slides/, which is not part of the repository)
#   (prints a WARNING for any text < 11 pt, shrunken figure or long subtitle; add --final before the talk: it fails while
#    placeholders remain, e.g. unconfirmed owners and dates in configs/midterm_plan_v2.yaml)
.venv/bin/python -m consulttrace.report.visual_abstract_v2      # visual abstract -> build/visual_abstract_v2.pptx
bash scripts/render_slides.sh slides/midterm/ConsultTrace_Midterm_short_v4.pptx   # PDF + one PNG per slide -> build/render/
.venv/bin/python -m consulttrace.report.export_visuals   # README figures -> visuals/ (visual abstract, pipeline, example slides)
.venv/bin/python -m consulttrace.report.readme_tables    # results tables in this README
# after the experiment chain: bash scripts/run_after_chain.sh (Llama few-shot rerun + BERT seeds), then
#   bash scripts/post_experiments.sh (sensitivity analyses, figures, README tables, visuals)
# the midterm PDF was exported with Microsoft PowerPoint (hidden backup slides included); render_slides.sh (LibreOffice) also works.
```
Build outputs (slide renders, the visual-abstract PPTX) go to the git-ignored `build/`; the PDF in `slides/midterm/`
includes the hidden backup slides as an appendix.

**Inference:** every system's score and decision for every statement are stored in `results/predictions/<system>/<split>.jsonl`
(with the threshold in `config.json`). To re-score with a trained checkpoint (`results/checkpoints/`, not committed: rebuild it
with the commands in §5.1): `python -m consulttrace.models.bert_classifier --name bioclinicalbert --predict-only`.
Failed runs, restarts and recoveries are listed in [`docs/run_log.md`](docs/run_log.md).
Metrics: recall / precision / F1 / F2 of CRITICAL, micro-averaged over statements; 95% CI = percentile bootstrap over
notes (1,000 resamples; 2,000 for paired comparisons). Splits are archetype-disjoint but not fact-disjoint: about 7% of
dev/test knowledge-base facts also occur in train, including 33–48 critical items per split (e.g. "lipid panel and ALT 4–8 weeks after discharge", besides background such as "hypertension on amlodipine"; `reports/eda/eda_stats.json` → `leakage.split_overlaps`).

Hardware used: Apple M5 Max (128 GB), MLX / PyTorch MPS, shared with other jobs (two generation runs were interrupted
by GPU out-of-memory errors and resumed; `logs/generate_v1.log`). No API keys are needed (all LLMs run locally).

## 8. Code and repository structure

```
ConsultTrace/
├── README.md                 this file
├── requirements.txt          Python dependencies (requirements.lock: the exact versions used); .env.example: no keys needed
├── slides/
│   ├── proposal/             the proposal deck (PPTX + PDF)
│   └── midterm/              the midterm talk (PPTX + PDF)
├── src/consulttrace/         all the code (a Python package; see the table below)
├── scripts/                  one shell entry point per pipeline stage, the slide renderer, the annotation-tool builders
├── configs/                  knowledge base (kb/), models and pinned revisions, generation settings, the registered
│                             comparisons (primary_comparisons.yaml), the completion plan (midterm_plan_v2.yaml; v1:
│                             midterm_plan.yaml), fonts
├── prompts/                  index of every prompt (README.md); llm_agents/: the LLM agents' instructions (knowledge base,
│                             screening, annotation, adjudication); archive/: earlier generator prompts
├── data/
│   ├── raw/mtsamples/        SHA256SUMS of the MTSamples CSV (the CSV is downloaded, not committed; §7)
│   ├── synthetic/v1/         plan, scenarios, raw generations, validated and final notes, audit, Stage-2 letters pilot
│   ├── real/                 screening, annotations A/B, agreement, silver labels, public versions of the annotation reports
│                             (PROVENANCE.md; the note text is git-ignored)
│   └── processed/            the statement-level datasets every model and analysis reads
├── results/
│   ├── predictions/          one folder per system: config.json + one JSONL of scores and decisions per split
│   ├── metrics/              one JSON per system, summary.csv, paired comparisons, sensitivity analyses, calibration
│   ├── experiment_logs/      training runs of the trained models (configuration, epochs, thresholds)
│   └── error_analysis/       error analysis and taxonomy (public versions), synthetic-dev errors, the timing-word shortcut test
├── reports/
│   ├── eda/                  EDA report (public HTML version + README.md), figures (figures/slides/: slide versions), tables, eda_stats.json
│   └── results/              result figures and tables
├── visuals/                  README figures: visual abstract, pipeline, data and model examples (rendered slides)
├── annotation_tool/          offline HTML tools for the human checks: blind check, gold labels, synthetic-note read
├── reviews/                  data-quality checks: the blind review of the synthetic labels, the knowledge-base audit
├── docs/                     labelling rules, decisions log, run log, literature review, synthetic-data process, publication
│                             notes, research protocol for the final stage (research_protocol_v2.md)
├── logs/                     generation and experiment logs (machine paths replaced), the pre-registration log
└── tests/                    unit tests (pytest)
```
Git-ignored and rebuilt on demand: `build/` (slide renders), `results/checkpoints/` (model weights), `reports/eda/cache/`
(embeddings), the raw MTSamples CSV and the corpus files built from it (§4.3).

**The code** (`src/consulttrace/`; run any module as `PYTHONPATH=src .venv/bin/python -m consulttrace.<package>.<module>`):

| Package | What it does | Entry points |
|---|---|---|
| `segment.py`, `kb.py` | statement segmentation shared by synthetic and real notes; the clinical knowledge base loader and validator | `consulttrace.kb validate` |
| `gen/` | **synthetic data**: generation plan and archetype-disjoint splits (`plan`), scenario sampler that fixes the labels first (`scenario`), versioned prompts (`prompts`), batched local generation with MLX (`llm`, `run_generation`), validation and labels by construction (`parse_validate`), cross-family audit (`audit`), knowledge-base corrections (`kb_corrections`), the final dataset (`finalize`), Stage-2 letters (`letters`) | `scripts/generate_v1.sh`, `scripts/audit_and_finalize_v1.sh` |
| `real/` | **real data**: MTSamples de-duplication, section recovery and segmentation (`mtsamples`), choice of the 80 notes and their splits (`select`), annotation checks and A/B agreement, silver labels and the human gold protocol (`finalize_labels`), re-segmentation, human agreement, the systems-freeze manifest, the text-free copies (`text_free`) and the public versions of the reports (`public_versions`) | `consulttrace.real.mtsamples build` |
| `data/` | the statement-level datasets (`build`) | `consulttrace.data.build` |
| `baselines/` | majority class and rules R1/R2 (`rules`), TF-IDF + logistic regression (`tfidf`, `run_classic`), prompted LLMs zero-/few-shot (`llm_prompt`) | `consulttrace.baselines.run_classic`, `consulttrace.baselines.llm_prompt` |
| `models/` | the trained models: Bio_ClinicalBERT (`bert_classifier`), Qwen2.5-1.5B + LoRA and its untrained twin (`lora_qwen`) | §5.1 |
| `eval/` | metrics (`metrics`), evaluation per split and subgroup (`evaluate`), paired bootstrap (`compare`), registered sensitivity analyses (`sensitivity`), calibration, error collection (`collect_errors`), the timing-word shortcut test, one-command re-derivation of every reported number (`reproduce`), QA summaries | `consulttrace.eval.reproduce` |
| `eda/` | the EDA: one module per objective (sanity, coverage, realism, variability, label quality, leakage, bias, difficulty), embeddings, slide figures, the HTML report | `consulttrace.eda.run_all` |
| `report/` | result figures (`results_figures`, `results_figures_v2`), the generated README blocks (`readme_tables`), the midterm talk (`build_short_deck_v4`: the v3 talk plus a source line on the slides that quote real notes; v3 (`build_short_deck_v3`) uses the slides of `build_short_deck_v2`, which reuses slides and helpers from `build_midterm_deck_v2`, `deck_results_v2`, `talk_notes_v2`; the published deck has no speaker notes), shared slide design (`deck_lib`), visual abstract (`visual_abstract_v2`), README figures (`export_visuals`); earlier deck builders (`build_midterm_deck`, `build_short_deck`, `deck_results`, `talk_notes`, `visual_abstract`) are kept because `scripts/post_experiments.sh` and `export_visuals` (the README figures), the EDA naming table and two tests still use them | `scripts/post_experiments.sh` |

`scripts/` holds the stage scripts (`generate_v1.sh` and its two resume variants, `audit_and_finalize_v1.sh`,
`run_midterm_experiments.sh`, `run_after_chain.sh`, `run_bert_seeds.sh`, `run_lora_seeds.sh`, `post_experiments.sh`),
`render_slides.sh`, `download_models.sh`, the annotation-tool builders and the QA sampler (`sample_for_review.py`).

## 9. Team and contributions

| Member | Responsibilities in the completion plan (confirmed for v1 on 2026-11-30; `configs/midterm_plan.yaml`) | Contributions (midterm) |
|---|---|---|
| Danit Shifman Abukasis | blind human check of the real labels; ablations; synthetic data v2; Stage 2 (omission detection) | co-author of the approved proposal; requested and reviewed the midterm revision and the publication clean-up (decisions D31–D36) |
| David Levin | dev gold labels; model fixes (tuning); systems freeze, test gold labels and the registered final analysis; final talk and repository | co-author of the approved proposal; ran the AI-agent pipeline that produced the midterm code, data, experiments and v1 decks; checked the repository before publication |

The v2 plan (`configs/midterm_plan_v2.yaml`, new items marked †) was confirmed by both members on 2026-12-04.

Both members rate the blind check and label the gold sets; the owner of each task is accountable and the other member reviews.

AI assistance: the pipeline code, knowledge-base drafts, the literature-review draft, silver annotations, QA reviews and slide drafts were produced
with AI agents under the team's direction; later corrections to the decks and documentation were prepared with an AI
assistant (Claude Code). The team owns every decision and claim and is responsible for checking them
(see `docs/decisions_log.md`).
