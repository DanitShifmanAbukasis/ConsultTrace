# ConsultTrace — EDA (reports/eda)

> **Status (final milestone, 2026-12-17).** This page is written by `consulttrace.eda.run_all` and describes the midterm
> EDA (run on 2026-11-28 with the **silver** labels of the real notes; a re-run rewrites the page without this note). The
> gold-label files it names below (`data/processed/real_statements_gold.jsonl`, `data/real/labels/real80_gold.jsonl`)
> belong to the human labelling planned at the midterm, which was superseded by a five-judge AI panel (decision D37;
> approved by the course instructor, D41; README §4.4): they do not exist. The EDA does not read the AI-panel labels.

Everything in this folder is produced by one command from the data files; no number is typed by hand.

## Re-run

From the repository root (the folder that contains `src/` and `data/`):

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=0 \
  PYTHONPATH=src .venv/bin/python -m consulttrace.eda.run_all            # full run (CPU only, ≤4 threads)
PYTHONPATH=src .venv/bin/python -m consulttrace.eda.run_all --no-embeddings   # faster: skips UMAP / embedding analyses
PYTHONPATH=src .venv/bin/python -m consulttrace.eda.slides             # slide figures only (figures/slides/)
PYTHONPATH=src .venv/bin/python -m consulttrace.eda.difficulty         # difficulty slices only (after new dev predictions)
PYTHONPATH=src .venv/bin/python -m consulttrace.eda.selftest           # exercise the notes_final / audit / predictions code paths on mock copies
PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_eda.py         # CPU-light checks of eda_stats keys and slide figures
```

Machine safety: CPU only (embeddings on `device="cpu"`, `PYTORCH_ENABLE_MPS_FALLBACK=0`, ≤ 4 BLAS/torch threads), no LLM is loaded, peak memory ≤ 3 GB. `run_all` sets these environment defaults itself; the explicit prefix above makes them visible.

Options: `--syn-dir` (default data/synthetic/v1), `--pred-dir` (default results/predictions), `--processed-dir` (default data/processed), `--out-dir` (default reports/eda), `--threads` (default 4). Runtime: ~2 min with a warm embedding cache (peak RSS ≈ 1.5 GB); a cold cache embeds ~6,000 note chunks on CPU (≈ 15–30 min with 4 threads on a shared machine, peak RSS ≈ 3 GB; cached afterwards).

What the pipeline reads (in order of preference):

* synthetic notes and stage status: `data/synthetic/v1/notes_final.jsonl` (`final_status == keep`, after validation, KB corrections and the cross-family audit) + `finalize_summary.json` + `audit/*.jsonl` → else deterministic validation recomputed in-process from `data/synthetic/v1/raw/*.jsonl` (nothing is ever written to `data/`);
* synthetic statements: `data/processed/synthetic_statements.jsonl` when it covers exactly the kept notes → else rebuilt with the row builder of `consulttrace.data.build`;
* model predictions: `results/predictions/<model>/dev.jsonl` and `real_dev.jsonl` only (development sets; test-split prediction files are never opened);
* real: `data/processed/real_statements_gold.jsonl` if gold labels exist, else `real_statements_silver.jsonl`, plus annotation and adjudication files under `data/real/`.

Outputs: `EDA_report.html` (self-contained, print-friendly; published as `EDA_report_public.html`, written by `python -m consulttrace.real.public_versions`), `eda_stats.json` (every number), `figures/*.png` (170 dpi), `figures/slides/*.png` (slide versions, 200 dpi), `tables/difficulty_*.csv` (slice tables for the baseline error analysis), `cache/` (embedding cache; safe to delete).

Snapshot of this run: 2,032/2,032 planned notes generated, 1,779 kept; splits with kept notes: Syn. train, Syn. dev, Syn. test, Held-out writer, Held-out specialties; audit present; notes_final.jsonl present; real labels: silver.

## Figures

| Figure | Objective | Caption (what it shows) | Finding (title, data-driven) |
|---|---|---|---|
| `figures/01_real_data_funnel.png` | 1 Sanity | MTSamples funnel: rows → with text → unique texts → consult-like → candidates → screened in → 80 selected. | From 4,999 MTSamples rows to 80 annotated inpatient consult notes |
| `figures/01_synthetic_pipeline_funnel.png` | 1 Sanity | Notes surviving each stage (planned → generated → parsed → passed checks → audited → kept) per split and generator. | 1,779 of 2,032 planned notes kept (87.5%); 93.9% of generated notes pass all checks |
| `figures/01_validation_attempts.png` | 1 Sanity | Pass rate of the deterministic checks per attempt and generator, and the reasons failing attempts were rejected. | 77% of first attempts pass; the main failure is 'found' (an item sentence is not in the note) |
| `figures/02_archetype_overlap.png` | 2 Coverage | Number of clinical archetypes shared between every pair of splits (planned scenarios). | Splits are archetype-disjoint: 0 archetypes shared between train, dev and test |
| `figures/02_item_types_by_specialty.png` | 2 Coverage | Critical subtypes and distractor types planted per specialty (counts; colour = within-specialty share). | Every specialty has all 6 critical subtypes and all 4 distractor types (smallest cell: 10 items) |
| `figures/02_lookalike_distractors.png` | 2 Coverage | Number of entity-matched (look-alike) distractors per note and the look-alike share per distractor type. | 95% of notes contain a look-alike distractor and 63% contain two or more (mean 1.9 per note) |
| `figures/02_specialty_by_split.png` | 2 Coverage | Kept vs planned notes for every specialty × split cell (held-out specialties only in test_ood_specialty). | Every one of the 26 planned specialty × split cells has kept notes; 75–97% of the planned notes per cell survive validation and audit |
| `figures/02_style_attributes.png` | 2 Coverage | Planned vs kept distribution of format, length, abbreviation, author, phrasing, placement and explicit-cue attributes. | Validation keeps the planned style mix (largest shift 1 pp: note format = dictated_caps) |
| `figures/03_abbreviation_digit_rates.png` | 3 Realism | Abbreviation and digit token rates per note, real vs synthetic. | Synthetic notes are denser in numbers (7.4% vs 3.5% of tokens) and more abbreviated (3.7% vs 1.7%) than real notes |
| `figures/03_c2st_realism.png` | 3 Realism | Classifier two-sample test (real vs synthetic) at note and statement level, with the most discriminative n-grams. | Synthetic notes are easily distinguishable from real ones (C2ST AUC 1.00); even single plan statements are separable (AUC 0.96) |
| `figures/03_critical_location.png` | 3 Realism | Section and relative position of CRITICAL statements, real vs synthetic. | 83% of real CRITICAL statements sit in a plan/recommendation section vs 87% of synthetic ones; the other 17% of real positives are mainly in medications/allergies, HPI/reason/course |
| `figures/03_embedding_map.png` | 3 Realism | UMAP map of note embeddings coloured by source/generator and by specialty. | Real and synthetic notes occupy separate regions: 82% of a real note's 10 nearest neighbours are real (chance: 15%) |
| `figures/03_note_length.png` | 3 Realism | Note length (words) real vs synthetic, and synthetic length vs the planned target. | Synthetic notes are shorter than real consults: median 361 vs 568 words (36% shorter) |
| `figures/03_section_headers.png` | 3 Realism | Most frequent section headers in real vs synthetic notes and their overlap. | 15 of the 15 most common real headers also appear in synthetic notes; 80% of real statements sit under a header the generators use |
| `figures/03_statements_per_note.png` | 3 Realism | Statements per note and statement length (words), real vs synthetic. | Real notes have more statements (55 vs 33 per note) of similar length (8 vs 9 words) |
| `figures/04_critical_sentence_diversity.png` | 4 Variability | Uniqueness of critical sentences and similarity of different realisations of the same KB item. | 76% of planted critical sentences are unique strings, but realisations of one KB item stay close (median similarity 0.88 vs 0.36 between different items) |
| `figures/04_distinct_n.png` | 4 Variability | distinct-1/2/3 per generator and for real notes at an equal token budget. | At an equal token budget synthetic notes reuse more n-grams than real notes (distinct-2 0.48 vs 0.61) |
| `figures/04_generator_style_fingerprint.png` | 4 Variability | Style fingerprint of each generator vs real notes (length, structure, abbreviations, digits). | The generators differ most in words / statement: Gemma-4 11.7, gpt-oss-120b 9.7, Qwen3.6 9.8 (real 10.6) |
| `figures/04_note_similarity.png` | 4 Variability | Within- vs across-archetype similarity of synthetic notes and near-duplicate rate. | Notes of one archetype are more alike (median cosine 0.89) than across archetypes (0.64); 18% of synthetic notes have a semantic near-duplicate (cos > 0.95), but no lexical copy (max TF-IDF cosine 0.61) |
| `figures/05_audit_and_kb_corrections.png` | 5 Label quality | Cross-family audit and KB corrections: disagreement with planted labels by type, cue and writer, and every change applied to the final data. | The auditor contradicts 7.7% of CRITICAL items (69% of these are KB-corrected relabels) and 0.14% of non-critical ones; flagged, not removed (D23) |
| `figures/05_item_matching.png` | 5 Label quality | How planted items were matched (exact / normalized / near-verbatim), facts kept, and attempts per note. | 97% of planted items are found verbatim and 2.2% near-verbatim; labels attach to the exact sentence the generator wrote |
| `figures/05_real_label_agreement.png` | 5 Label quality | Annotator A vs B confusion matrix on real notes and adjudication outcomes. | Two LLM annotators agree on 98.1% of real statements (κ 0.965 6-way, 0.956 binary; CRITICAL positive agreement 0.957) — an upper bound |
| `figures/05_unplanted_candidates.png` | 5 Label quality | Unplanted recommendation-like statements per kept note (missing-label risk) and the sections they sit in. | Kept notes still contain 2.6 unplanted recommendation-like statements per note; the audit found a missed CRITICAL in 207 of 1,777 audited notes (11.6%) and removed it |
| `figures/06_cue_words.png` | 6 Leakage / shortcuts | Explicit timing-cue rates among CRITICAL and IN-HOSPITAL PLAN statements, synthetic vs real. | Synthetic data over-signals timing: 23% of synthetic CRITICAL statements say 'after discharge'/'outpatient' vs 7% in real notes; in-hospital cues mark 34% vs 11% of IN-HOSPITAL PLAN |
| `figures/06_shared_statements.png` | 6 Leakage / shortcuts | Statements shared verbatim or near-verbatim between splits (and synthetic → real), with the top boilerplate. | 17.0% of Syn. dev statements also occur verbatim in Syn. train, almost all boilerplate; 19 of them are CRITICAL |
| `figures/06_shortcut_probes.png` | 6 Leakage / shortcuts | AUC/F1 of single-cue shortcut probes (section, position, length, list item, cue words) vs the statement text. | Section alone separates CRITICAL statements (AUC 0.91 synthetic dev, 0.87 real dev); the list-item flag reaches 0.76 / 0.63 |
| `figures/07_class_balance.png` | 7 Bias / balance | CRITICAL share per split / generator / specialty (synthetic) vs real notes. | Synthetic notes are 3.0× richer in positives: 10.0% of statements are CRITICAL vs 3.3% in real notes (3.3 vs 1.9 per note) |
| `figures/07_demographics.png` | 7 Bias / balance | Age and sex distribution of synthetic scenarios vs real notes (regex-extracted). | Synthetic and real patients have a similar age (median 62 vs 62); sex is balanced on both sides |
| `figures/07_label_mix.png` | 7 Bias / balance | Six-way label mix (and mix without OTHER) synthetic vs real, with the IN-HOSPITAL PLAN : CRITICAL ratio. | Real notes have 1.63 IN-HOSPITAL PLAN statements per CRITICAL one; synthetic notes have 0.43 — the hardest look-alike is under-represented |
| `figures/07_real_specialty_skew.png` | 7 Bias / balance | Real notes per consulting specialty (dev/test) and specialty shares vs the synthetic plan. | The real set is skewed: cardiology 17, psychiatry 13, hematology oncology 11 … but gastroenterology 2, pulmonology 1; 9 specialties are outside the synthetic design |
| `figures/07_subtype_mix.png` | 7 Bias / balance | Critical-subtype distribution from KB to kept synthetic data vs real notes. | MED START is 46% of real CRITICAL statements but 23% of synthetic ones; the synthetic mix is near-uniform by design |
| `figures/08_difficulty_fp_by_slice.png` | 8 Difficulty | False-positive rate by slice (distractor type, look-alike, placement, cue, KB item seen in train, uncertain) on synthetic and real dev. | The plan-section rule flags 97% (synthetic dev) and 93% (real dev) of IN-HOSPITAL PLAN statements — look-alikes inside the plan are where a model must beat layout |
| `figures/08_difficulty_recall_by_slice.png` | 8 Difficulty | Recall by slice (subtype, placement, explicit cue, phrasing, section, uncertain) on synthetic and real dev. | The plan-section rule finds 87% (synthetic dev) and 86% (real dev) of positives; it misses critical items written into the impression (recall 37%) and real-dev positives outside a plan section (recall 0%, n=5) |

Titles state the finding and are regenerated from the data on every run, so they stay correct when the final data arrives.

## Slide versions (figures/slides/)

Slide-optimised variants written by the same run (or alone: `PYTHONPATH=src .venv/bin/python -m consulttrace.eda.slides`): no title/subtitle (the finding goes in the slide title), all text ≥ 14 pt at the native size (the deck places them at native width), deck naming tables for splits and labels, minimal ticks, same palette and Aptos font, exact size, 200 dpi.

| File | Size (in) | Pixels | Smallest font | Shows |
|---|---|---|---|---|
| `figures/slides/s_funnel.png` | 5.6 × 4.6 | 1120 × 920 | 15 pt | Synthetic notes per split from plan to kept (bars = share of planned; right: kept / planned). 'kept' = after validation, KB-correction exclusions and the cross-family audit. |
| `figures/slides/s_balance.png` | 5.8 × 2.6 | 1160 × 520 | 15 pt | Balance gap: IN-HOSPITAL PLAN statements per CRITICAL statement and CRITICAL share of all statements, kept synthetic notes vs the 20 real dev notes. |
| `figures/slides/s_note_length.png` | 8.2 × 3.2 | 1640 × 640 | 15 pt | Words per note: real annotated notes vs kept synthetic notes per generator (box = IQR, line = median). |
| `figures/slides/s_note_length_half.png` | 6.0 × 2.5 | 1200 × 500 | 14 pt | Words per note: the 80 real notes vs kept synthetic notes per generator (box = IQR; number = median). |
| `figures/slides/s_label_mix.png` | 12.0 × 3.6 | 2400 × 720 | 15 pt | Statement label mix: kept synthetic notes (all statements), planted items only, and the 80 real notes. |
| `figures/slides/s_cue_words.png` | 8.2 × 3.2 | 1640 × 640 | 15 pt | Explicit timing cues: share of CRITICAL statements with 'after discharge'/'outpatient' and of IN-HOSPITAL PLAN statements with 'while inpatient'/'prior to discharge'/'tomorrow, tonight', kept synthetic notes vs the 20 real dev notes. |
| `figures/slides/s_shortcut_probes.png` | 6.0 × 3.6 | 1200 × 720 | 15 pt | Shortcut probes: AUC of single-cue logistic regressions on synthetic dev and real dev (trained on synthetic train). |
| `figures/slides/s_agreement.png` | 5.0 × 4.4 | 1000 × 880 | 15 pt | Annotator A vs B on the real notes (6 labels, 4,559 statements; κ 0.965 6-way, 0.956 binary). Column abbreviations: CRIT = CRITICAL, HIST = HISTORY, R/O = RULED OUT, DONE = DONE IN HOSPITAL, IHP = IN-HOSPITAL PLAN, OTH = OTHER. |
| `figures/slides/s_embedding.png` | 5.5 × 4.4 | 1100 × 880 | 15 pt | UMAP of note embeddings (all-mpnet-base-v2), coloured by source / generator. |
| `figures/slides/s_difficulty_fp.png` | 8.2 × 3.6 | 1640 × 720 | 15 pt | False-positive rate by distractor type on real dev (20 notes; development set, '@realdev' systems use a threshold chosen on real dev): R1: plan-section rule, TF-IDF + logistic regr.. |

## What updates automatically on a re-run

Re-run the same command after any data change: new dev predictions in `results/predictions/` (BERT, LLMs) enter the Objective 8 tables and the slide `s_difficulty_fp` (R1 rule, TF-IDF, Bio_ClinicalBERT, Llama-70B zero-shot on real dev); gold real labels replace silver when `data/real/labels/real80_gold.jsonl` exists; a new synthetic version is read with `--syn-dir data/synthetic/v2`. Without `notes_final.jsonl` the pipeline falls back to the deterministic validation status (kept = passed checks).

## Modules (src/consulttrace/eda/)

| Module | Role |
|---|---|
| `run_all.py` | entry point: load → 8 objectives → examples → eda_stats.json, figures, HTML, README |
| `data.py` | loads every input with explicit fallbacks; re-runs `parse_validate.validate_one` in-process |
| `context.py` | shared note- and statement-level feature tables, note embeddings |
| `style.py` | palette, Aptos font, figure helpers (single source of colours) |
| `textfeat.py`, `embed.py`, `util.py` | text features (sections, cues, abbreviations), cached CPU embeddings, helpers |
| `sanity.py` … `difficulty.py` | one module per EDA objective |
| `examples.py`, `report.py` | representative / difficult samples, dataset card, HTML |
| `slides.py` | slide-optimised variants of the key figures (figures/slides/) |
| `selftest.py` | mock notes_final / audit / predictions (and optionally a fake train split) to test the later code paths |
