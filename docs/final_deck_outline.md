# Final presentation — outline and data sources

Design document of the final talk deck `slides/final/ConsultTrace_Final.pptx` (+ `.pdf`, hidden backup slides included),
built by `src/consulttrace/report/final_deck.py` with the figures of `src/consulttrace/report/final_figures.py`
(→ `visuals/result_figures/`, also for the README), the concrete examples of `src/consulttrace/report/final_examples.py`
(→ `results/final/examples/`) and, for the README's two key figures, `src/consulttrace/report/final_visuals.py`
(→ `visuals/visual_abstract.png`, `visuals/pipeline.png`, drawn with the deck's own boxes and numbers). Every number on a slide
is read from a result file at build time; a missing input renders as an amber **PENDING: &lt;what&gt;** box or run, so the deck
builds at every stage, and `--final` refuses to build while any placeholder remains (also for mock inputs and for a dev dry
run of the final analysis). Titles are result-driven once the results exist: the formula is given below as *title rule*, the
fallback title as *pending title*. Every slide and speaker note follows the agreed interpretation of the registered final
analysis (v2, after the methodology review): the registered decisions are on F2 only (★1–★3, 98.33%); precision, recall,
PR-AUC, false alarms, per-type counts, secondaries (95%) and sensitivity analyses are labelled exploratory; "no significant
difference detected" is never equivalence, and a non-significant point difference is never stated as a direction; ★3 always
carries its context (look-alike-rich arm, operating point, robustness, reuse of the test notes); mechanisms are labelled
"Hypothesis (not tested)"; the AI-panel labels are "checked", not "validated"; the test notes are "scored once by the frozen
final systems, the second use of the test notes" (`final_deck.TEST_USE`).

## Build

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PATH=/opt/homebrew/bin:$PATH
# the submitted talk, with speaker notes (fails while any PENDING remains; also refreshes the two README figures):
.venv/bin/python -m consulttrace.report.final_deck --final --render --with-notes --out slides/final/ConsultTrace_Final.pptx
.venv/bin/python -m consulttrace.report.final_deck --render                # without notes → slides/final/ConsultTrace_Final.{pptx,pdf}
.venv/bin/python -m consulttrace.report.final_deck --with-notes --render   # presenter copy → build/slides/ (speaker notes)
.venv/bin/python -m consulttrace.report.final_figures                      # figures only → visuals/result_figures/
.venv/bin/python -m consulttrace.report.final_examples                     # concrete examples → results/final/examples/ (--check: compare)
.venv/bin/python -m consulttrace.report.final_visuals                      # README figures only → visuals/{visual_abstract,pipeline}.png
# the dev dry run (DEV DRY RUN banners; → build/slides/ConsultTrace_Final_DRY_RUN.pptx, figures and renders in
# build/final_dry_run/; refused in slides/):
.venv/bin/python -m consulttrace.report.final_deck --analysis results/final/dev_dry_run/final_analysis.json --render
# layout development on FAKE numbers (every slide and figure watermarked MOCK; never written to slides/ or visuals/):
.venv/bin/python -m consulttrace.report.final_figures --write-mock build/mock_final
.venv/bin/python -m consulttrace.report.final_deck --root build/mock_final --with-notes --render
.venv/bin/python -m consulttrace.report.final_visuals --root build/mock_final            # → build/mock_final/visuals/
.venv/bin/python -m pytest -q --basetemp=build/pytest_tmp tests/test_final_deck.py
```

`--render` exports the PDF (hidden slides included) and one PNG per slide (`build/final_render/slide_NN.png`) with
LibreOffice + PyMuPDF, exactly like `scripts/render_slides.sh`, except that its LibreOffice profile, font cache and
temporary files live under `build/lo_final/` instead of `/tmp`. For the repository's own inputs (not mock, not a dry run)
`--render` also refreshes `visuals/visual_abstract.png` and `visuals/pipeline.png` (`--no-visuals` skips that). The builder
prints a WARNING for text that does not fit its box (wrapped with the real Aptos metrics), tables that reach the footer,
subtitles longer than one line, text under 11 pt and main slides with more than 150 words. Three figures exist only in the
deck and are drawn by `final_deck` itself in the style of `final_figures` (into `build/final_deck_figures/`, embedded in the
PPTX): `fig_deck_lookalikes` (★3 arms: recall per action type, false alarms per look-alike type), `fig_deck_calibration`
(recall, precision, F2 at the synthetic-dev and real-dev thresholds) and `fig_deck_cycles` (each improvement cycle's ΔF2,
Δrecall, Δprecision on test, 95%).

## Inputs (paths relative to the repository root)

| Key | File | Written by |
|---|---|---|
| final | `results/final/final_analysis.json` (schema 1; `--analysis` reads another file, e.g. the dev dry run) | `consulttrace.eval.final_analysis` (final mode, after the freeze) |
| dry | `results/final/dev_dry_run/final_analysis.json`: only the dev F2 of BERT and Llama-70B that motivated D (cycles slide) | `eval.final_analysis --dev-dry-run` |
| latency | `results/final/latency.json` | `consulttrace.eval.latency --notes real_dev` |
| showcase | `results/final/showcase/panel_deliberation_showcase.json` (schema below) | the orchestrator |
| panel_syn / panel_dev / panel_test | `data/synthetic/panel_validation/final/stats.json`, `data/real/panel/{dev,test}/final/stats.json` | `consulttrace.panel.stats` |
| v2 | `data/synthetic/v2/acceptance.json` (`criteria`, `decision`, `pilot_history`); per pilot the `acceptance_pilot.json` it names and the `plan_summary.json` next to it (prompt version, notes generated) | `consulttrace.gen.v2_acceptance` |
| pool / teacher | `data/real/distill/pool_manifest.json`, `data/real/distill/teacher_summary.json` (text-free) | `consulttrace.distill.pool`, `consulttrace.distill.labels` |
| qa_exemplars | `results/qa/v2_exemplar_pool_vs_real_test.json` | leakage check (amendment 5) |
| stage2 | `results/stage2/stage2_results.json` | `consulttrace.stage2.run` |
| variant_record / p3_record | `results/final/variant_choice.json` (`details`), `results/final/ablation_model_choice.json`: the registered dev-only choices (final variants, ★3 model), used until the final analysis carries them (its `variant_choice`, `primary_3_model_choice` win) | `eval.final_analysis --choose-variants`, `--choose-ablation-model` |
| ex_syn / ex_dev | `results/final/examples/syn_example.json`, `dev_cases.json` (schema below) | `consulttrace.report.final_examples` |
| invariance logs | `results/experiment_logs/*.json` whose `what` starts "batch-invariance check" | `models.lora_qwen --invariance-check 200` |
| run log | `docs/run_log.md`, table of section "Final milestone … failures": the out-of-memory incidents (rows mentioning memory) | the team |
| midterm | `results/metrics/*.json`, `results/experiment_logs/{bioclinicalbert,qwen2.5-1.5b_lora}.json`, `results/error_analysis/error_taxonomy.json`, `data/real/annotation/agreement.json`, `reports/eda/eda_stats.json` | midterm pipeline |
| counts | `data/processed/dataset_summary.json`, `data/real/mtsamples_stats.json`, `configs/kb/` | data pipeline |
| registration | `logs/preregistration.log`, `logs/registration/*.ots`, `logs/test_label_reads.jsonl` | the team / `eval.test_lock` |
| design | `configs/final_analysis.yaml` (baseline = `secondary.comparator`), `configs/generation_v2.yaml`, `docs/literature_review.md` | — |

## Main slides (20) — in the order the talk answers the course guide

Problem → data → models and methodology → results → interpretation and error analysis → improvement cycles → achievements
vs future work → conclusion. Every main slide stays at ≤ 150 words (checked); details are in the hidden backups.

| # | Part | Title rule (pending title) | Message | Content | Data source |
|---|---|---|---|---|---|
| 1 | Problem | ConsultTrace | — | title, course, team, lecturer, month | — |
| 2 | Problem | The task: find the post-discharge actions, not look-alikes | input → model → output; users; why it matters; metric; scope | constructed example statements with label chips; output box; 4 cards (users, motivation, objective/metric F2, scope) | Kripalani range from `docs/literature_review.md` |
| 3 | Data | Data: train on synthetic notes, evaluate on real ones | synthetic generator with entity-matched look-alikes (labels fixed first); real MTSamples notes; AI judges; D pool; registered evaluation | `draw_pipeline` (compact; data v2 box red: "2 pilots → rejected"; test box "scored once"); subtitle with `TEST_USE`; caption: entity-matched look-alikes | `dataset_summary.json`, `mtsamples_stats.json`, KB loader, `acceptance.json`, `pool_manifest.json` |
| 4 | Data | Reference labels: five AI judges, checked on known labels | how the AI-panel labels are made and checked (no acceptance threshold registered); AI-made labels; instructor approval (D41) | judges; round 0 / deliberation / fallback; `fig_panel` with an axis/units kicker; line: check on the synthetic notes (recall, precision), round-0 Fleiss κ dev / test, how the test disputes were resolved | panel stats (syn, dev, test) |
| 5 | Data | "A k-of-n minority convinced the AI panel in r rounds" (One deliberation: a disputed statement, round by round) | the showcase deliberation | as before: excerpt, votes by role per round, arguments that changed minds, outcome; MTSamples credit | showcase file |
| 6 | Models | Systems: two trained models, a distilled student, prompted LLMs | what is compared and why | system table; "why these" + final variants by name (dev rule) | experiment logs, pool manifest, `final_analysis.yaml`, variant record |
| 7 | Method | Method: F2, dev-only thresholds, registration, then a freeze | F2 and why (recall weighs twice: a missed action can harm a patient); dev-only thresholds and choices; three primaries (98.33%); timeline register → freeze → test labels → scored once; second use of the test notes | metric, thresholds, primaries cards; timeline from the registration log, the freeze manifest, the test panel stats and the analysis time | `preregistration.log`, `.ots` count, `results/final_freeze_manifest.json`, test panel stats `created_at`, `final_analysis.json` `created`, read ledger, near-duplicate checks (notes) |
| 8 | Results | "No trained model was significantly better than a prompted LLM on F2" when the highest F2 is a prompted LLM's and no trained-vs-prompted comparison is significant (else "&lt;best&gt; has the highest F2 …") | ranking with CIs, ★ highest F2, our best, baseline | `fig_main_results`; reading line: best trained vs baseline (secondary, 95%: verdict), highest F2; exploratory: the recall difference if significant at 95%, false alarms per note | `final_analysis.json` systems, secondary |
| 9 | Results | "★1, ★2: no significant difference; ★3: look-alike-rich arm lower F2" (from the decisions) | the three registered comparisons, decided on F2 only | 3 cards (F2 pair, ΔF2 [98.33%], decision; exploratory: false alarms per note and PR-AUC; ★3: share of look-alikes among its negatives vs v1); `fig_primary_forest` | primary, `reported_next_to_it`, experiment logs (composition) |
| 10 | Results | "Seed choice moves F2 by up to x, as much as most system gaps" | seed variation; registered sensitivity analyses (exploratory, not independent) | `fig_seed_variation` + caption (intervals hold seeds and dev thresholds fixed; per-seed ★1 ΔF2); table ★1–★3 × label sources; summary: sign and significance across the F2 sensitivity analyses; "under silver labels every registered decision changes" | per-seed systems, sensitivity, label sets |
| 11 | Results | "Cost: &lt;fastest&gt; needs x s per note, k× faster than &lt;baseline&gt;" | latency/cost next to quality | `fig_latency_vs_f2`; table s/note, peak GiB, disk GiB; BERT vs Llama-70B (speed, memory, F2 n.s.); highest-F2 system's memory | `latency.json` + F2, ★2 |
| 12 | Interpretation | "In-hospital plans are the largest source of false alarms of every system" | exploratory error analysis: false alarms by type; recall by action type; what training changed; why it is consistent with, but does not single out, a synthetic shortcut | `fig_fp_by_type`, `fig_recall_by_subtype_key`; hardest action type; highest-F2 system's misses vs false alarms; untrained twin → trained false alarms per type; panel–silver disagreement on in-hospital plans | fp_by_type, recall_by_subtype, label_agreement confusion |
| 13 | Interpretation | "★3 in context: lower F2 at the chosen threshold; ranking no worse" | ★3 with its necessary context; the mechanism as a labelled hypothesis | `fig_deck_lookalikes`; context box: composition (72% vs v1 42%, v1 scored like the without-arm), operating point (tied on dev, PR-AUC n.s., sign reversal at synthetic-dev thresholds), robustness (3 of 8 F2 analyses; n.s. with silver labels), reused notes (midterm unmatched BERT ablation, silver labels); "Hypothesis (not tested)" box | primary P3, arms' real_test/real_dev metrics, sensitivity, experiment logs, `results/metrics/comparisons_real_test.json` |
| 14 | Interpretation | "Thresholds set on synthetic notes do not transfer to real ones" | calibration transfer (exploratory) | `fig_deck_calibration`; LoRA recall at real-dev vs synthetic-dev threshold; synthetic vs real F2; primaries at synthetic-dev thresholds; in-sample dev F2 vs test F2 | operating points, `reported_next_to_it`, midterm synthetic metrics |
| 15 | Interpretation | "Input → output: both final models flag the &lt;look-alike type&gt;" | concrete examples: a synthetic note through the final systems; real-dev failure cases, paraphrased, each cause labelled "Hypothesis (not tested)" | as before (no real_test text or id) | `results/final/examples/` |
| 16 | Cycles | Six improvement cycles: evidence → fix → decision | the cycles and what was decided before any test label | table: labels, training data (v2), tuning, scoring bug, ablation design, real-data gap (S, D); DEBUGGING line | silver agreement, panel syn stats, `acceptance.json`, error taxonomy, variant and ★3 records, invariance logs, dev dry run, run log |
| 17 | Cycles | "Data v2: k of 6 criteria twice, &lt;failed&gt; missed → rejected" | the data-v2 cycle, a negative result | C1–C6 table; pilot / diagnostic / revision / decision boxes | `acceptance.json` |
| 18 | Cycles | "No improvement cycle raised test F2 significantly (exploratory)" | what T1/T2, S, D and real worked examples did on test; v2 never trained | `fig_deck_cycles`; tuning box (dev choice; LoRA-T2 for information only); data-v2 box | secondary pairs, variant choice, systems |
| 19 | Achievements | Achievements and specific future work | the design first, then exploratory results, each with its evidence; future work kept apart | design (synthetic data, AI panel checked on known labels, registered frozen single-read analysis), exploratory (★1 precision / PR-AUC, BERT speed and memory at F2 n.s., the in-hospital-plan bottleneck); future work (real-like plans and medication lists, look-alike share as a knob, human labels, fresh test set, per-specialty results, an in-hospital-plan filter) | dataset summary, panel stats, freeze manifest, read ledger, primaries, latency |
| 20 | Conclusion | research-question answer, e.g. "Answer: no trained model was significantly better on F2" | the registered answer, what it means in practice (exploratory), limits, next step | three columns + take-home banner | primaries, secondaries, systems, sensitivity, latency |

## Hidden backup slides (one builder per row; paginated tables add slides; count: see the build output)

| Title | Content | Source |
|---|---|---|
| Every system on the real test notes | F2 [95% CI], recall, precision, FP/note, PR-AUC, all-found share, threshold of every system (13 per page); unavailable systems say why in a few words ("not run (no predictions)") | `final_analysis.json` systems |
| Every paired comparison | primaries (98.33%) + every secondary (95%), incl. the D pairs: ΔF2, Δrecall, Δprecision, result (13 per page) | primary, secondary |
| Sensitivity analyses of the three primaries | silver and round-0-majority labels (thresholds re-chosen and fixed), unanimous statements, D25 subsets | sensitivity |
| ★3 in full context | composition of the arms and of v1, F2/recall/precision on test, dev F2 and recall, thresholds, PR-AUC, ΔF2 at synthetic-dev thresholds, BERT arms, ★3 model choice; sensitivity and the midterm evidence on the same notes | primary P3, arms, sensitivity, experiment logs, `comparisons_real_test.json` |
| Recall per action type and false-alarm rate per look-alike | `fig_recall_by_subtype` (all headline systems) + FP-rate table | recall_by_subtype, fp_by_type |
| False alarms by type, and the best system's confusion matrix | counts per look-alike type for every headline system; `fig_confusion_best` | fp_by_type, confusion |
| Why the system with the highest F2 gets there (formerly a main slide) | exploratory cards; mechanisms labelled as hypotheses | final analysis, `dev_cases.json` |
| Hypotheses and assumptions (formerly a main slide) | table of the registered hypotheses and design assumptions with their evidence | primary, secondary, variant choice, `acceptance.json` |
| Concrete examples in full (2 slides) | the example note: every planted item (scenario item → sentence → both final systems' scores, ✓/✗) and a whole-note line (flags, false alarms); every real-dev failure case: id and section, error and AI-panel label, paraphrase, scores with their rank among the 1,256 dev statements, the likely cause in full, the contrast statement, the training-data evidence and the totals of all dev errors | `syn_example.json`, `dev_cases.json` |
| AI panel statistics per phase | κ (three decimals: 0.998 is not 1.00), unanimity (one decimal near 100%), resolution, "final label ≠ round-0 majority (of which CRITICAL ↔ not)" = `changed_by_deliberation (binary_changed)` as in the README panel table (dev: 6 (2)), "… won by a round-0 minority / by a label absent in round 0" = `minority_view_won / label_absent_in_round0`, agreement with the reference | panel stats |
| The five judges | each judge's recall/precision vs known labels, κ vs final per phase, changes of mind | panel stats |
| Ablations: look-alikes (L) and relabelling (R) | matched look-alike arms (★3), relabelling R1/R2/R0; ★3 model choice | primary P3, secondary, primary_3_model_choice |
| Real data: worked examples, cross-fit (S), distillation (D) | Llama-70B 2-shot vs zero-shot and vs the trained models; S vs v1 and Llama; D vs BERT, vs its teacher, vs S; LoRA-D (not run unless it ran); D pool and teacher line (notes, statements, near-duplicate maximum, teacher's CRITICAL rate) | secondary, `pool_manifest.json`, `teacher_summary.json` |
| Tuning grid and the final variant | candidates' real-dev PR-AUC, test F2 (information only), choice; final variant vs v1 and vs Llama (before the final analysis: the record's PR-AUC and choice, test columns pending) | variant_choice (or the variant record), secondary |
| Data v2 acceptance check, in full | C1–C6: registered text, threshold, v1, pilot 1 and pilot 2 (prompt versions), real reference; decision, rule and notes from the file | `acceptance.json`, pilot files |
| Stage 2 (exploratory) | `fig_stage2` (recall, false alarms per letter; gold vs Stage-1 lists; lexical, embedding, LLM judge) + data/limits | `stage2_results.json` |
| Synthetic test splits | midterm models on the common 60-note subset of each synthetic test split (the seeded sample the prompted LLMs saw; notes and CRITICAL counts in the header); the source cited on the slide | `results/metrics/<system>.json` → `splits.<split>@llm60` (`consulttrace.eval.evaluate`) |
| Debugging: the scoring bug fix and the memory crashes | max \|Δp\| batch 16 vs 1 for bf16 / float32 TF32 / float32 TF32-off; speed; why it matters; the out-of-memory incidents (when, run, what happened, fix) | invariance logs, `docs/run_log.md` |
| Latency, memory and weights | every measured system incl. single seeds, load and setup times | `latency.json` |
| Limitations, in full | labels (instructor-approved panel), validation, test reuse, training data stays v1, data, synthetic labels, distillation, Stage 2 | protocol, panel protocol, `acceptance.json` |
| Previous work | the slide-version table of the literature review | `docs/literature_review.md` §6 |

## Figures (`visuals/result_figures/`, `final_figures.py`)

`fig_main_results`, `fig_primary_forest`, `fig_confusion_best`, `fig_fp_by_type`, `fig_recall_by_subtype`,
`fig_recall_by_subtype_key`, `fig_panel`, `fig_seed_variation`, `fig_latency_vs_f2`, `fig_v2_cues` (README only: v1, the
last v2 pilot and the real reference on C1–C4), `fig_stage2`. Each takes the loaded inputs, draws at its slide size (text ≥
10.5 pt; shares near 100% with one decimal, `final_figures.pct_label`), carries a source/caption line where needed, and returns None (deleting a stale PNG of the same name) when its inputs
are missing. Per-seed points (`fig_seed_variation`) come from `scored` per-seed systems in `final_analysis.json` whose single
prediction folder is a member of the `lora` / `bert` ensemble (`configs/final_analysis.yaml` lists `bert_s13` … `lora_s15`).

## README figures (`visuals/`, `final_visuals.py`)

* `visuals/visual_abstract.png` — input (constructed statements with label chips) → processing (sections, statements) →
  model (trained BERT and LoRA-Qwen, compared with prompted LLMs and BERT-D; dev threshold) → output (the action-item list)
  → use (discharge letter; Stage 2), an evaluation band (five AI judges checked on synthetic notes with known labels, F2,
  dev thresholds → registered analysis → test notes scored once by the frozen final systems, the second use of the test
  notes) and, only when `results/final/final_analysis.json` exists in final mode, the headline result
  (`final_visuals.headline`): when no trained-vs-prompted comparison is significant, "no model trained on our synthetic
  notes was significantly better than a prompted LLM on F2" with the highest F2 and the best trained system vs the baseline
  (n.s.), then, labelled exploratory, what training did besides F2 (★1's precision and PR-AUC); every number from the JSON.
  Before the final analysis: the research question, without numbers.
* `visuals/pipeline.png` — the detailed version of slide 3's diagram (`draw_pipeline(detail=True)`): synthetic notes with
  data v2 tested and rejected, real notes with the five AI judges, the distillation pool and teacher, the registered
  evaluation (the test box: "60 notes, scored once by the frozen systems"; the subtitle has the full `TEST_USE` phrase) and
  Stage 2.
* Both are a two-slide PPTX in `build/final_visuals/` rendered like the deck (150 dpi); a mock root writes
  `<root>/visuals/`, never `visuals/`. The midterm exporter `report/export_visuals.py` writes its v1 abstract to
  `visuals/visual_abstract_v1.png` (git-ignored).

## Panel showcase file (`results/final/showcase/panel_deliberation_showcase.json`)

```json
{
  "schema_version": 1,
  "phase": "dev",
  "note_id": "mts-1234",
  "statement_id": "mts-1234#57",
  "section": "RECOMMENDATIONS",
  "excerpt": "≤ 25 words of the statement",
  "rounds": [
    {"round": 0, "votes": {"hospitalist": "CRITICAL/MED_START", "pcp": "INPATIENT_PLAN", "consultant": "...",
                           "pharmacist": "...", "toc_nurse": "..."},
                 "arguments": {"hospitalist": "one line (≤ 25 words)", "...": "..."}},
    {"round": 1, "votes": {"...": "..."}, "arguments": {"...": "..."}}
  ],
  "outcome": {"label": "CRITICAL", "subtype": "MED_START", "source": "panel:consensus_r1", "rounds": 1},
  "why_interesting": "≤ 25 words",
  "key_arguments": [{"round": 1, "judge": "consultant"}],
  "context": "optional: one line of clinical context (its first clause goes into the subtitle)",
  "silver_label": "optional: the midterm silver label, shown when the panel overturned it",
  "arguments_note": "optional: present when the arguments are condensed by the authors (the slide says so)"
}
```

* `phase` ∈ `syn | dev | test` (default real); judges are the panel ids (`hospitalist, pcp, consultant, pharmacist,
  toc_nurse`) or their role titles; a vote is `LABEL` or `CRITICAL/SUBTYPE` (as in `final/votes.jsonl`); `outcome` may also
  be the plain final label; `arguments` may hold only the judges whose argument is worth quoting; `key_arguments`
  (optional) picks the arguments to show (default: the judges who changed their label, then the round-0 reasons of the
  judges whose first label was not the final one; at most two, ≤ 22 words each).
* Only a real_dev or synthetic statement is shown (D35 withholds real-test statement text and ids): `phase` `test`, or a
  real (`mts-`) note without `phase` `dev`, renders the PENDING box instead. A real note gets the MTSamples source line
  automatically. The excerpt must be ≤ 25 words (checked). The title states the deliberation's outcome when the final label
  was a round-0 minority ("A 2-of-5 minority convinced the AI panel in 3 rounds"), computed from the votes.
* Candidates: `<phase dir>/transcripts/showcase_candidates.md` (`consulttrace.panel.transcripts`).

## Concrete examples (`results/final/examples/`, `final_examples.py`)

`python -m consulttrace.report.final_examples` scores the final systems exactly as the final analysis does (the registered
final variants of `results/final/variant_choice.json`, now BERT-T1 and LoRA v1: the mean of the three seeds' scores; one
max-F2 threshold on the real_dev statements with the dev reference labels), through the analysis' own reader, which opens
only synthetic dev and real_dev prediction files. `--check` recomputes both files and compares.

* `syn_example.json` — one synthetic dev note (public synthetic text; `syn-neurology-00252`, the note of README §6.11):
  `note`, `systems {bert_best, lora_best: {system, members, threshold_real_dev, threshold_synthetic_dev}}`, `statements`
  (every planted statement plus the `main` ones: `statement_id, item_id, section, text, label, subtype, matched_entity,
  scenario_content, phrasing, main, decisions {role: {score, flagged, correct}}`; `main` = c4, d1, d4) and `note_summary`
  (flags and false alarms over every statement of the note).
* `dev_cases.json` — failure cases of both final systems on real_dev notes, chosen by the authors outside the former
  blind-check notes (`final_examples.DEV_CASES`): `statement_id, note_id, section, phase (real_dev), error (false_alarm |
  miss), main, panel_label, panel_subtype, panel_source, decisions {role: {score, flagged, correct, rank}}, paraphrase,
  cause, cause_full`, optional `contrast` (a statement of the same note whose scores support the cause) and
  `training_evidence`; plus `credit`, `verbatim_check`, `dev_totals` (all dev errors by type) and `section_evidence` (share of
  synthetic actions and look-alikes in plan-type sections; dev actions outside them missed by the final systems). No
  MTSamples text: the paraphrases are the authors' words, and the build fails if a paraphrase or cause shares six or more
  consecutive words with any statement of its note (checked against the git-ignored
  `data/processed/real_statements_panel_dev.jsonl` when it exists). Never a real_test statement or id; the deck refuses a
  case whose `phase` is not `real_dev` or that carries a `text` field (`final_deck.examples_problems`).

## State (2026-12-18, after the registered final analysis)

Every input exists: the registered final analysis (`results/final/final_analysis.json`, mode final, 10:53), the latency
benchmark, the panel statistics of all three phases, the showcase, the examples and the midterm files. `final_deck --final
--render` builds the repository deck `slides/final/ConsultTrace_Final.pptx` (+ `.pdf`): 20 main + 25 hidden backup slides,
no speaker notes (the midterm convention, D33), no placeholder and no layout warning, and refreshes
`visuals/visual_abstract.png` (with the headline result) and `visuals/pipeline.png`. `--with-notes` writes the presenter
copy with the talk script to `build/slides/ConsultTrace_Final_with_notes.pptx` (+ `.pdf`; git-ignored, handed to the
presenters). The PDF contains the backup slides after the main ones.
