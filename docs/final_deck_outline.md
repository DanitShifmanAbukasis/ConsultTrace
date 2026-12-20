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
analysis (v2, after the methodology review): the registered decisions are on F2 only (P1–P3, 98.33%); precision, recall,
PR-AUC, false alarms, per-type counts, secondaries (95%) and sensitivity analyses are labelled exploratory; "no significant
difference detected" is never equivalence, and a non-significant point difference is never stated as a direction; P3 always
carries its context (look-alike-rich arm, operating point; robustness, reuse of the test notes and its fragility on the hidden
backups "P3 in full context" and "P3 is fragile"); mechanisms are labelled "Hypothesis (not tested)" and, where the
registered counts compare different numbers of flags, checked at matched numbers of flags on real_dev
(`results/final/posthoc_dev_checks.json`); the AI-panel labels are
"checked", not "validated"; the test notes are "scored once by the frozen final systems, the second use of the test notes"
(`final_deck.TEST_USE`); "action items", not "recommendations"; gpt-oss-120b spelled one way in all slide text (figure
labels stay as drawn).

**After two rounds of lecturer reviews** the talk has 17 main slides of about one minute each (the visual abstract is slide 2)
and every "Exploratory: …" sentence, secondary interval and detail lives on the hidden backups (and in the speaker notes of
the presenter copy, which is built into the git-ignored `build/` folder, not the repository). Binding wording: the key
messages v3 (matched-flag checks, P3 fragility, floors on the same labels, silver-label decisions, deliberation in counts,
the open-weight panel check, registration timing). The main slides follow checked type rules
(`final_deck.MIN_PT_ROLE`, `style_warnings`): body text ≥ 18 pt, table cells ≥ 14 pt, chips ≥ 14 pt, teal small headers
14 pt bold, captions and subtitles ≥ 14 pt and the running footer 12 pt, all in `#4A5568` (7.5:1 on white; the proposal's grey `#7D8A94` and
slate `#64748B` are not used there), at most 70 words of slide text (`final_deck.MAX_WORDS`: everything but the running
footer and page number; text inside the figures does not count). No internal codes on main slides (no §, D-numbers,
amendments, A1, T1/T2: said in words). Every text box is named after its role (`ct-body`, `ct-caption`, …) so the checker
can find it. `--final` also refuses a slide or speaker note that shows a real_test note or statement id (the ids come from
the tracked, label-free `data/processed/real80_notes_meta.jsonl`).

## Build

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PATH=/opt/homebrew/bin:$PATH
# the repository deck, WITHOUT speaker notes (the midterm convention, D33; fails while any PENDING or real_test id
# remains; also refreshes the two README figures) → slides/final/ConsultTrace_Final.{pptx,pdf}:
.venv/bin/python -m consulttrace.report.final_deck --render --final
# the presenter copy WITH speaker notes (talk script, sources, details) → build/slides/ConsultTrace_Final_with_notes.{pptx,pdf}
# (git-ignored; handed to the presenters):
.venv/bin/python -m consulttrace.report.final_deck --with-notes --render --final --no-visuals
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
subtitles longer than one line, main slides with more than 70 words and any breach of the talk's type rules above. Four
figures exist only in the deck and are drawn by `final_deck` itself in the style of `final_figures` (into
`build/final_deck_figures/`, embedded in the PPTX): `fig_deck_moves` (what moves F2 besides the model: F2 per training seed,
F2 at the real-dev vs the synthetic-dev threshold, P1–P3 with AI-panel vs silver labels), `fig_deck_lookalikes` (P3 arms:
recall per action type, false alarms per look-alike type), `fig_deck_calibration` (recall, precision, F2 at the
synthetic-dev and real-dev thresholds) and `fig_deck_cycles` (each improvement cycle's ΔF2, Δrecall, Δprecision on test,
95%). The title slide gets a QR code of the repository only when the optional `qrcode` package is installed (it is not a
dependency; without it the URL alone is shown).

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
| variant_record / p3_record | `results/final/variant_choice.json` (`details`), `results/final/ablation_model_choice.json`: the registered dev-only choices (final variants, P3 model), used until the final analysis carries them (its `variant_choice`, `primary_3_model_choice` win) | `eval.final_analysis --choose-variants`, `--choose-ablation-model` |
| ex_syn / ex_dev | `results/final/examples/syn_example.json`, `dev_cases.json` (schema below) | `consulttrace.report.final_examples` |
| invariance logs | `results/experiment_logs/*.json` whose `what` starts "batch-invariance check" | `models.lora_qwen --invariance-check 200` |
| run log | `docs/run_log.md`, table of section "Final milestone … failures": the out-of-memory incidents (rows mentioning memory) | the team |
| midterm | `results/metrics/*.json`, `results/experiment_logs/{bioclinicalbert,qwen2.5-1.5b_lora}.json`, `results/error_analysis/error_taxonomy.json`, `data/real/annotation/agreement.json`, `reports/eda/eda_stats.json` | midterm pipeline |
| counts | `data/processed/dataset_summary.json`, `data/real/mtsamples_stats.json`, `configs/kb/` | data pipeline |
| registration | `logs/preregistration.log`, `logs/registration/*.ots`, `logs/test_label_reads.jsonl` | the team / `eval.test_lock` |
| design | `configs/final_analysis.yaml` (baseline = `secondary.comparator`), `configs/generation_v2.yaml`, `docs/literature_review.md` | — |

## Main slides (17) — in the order the talk answers the course guide

Problem → data → labels → method → results → interpretation and error analysis → improvement cycles → achievements and
future work → the answer: about one minute per slide, ≤ 70 words of slide text each (checked); every exploratory number,
secondary interval and caveat that left a slide is on a hidden backup (and in the presenter copy's notes, `DETAILS:`).
Names: one display name per system (`final_figures.DISPLAY`, plain-word `VARIANT_TAG`), e.g. "untrained Qwen",
"Llama-70B, 2 real examples", "BERT + Llama-labelled consults", "BERT, label smoothing".

| # | Part | Title rule (pending title) | Message | Content | Data source |
|---|---|---|---|---|---|
| 1 | Problem | ConsultTrace | — | title, course, team, the repository URL (linked; a QR code only if the optional `qrcode` package is installed), lecturer, month | — |
| 2 | Problem | ConsultTrace in one picture | the whole project before the details | the README's visual abstract below the slide title (`crop_abstract`: its own title cut; `--render` refreshes it first) | `visuals/visual_abstract.png` (`final_visuals`) |
| 3 | Problem | Task: post-discharge action items, not look-alikes | the per-statement question; why it matters; the research question; prior work and what is new | question banner; "Discharge summaries lack follow-up plans (2–43%), pending test results (65%): Kripalani, JAMA 2007"; research question; one card "Prior work (CLIP; Dalmia 2026): …" / "New: …" | `docs/literature_review.md` (ref. 17, [1], [2]) |
| 4 | Data | Data: synthetic to train, real to evaluate | generation in four steps (knowledge base → labels fixed first → LLM writes the note → checks + cross-family audit); planned → kept; real MTSamples notes (dev / test); "one drug, four labels" | step strip; "2,032 → 1,779" card; real-notes card; four label chips with abridged sentences of one synthetic dev note (`ONE_DRUG`, checked at build time) | `data/synthetic/v1/plan_summary.json` (n_scenarios), `finalize_summary.json` (keep), `dataset_summary.json`, `synthetic_statements.jsonl` |
| 5 | Data | Reference labels: five AI judges, checked on known labels | one model (Claude Opus 5.5, the silver labels' family); the known-label check; deliberation in counts (final right for 6 of 15, round-0 majority 7; every change moved to the round-0 minority view); within-panel κ vs the open-weight panel | judge-model card; known-label card with the deliberation line; "binary κ · real dev: 0.98 within our panel · 0.67 vs an open-weight panel"; the binding reading ("more uncertainty than the panel's internal agreement suggests; does not show which panel is right") | panel stats (syn `reference.*_on_deliberated`, `deliberation`; dev; test), `results/final/panel_open_weight_check.json` |
| 6 | Models | Systems: trained small models vs prompted LLMs | what is compared | five-row table (system, kind, compared with: "untrained Qwen"); seed ensembles and dev thresholds; the exploratory variants are in the backups | experiment logs, `final_analysis.yaml`, variant record |
| 7 | Method | Method: F2, dev-only thresholds, P1–P3 | F2, PR-AUC (area under the precision–recall curve; threshold-free ranking quality); P1–P3 decide; everything else exploratory; the registration timeline | two definition cards; P1–P3 card; timeline "28–29 Nov P1–P3 registered (after the midterm's silver-label results) → 17 Dec protocol v2.1 → 18 Dec 09:14 frozen → 10:52 test labels → 10:53 scored once" | `logs/preregistration.log` (D25, D30, amendment 1; amendment 2), freeze manifest, test panel stats `created_at`, `final_analysis.json` `created` |
| 8 | Results | "No trained model was significantly better than a prompted LLM on F2" | the five headline systems with 95% intervals; the floor on the same labels (never "clear the rule") | `fig_deck_results` (five systems, text ≥ 14 pt, no caption); "Best trained (picked on test): …"; "Floor, same silver labels: plan-section rule 0.516; Llama-70B 0.611 and LoRA-Qwen 0.589 exceed it by 0.07–0.10, below the ≈ 0.1 this test can detect; BERT 0.495, at the rule's level"; subtitle "(first used at the midterm, silver labels)" | `final_analysis.json` (systems, secondary, `sensitivity.label_sets.silver.thresholds_fixed`), `results/metrics/summary.csv` |
| 9 | Results | "P1, P2: no significant difference; P3: look-alike-rich arm lower F2" | the three registered comparisons; power | `fig_primary_forest` + one line each; P3: "lower F2 at its dev threshold; no significant difference in ranking; holds in 3 of 8 sensitivity analyses; repeats the midterm direction on the same notes"; "60 notes cannot detect F2 differences below ≈ 0.1" (median half-width of the primaries' intervals) | primary, `reported_next_to_it`, sensitivity, `comparisons_real_test.json` |
| 10 | Results | What moves F2 besides the model: seed, threshold source, label source | (a) "v1 systems: single-seed F2 spans about 0.1; P3 arm runs vary more, one diverged"; (b) synthetic-dev thresholds cost LoRA over a third of its recall; (c) P1–P3 under AI-panel vs silver labels | three columns; `fig_deck_moves`; banner "Silver labels: every decision changes with thresholds re-chosen, two of three with real-dev thresholds kept." | per-seed systems, both operating points, `sensitivity.label_sets.silver`, `posthoc_dev_checks.json` (`p3_arm_runs`) |
| 11 | Results | "Cost: &lt;fastest&gt; needs x s per note, k× faster than &lt;baseline&gt;" | latency next to quality | `fig_latency_vs_f2`; four-row table; BERT vs Llama-70B (F2 n.s., memory, five times the false alarms) | `latency.json` + F2, P2 |
| 12 | Interpretation | "In-hospital plans are the largest source of false alarms of every system" | why the best system leads (precision) with its labelled hypothesis; what training does at equal flags | `fig_deck_fp` (five systems, ≥ 14 pt); "why gpt-oss-120b leads" card; hypothesis box; "At equal flags (real dev, K = 91), training ranks in-hospital orders higher: 40 vs 32 false alarms; the registered counts compare unequal flags." | fp_by_type, recall, fp_per_note, `posthoc_dev_checks.json` (pair P1) |
| 13 | Interpretation | "No registered hypothesis was supported on F2" | the hypotheses with the README §6.9 verdicts | five-row table | primary, operating points, panel stats |
| 14 | Interpretation | "Both final models flag in-hospital orders whose scope is only implicit" (when the flagged in-hospital plans carry no timing cue, `eda.textfeat.cue_flags`; else "Input → output: both final models flag the &lt;look-alike type&gt;") | one synthetic dev note through the final systems; one real-dev failure, paraphrased; the cause (no timing word, only the context marks it as in-hospital) in the script | label chips, statements, score badges ✓/✗; the real-dev row | `results/final/examples/` |
| 15 | Cycles | "Six improvement cycles; none raised test F2 significantly" | each cycle's change, decided before any real_test AI-panel label, with its test ΔF2 (exploratory) | table: cycle · evidence, change, test ΔF2 | secondary pairs, variant choice, `acceptance.json` |
| 16 | Achievements | Achievements and specific future work | ACHIEVED with evidence pointers (look-alike taxonomy → 4, public 80-note benchmark → 5, pre-registered negative result → 9, in-hospital-plan diagnosis → 12, Stage 2: 92% of omissions found, synthetic); NEXT (four steps with size, method and metric); WOULD DO DIFFERENTLY ("Test plan-section realism (real-vs-synthetic classifier) before generating; keep a never-used test set.") | three cards; the future work in full and the realism check (C5) explained in the notes | dataset summary, panel stats, primaries, `stage2_results.json` |
| 17 | Conclusion | research-question answer, e.g. "Answer: no trained model was significantly better on F2" | the registered answer (≤ 60 words), the caveat, the repository URL; no new result | answer banner; caveat "AI-made labels: an open-weight panel agrees only moderately (binary κ 0.67); with silver labels every decision changes with thresholds re-chosen, two of three with them kept"; repository link | primaries, secondaries, sensitivity, `panel_open_weight_check.json` |

## Hidden backup slides (one builder per row; paginated tables add slides; count: see the build output)

| Title | Content | Source |
|---|---|---|
| The pipeline in one diagram (formerly main slide 3) | `draw_pipeline` (compact; data v2 box red: "2 pilots → rejected"; test box "scored once"); subtitle with `TEST_USE` | `dataset_summary.json`, `mtsamples_stats.json`, KB loader, `acceptance.json`, `pool_manifest.json` |
| "A k-of-n minority convinced the AI panel in r rounds" (formerly main slide 5) | the showcase deliberation: the statement as a paraphrase (italic, "(paraphrase; MTSamples.com)", never in quotation marks), votes by role per round, arguments that changed minds, outcome; MTSamples credit | showcase file |
| AI panel statistics per phase | κ (three decimals: 0.998 is not 1.00), unanimity (one decimal near 100%), resolution, "final label ≠ round-0 majority (of which CRITICAL ↔ not)" = `changed_by_deliberation (binary_changed)` as in the README panel table (dev: 6 (2)), "… won by a round-0 minority / by a label absent in round 0" = `minority_view_won / label_absent_in_round0`, agreement with the reference | panel stats |
| The five judges | each judge's recall/precision vs known labels, κ vs final per phase, changes of mind | panel stats |
| "Open-weight panel check: moderate agreement (binary κ 0.67)" | the registered optional check (Mistral-Small-3.2-24B, same five prompts, round 0, real dev, after the freeze; changes no decision): agreement and κ (six-way, binary) with note-level intervals, CRITICAL ours / open-weight / both, the action-item ↔ in-hospital-plan boundary (18 of 24 binary disagreements), within-panel round-0 κ, silver vs each panel; the binding reading | `results/final/panel_open_weight_check.json` |
| Systems and key settings (formerly main slide 6) | the system table with training data, key settings and role; why these systems; final variants by name | experiment logs, pool manifest, `final_analysis.yaml`, variant record |
| Every system on the real test notes | F2 [95% CI], recall, precision, FP/note, PR-AUC, all-found share, threshold (scientific notation below 0.001, e.g. 1.3e-4) of every system (13 per page); unavailable systems say why in a few words | `final_analysis.json` systems |
| Every paired comparison | primaries (98.33%) + every secondary (95%), incl. the D pairs: ΔF2, Δrecall, Δprecision, result (13 per page) | primary, secondary |
| Floors on the same labels (context, not part of the registered analysis) | test notes, silver labels: plan-section rule, TF-IDF + LR, majority class and the final systems (thresholds fixed); real dev, AI-panel labels (in-sample): the rule 0.458 and TF-IDF + LR 0.596 (re-scored from their stored predictions, as notebook 02) vs LoRA-Qwen 0.628, BERT 0.640, untrained Qwen 0.442; the BERT − rule midterm ΔF2 | `results/metrics/summary.csv`, `sensitivity.label_sets.silver.thresholds_fixed`, `comparisons_real_test.json`, `nb_helpers.evaluate_real_dev` |
| "Seed choice moves F2 by up to x, as much as most system gaps" (formerly a main slide) | `fig_seed_variation` (per-seed P1 ΔF2 in the caption); P1–P3 × label sources; sign and significance across the F2 sensitivity analyses | per-seed systems, sensitivity |
| Sensitivity analyses of the three primaries | silver and round-0-majority labels (thresholds re-chosen and fixed), unanimous statements, D25 subsets | sensitivity |
| Threshold source: synthetic-dev vs real-dev thresholds (formerly a main slide) | `fig_deck_calibration`; LoRA recall at both thresholds; synthetic vs real F2; primaries at synthetic-dev thresholds; in-sample dev F2 vs test F2 | operating points, `reported_next_to_it`, midterm synthetic metrics |
| Latency, memory and weights | every measured system incl. single seeds, load and setup times | `latency.json` |
| "P3 in context: lower F2 at the dev threshold, ranking n.s." (formerly a main slide) | `fig_deck_lookalikes`; context box: composition (72% vs v1 42%, v1's F2 close to the without-arm's), operating point (close on dev, PR-AUC n.s., sign reversal at synthetic-dev thresholds), robustness (3 of 8 F2 analyses; n.s. with silver labels), reused notes (midterm unmatched BERT ablation, silver labels); the matched-flag box (calibration, not ranking; the drug-distrust hypothesis withdrawn) | primary P3, arms' real_test/real_dev metrics, sensitivity, experiment logs, `results/metrics/comparisons_real_test.json` |
| "P3 is fragile: calibration, an unstable arm run, threshold uncertainty" | the arms at the same number of flags on real dev (action items and new drugs found, real_dev PR-AUC); the six LoRA arm runs (synthetic-dev and real_dev PR-AUC, final / lowest validation loss; the diverged run in red); the three reasons in words | `results/final/posthoc_dev_checks.json` (pairs P3, `p3_arm_runs`) |
| P3 in full context | composition of the arms and of v1, F2/recall/precision on test, dev F2 and recall, thresholds, PR-AUC, ΔF2 at synthetic-dev thresholds, BERT arms, P3 model choice; sensitivity and the midterm evidence on the same notes | primary P3, arms, sensitivity, experiment logs, `comparisons_real_test.json` |
| Recall per action type and false-alarm rate per look-alike | `fig_recall_by_subtype` (all headline systems) + FP-rate table | recall_by_subtype, fp_by_type |
| False alarms by type, and the best system's confusion matrix | counts per look-alike type for every headline system; `fig_confusion_best` | fp_by_type, confusion |
| Why the system with the highest F2 gets there | exploratory cards; mechanisms labelled as hypotheses | final analysis, `dev_cases.json` |
| Hypotheses and assumptions, in full | every registered hypothesis and design assumption with its evidence (P1–P3 at 98.33%, the rest 95%) | primary, secondary, variant choice, `acceptance.json` |
| Concrete examples in full (2 slides) | the example note: every planted item (scenario item → sentence → both final systems' scores, ✓/✗) and a whole-note line (flags, false alarms); every real-dev failure case: id and section, error and AI-panel label, paraphrase, scores with their rank among the 1,256 dev statements, the likely cause in full, the contrast statement, the training-data evidence and the totals of all dev errors | `syn_example.json`, `dev_cases.json` |
| "A hand-written note: exactly its four action items flagged" (only when `examples/README.md` exists) | the inference example `python -m consulttrace.predict examples/demo_consult_note.txt`: the action items and look-alikes with every frozen system's score and threshold, the closest call (an in-hospital plan just below a threshold), and the caveat: a plainly worded hand-written note, easier than the real notes, not an evaluation | `examples/README.md` (recorded output, intended labels; parsed, never re-run), thresholds from `final_analysis.json` |
| Six improvement cycles: evidence → fix → decision (formerly a main slide) | table: labels, training data (v2), tuning, scoring bug, ablation design, real-data gap (S, D); DEBUGGING line | silver agreement, panel syn stats, `acceptance.json`, `results/error_analysis/error_taxonomy_public.json`, variant and P3 records, invariance logs, dev dry run, run log |
| What each improvement cycle did on test (formerly a main slide) | `fig_deck_cycles`; tuning box (dev choice; LoRA-T2 for information only); data-v2 box | secondary pairs, variant choice, systems |
| "Data v2: k of 6 criteria twice, &lt;failed&gt; missed → rejected" (formerly a main slide) | C1–C6 table; pilot / diagnostic / revision / decision boxes | `acceptance.json` |
| Data v2 acceptance check, in full | C1–C6: registered text, threshold, v1, pilot 1 and pilot 2 (prompt versions), real reference; decision, rule and notes from the file | `acceptance.json`, pilot files |
| Ablations: look-alikes (L) and relabelling (R) | matched look-alike arms (P3), relabelling R1/R2/R0; P3 model choice | primary P3, secondary, primary_3_model_choice |
| Real data: worked examples, cross-fit (S), distillation (D) | Llama-70B, 2 real examples vs zero-shot and vs the trained models; S vs v1 and Llama; D vs BERT, vs its teacher, vs S; LoRA-D (not run unless it ran); D pool and teacher line (notes, statements, near-duplicate maximum, teacher's CRITICAL rate) | secondary, `pool_manifest.json`, `teacher_summary.json` |
| Tuning grid and the final variant | candidates' real-dev PR-AUC, test F2 (information only), choice; final variant vs v1 and vs Llama (before the final analysis: the record's PR-AUC and choice, test columns pending) | variant_choice (or the variant record), secondary |
| Stage 2 (exploratory) | `fig_stage2` (recall, false alarms per letter; gold vs Stage-1 lists; lexical, embedding, LLM judge) + data/limits | `stage2_results.json` |
| Synthetic test splits | midterm models on the common 60-note subset of each synthetic test split (the seeded sample the prompted LLMs saw; notes and CRITICAL counts in the header); the source cited on the slide | `results/metrics/<system>.json` → `splits.<split>@llm60` (`consulttrace.eval.evaluate`) |
| Debugging: the scoring bug fix and the memory crashes | max \|Δp\| batch 16 vs 1 for bf16 / float32 TF32 / float32 TF32-off; speed; why it matters; the out-of-memory incidents (when, run, what happened, fix) | invariance logs, `docs/run_log.md` |
| Limitations, in full | labels (instructor-approved panel), validation, test reuse, training data stays v1, data, synthetic labels, distillation, Stage 2 | protocol, panel protocol, `acceptance.json` |
| Previous work | the slide-version table of the literature review | `docs/literature_review.md` §6 |

The registration timeline in full (protocol v2.1, amendments, timestamp proofs, the test-label read ledger, the
near-duplicate checks of D) is in `logs/preregistration.log`, `logs/registration/`, `logs/test_label_reads.jsonl` and the
README (§5.3); the method slide shows its five steps.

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
  (n.s.), then, labelled exploratory, what training did besides F2 (P1's precision and PR-AUC); every number from the JSON.
  Before the final analysis: the research question, without numbers.
* `visuals/pipeline.png` — the detailed version of the backup pipeline diagram (`draw_pipeline(detail=True)`): synthetic notes with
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
  "excerpt": "≤ 25 words: for a real (mts-) note, a paraphrase in the authors' words, or under six words",
  "excerpt_kind": "paraphrase (required for a real-note excerpt of six or more words)",
  "credit": "MTSamples.com (optional: the credit shown after a paraphrase)",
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
  automatically. The excerpt must be ≤ 25 words (checked); a real-note excerpt of six or more words must be a paraphrase
  (`excerpt_kind` starting with "paraphrase", checked: the publication rule shows real_dev text only paraphrased or under six
  words). A paraphrase is shown in italics followed by "(paraphrase; MTSamples.com)", never in quotation marks as if
  verbatim. The title states the deliberation's outcome when the final label was a round-0 minority ("A 2-of-5 minority
  convinced the AI panel in 3 rounds"), computed from the votes. The slide is a hidden backup.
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
--render` first refreshes `visuals/visual_abstract.png` (with the headline result; shown on main slide 2) and
`visuals/pipeline.png`, then builds the repository deck `slides/final/ConsultTrace_Final.pptx` (+ `.pdf`): 17 main + 38
hidden backup slides, no speaker notes (the midterm convention, D33), no placeholder and no layout warning. `--with-notes` writes the presenter
copy with the talk script to `build/slides/ConsultTrace_Final_with_notes.pptx` (+ `.pdf`; git-ignored, handed to the
presenters). The PDF contains the backup slides after the main ones.
