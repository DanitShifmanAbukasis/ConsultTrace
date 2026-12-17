# Final presentation — outline and data sources

Design document of the final talk deck `slides/final/ConsultTrace_Final.pptx` (+ `.pdf`, hidden backup slides included),
built by `src/consulttrace/report/final_deck.py` with the figures of `src/consulttrace/report/final_figures.py`
(→ `visuals/result_figures/`, also for the README) and, for the README's two key figures, `src/consulttrace/report/final_visuals.py`
(→ `visuals/visual_abstract.png`, `visuals/pipeline.png`, drawn with the deck's own boxes and numbers). Every number on a slide
is read from a result file at build time; a missing input renders as an amber **PENDING: &lt;what&gt;** box or run, so the deck
builds at every stage, and `--final` refuses to build while any placeholder remains (also for mock inputs and for a dev dry
run of the final analysis). Titles are result-driven once the results exist: the formula is given below as *title rule*, the
fallback title as *pending title*.

## Build

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PATH=/opt/homebrew/bin:$PATH
.venv/bin/python -m consulttrace.report.final_deck --render                # slides/final/ConsultTrace_Final.{pptx,pdf}
.venv/bin/python -m consulttrace.report.final_deck --with-notes --render   # presenter copy → build/slides/ (speaker notes)
.venv/bin/python -m consulttrace.report.final_deck --final --render        # the talk: fails while any PENDING remains
.venv/bin/python -m consulttrace.report.final_figures                      # figures only → visuals/result_figures/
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
subtitles longer than one line, text under 11 pt and main slides with more than 150 words.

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
| invariance logs | `results/experiment_logs/*.json` whose `what` starts "batch-invariance check" | `models.lora_qwen --invariance-check 200` |
| run log | `docs/run_log.md`, table of section "Final milestone … failures": the out-of-memory incidents (rows mentioning memory) | the team |
| midterm | `results/metrics/*.json`, `results/experiment_logs/{bioclinicalbert,qwen2.5-1.5b_lora}.json`, `results/error_analysis/error_taxonomy.json`, `data/real/annotation/agreement.json`, `reports/eda/eda_stats.json` | midterm pipeline |
| counts | `data/processed/dataset_summary.json`, `data/real/mtsamples_stats.json`, `configs/kb/` | data pipeline |
| registration | `logs/preregistration.log`, `logs/registration/*.ots`, `logs/test_label_reads.jsonl` | the team / `eval.test_lock` |
| design | `configs/final_analysis.yaml` (baseline = `secondary.comparator`), `configs/generation_v2.yaml`, `docs/literature_review.md` | — |

## Main slides (18) — the course guide's seven parts

| # | Part | Title rule (pending title) | Message | Content | Data source |
|---|---|---|---|---|---|
| 1 | 1 | ConsultTrace | — | title, course, team, lecturer, month | — |
| 2 | 1 | The task: find the post-discharge actions, not look-alikes | input → model → output; who uses it; why it matters; metric; final scope | constructed example statements with label chips; 4 cards (users, motivation, objective/metric, scope) | Kripalani range from `docs/literature_review.md` |
| 3 | 1 | Pipeline: train on synthetic notes, test once on real ones | labels fixed before the text; real notes only evaluated; one pipeline diagram | four rows of boxes (`draw_pipeline`, compact): synthetic notes (v1; data v2 box red: "2 pilots → rejected"), real notes with the 5 AI judges, unlabelled real notes for D (pool → Llama teacher → BERT-D), models and registered evaluation (classify → dev thresholds → freeze → test once → Stage 2) | `dataset_summary.json`, `mtsamples_stats.json`, KB loader, `acceptance.json`, `pool_manifest.json` |
| 4 | 2 | Six contributions, each backed by a result file | achievements, each with evidence (future work: slide 18) | 6 cards: corpus, AI-panel benchmark, registered answer, improvement cycles (data v2 decision, final variants, BERT-D − BERT), Stage 2, reproducibility | dataset summary, panel syn stats, `final_analysis.json` primary + variant choice + secondary `bert_D − bert`, `acceptance.json`, Stage 2, read ledger |
| 5 | 3 | Reference labels: five AI judges, validated on known labels | how the AI-panel labels are made and validated; limits; instructor approval (D41) | judges, round 0 / deliberation / fallback; `fig_panel`; validation line, round-0 unanimity per real phase (PENDING until the test phase exists) | panel stats (syn, dev, test) |
| 6 | 3 | "A k-of-n minority convinced the AI panel in r rounds" when the final label was a round-0 minority (One deliberation: a disputed statement, round by round) | what deliberation looks like | excerpt (≤ 25 words); subtitle: note, section, first clause of `context`; votes by role per round (labels; the subtype is in the outcome); the arguments that changed minds (condensed, `arguments_note`); outcome, decided by, what it overturned (round-0 majority, `silver_label`); MTSamples source line for real notes | showcase file |
| 7 | 3 | Systems: two trained models, a distilled student, prompted LLMs | what is compared and why | system table: BERT, LoRA, untrained twin, BERT-D (student), Llama-70B (baseline, D's teacher), gpt-oss-120B, Llama-70B + 2 real dev notes; "why these" | experiment logs, pool manifest, `final_analysis.yaml` |
| 8 | 3 | Evaluation: registered first, test notes opened once | registration, primaries, decision rule, leakage controls | 3 primaries; bootstrap rule; splits, dev-only choices, test lock, near-duplicate checks (D pool and v2 exemplars: max 5-gram Jaccard vs cut-off), disclosed reuse | `preregistration.log` (amendment with the "no panel label / no v2 note / no tuned model" state), `.ots` count, `final_analysis.json` settings + freeze manifest, read ledger, `pool_manifest.json`, `v2_exemplar_pool_vs_real_test.json` |
| 9 | 7 | Six improvement cycles: evidence → fix → re-measure | multiple implementation → evaluation → error analysis → improvement → re-evaluation cycles; debugging | table: labels (silver → panel), training data (v1 → v2, two pilots → rejected), tuning (→ final variants), scoring bug (bf16 → float32), ablation design (→ ★3), real-data gap (dev F2 BERT vs Llama → distillation D → BERT-D − BERT); one DEBUGGING line: the out-of-memory crashes, their runs and the shared fix | silver agreement, panel syn stats, `acceptance.json`, error taxonomy, variant choice, invariance logs, primary P3, dev dry run, secondary `bert_D − bert`, run log |
| 10 | 7 | "Data v2: k of 6 criteria twice, &lt;failed&gt; missed → rejected" / "Data v2 met all six pre-set acceptance criteria" (Data v2: an EDA-driven fix, judged by six pre-set criteria) | the EDA → fix → pilot → diagnostic → revision → pilot 2 → registered decision cycle, a negative result | C1–C6 table: threshold, v1, pilot 1, pilot 2 (C5 = AUC drop v1 − v2; failures red); story boxes: pilot 1, diagnostic → the one revision (dictated voice), pilot 2, registered decision | `acceptance.json` (`decision`, `pilot_history`), pilot files |
| 11 | 4 | "&lt;best&gt; has the highest F2 (x) on the N test notes" (Main results: every system on the real test notes) | ranking, best and baseline marked | `fig_main_results` (F2, recall, precision, 95% CIs; ★ best, baseline line; BERT-D and LoRA-D appear when the analysis has them); reading line | `final_analysis.json` systems (`MAIN_SET`) |
| 12 | 4 | "&lt;P1 phrase&gt;; &lt;P2 phrase&gt;" (Registered answers: the three primary comparisons) | the registered answers | 3 cards (F2 pair, ΔF2 [98.33% CI], decision, synthetic-dev threshold and ΔPR-AUC next to it); `fig_primary_forest` | `final_analysis.json` primary, primary_3_model_choice |
| 13 | 4 | "&lt;type&gt; draw the most false alarms in every system" (False alarms by look-alike type) | per-class analysis | `fig_fp_by_type`, `fig_confusion_best`, best system's hardest subtype | fp_by_type, confusion, recall_by_subtype |
| 14 | 4 | "Cost: &lt;fastest&gt; needs x s per note, &lt;slowest&gt; y s" (Quality vs cost) | latency/cost next to quality | `fig_latency_vs_f2`; table s/note, peak GiB, disk GiB | `latency.json` + F2 |
| 15 | 4 | "Robustness: the decisions hold in k of n label-source checks" (Robustness: seeds and label sources) | variation across seeds; label-source sensitivity | `fig_seed_variation`; ΔF2 per primary under panel / silver / round-0 majority / unanimous; panel–silver κ | per-seed systems, sensitivity, label_agreement |
| 16 | 5 | "Why &lt;best&gt; wins: &lt;reason&gt;" (Interpretation: why the best system wins, where all fail) | why the best won; hard classes; the real-dev-shot finding; practical meaning; likely causes | 4 cards (why the best wins; where all systems fail; real examples in the prompt: Llama-70B zero-shot → 2 real dev notes as examples, F2, ΔF2 [95%], false alarms per note and the look-alike type behind the extra ones; practical meaning); `fig_recall_by_subtype_key` (best, best trained, baseline); top false-alarm and miss categories of the dev error analysis | final analysis (incl. `llama`, `llama_realdev_shot`, secondary `llama_realdev_shot − llama`), error taxonomy |
| 17 | 5 | "k of 3 registered hypotheses supported; m assumptions failed" (Hypotheses and assumptions: what held, what did not) | hypotheses supported or not; wrong assumptions; negative results | table: ★1–★3; synthetic → real; notes made real-like (v2: not met); T2 targeting; S; D (and BERT-D vs its teacher); real worked examples for Llama | primary, secondary (S, D, real-dev-shot pairs), variant choice, `acceptance.json`, midterm synthetic F2 |
| 18 | 6 | research-question answer, e.g. "Answer: training helps, but prompted LLMs stay ahead" (Conclusion and specific future work) | conclusion, limits, lesson, specific future work | what we found / limitations · lesson (incl. "training data stays v1"; "do differently: pilot-test realism before generating the corpus") / future work (human labels on disputed statements, filter + verifier, restyled plans judged by C5, MIMIC-IV letters) | primary decisions, best system, `acceptance.json` |

## Hidden backup slides (one builder per row; paginated tables add slides; count: see the build output)

| Title | Content | Source |
|---|---|---|
| Every system on the real test notes | F2 [95% CI], recall, precision, FP/note, PR-AUC, all-found share, threshold of every system (13 per page); unavailable systems say why in a few words ("not run (no predictions)") | `final_analysis.json` systems |
| Every paired comparison | primaries (98.33%) + every secondary (95%), incl. the D pairs: ΔF2, Δrecall, Δprecision, result (13 per page) | primary, secondary |
| Sensitivity analyses of the three primaries | silver and round-0-majority labels (thresholds re-chosen and fixed), unanimous statements, D25 subsets | sensitivity |
| Recall per action type and false-alarm rate per look-alike | `fig_recall_by_subtype` (all headline systems) + FP-rate table | recall_by_subtype, fp_by_type |
| AI panel statistics per phase | κ, unanimity, resolution, deliberation changes, agreement with the reference | panel stats |
| The five judges | each judge's recall/precision vs known labels, κ vs final per phase, changes of mind | panel stats |
| Ablations: look-alikes (L) and relabelling (R) | matched look-alike arms (★3), relabelling R1/R2/R0; ★3 model choice | primary P3, secondary, primary_3_model_choice |
| Real data: worked examples, cross-fit (S), distillation (D) | Llama-70B 2-shot vs zero-shot and vs the trained models; S vs v1 and Llama; D vs BERT, vs its teacher, vs S; LoRA-D (not run unless it ran); D pool and teacher line (notes, statements, near-duplicate maximum, teacher's CRITICAL rate) | secondary, `pool_manifest.json`, `teacher_summary.json` |
| Tuning grid and the final variant | candidates' real-dev PR-AUC, test F2 (information only), choice; final variant vs v1 and vs Llama | variant_choice, secondary |
| Data v2 acceptance check, in full | C1–C6: registered text, threshold, v1, pilot 1 and pilot 2 (prompt versions), real reference; decision, rule and notes from the file | `acceptance.json`, pilot files |
| Stage 2 (exploratory) | `fig_stage2` (recall, false alarms per letter; gold vs Stage-1 lists; lexical, embedding, LLM judge) + data/limits | `stage2_results.json` |
| Synthetic test splits | midterm models on the three synthetic test splits | `results/metrics/*.json` |
| Debugging: the scoring bug fix and the memory crashes | max \|Δp\| batch 16 vs 1 for bf16 / float32 TF32 / float32 TF32-off; speed; why it matters; the out-of-memory incidents (when, run, what happened, fix) | invariance logs, `docs/run_log.md` |
| Latency, memory and weights | every measured system incl. single seeds, load and setup times | `latency.json` |
| Limitations, in full | labels (instructor-approved panel), validation, test reuse, training data stays v1, data, synthetic labels, distillation, Stage 2 | protocol, panel protocol, `acceptance.json` |
| Previous work | the slide-version table of the literature review | `docs/literature_review.md` §6 |

## Figures (`visuals/result_figures/`, `final_figures.py`)

`fig_main_results`, `fig_primary_forest`, `fig_confusion_best`, `fig_fp_by_type`, `fig_recall_by_subtype`,
`fig_recall_by_subtype_key`, `fig_panel`, `fig_seed_variation`, `fig_latency_vs_f2`, `fig_v2_cues` (README only: v1, the
last v2 pilot and the real reference on C1–C4), `fig_stage2`. Each takes the loaded inputs, draws at its slide size (text ≥
10.5 pt), carries a source/caption line where needed, and returns None (deleting a stale PNG of the same name) when its inputs
are missing. Per-seed points (`fig_seed_variation`) come from `scored` per-seed systems in `final_analysis.json` whose single
prediction folder is a member of the `lora` / `bert` ensemble (`configs/final_analysis.yaml` lists `bert_s13` … `lora_s15`).

## README figures (`visuals/`, `final_visuals.py`)

* `visuals/visual_abstract.png` — input (constructed statements with label chips) → processing (sections, statements) →
  model (trained BERT and LoRA-Qwen, compared with prompted LLMs and BERT-D; dev threshold) → output (the action-item list)
  → use (discharge letter; Stage 2), an evaluation band (five AI judges, F2, dev thresholds → freeze → test once) and, only
  when `results/final/final_analysis.json` exists in final mode, the headline result (registered answer, best F2, best
  trained, baseline); before that the research question, without numbers.
* `visuals/pipeline.png` — the detailed version of slide 3's diagram (`draw_pipeline(detail=True)`): synthetic notes with
  data v2 tested and rejected, real notes with the five AI judges, the distillation pool and teacher, the registered
  evaluation and Stage 2.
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

## What makes `--final` pass (state of 2026-12-17, evening)

Available and read: the showcase file, the panel statistics of the synthetic validation and of real dev, the batch-invariance
logs, the data-v2 decision with its pilot history, the D pool manifest and the teacher summary, the exemplar leakage check,
Stage 2 (with the full LLM-judge run), the midterm files. Still PENDING (the build lists every placeholder left in
`slides/final/ConsultTrace_Final.pptx` and prints their number):

1. `results/final/final_analysis.json` from the final run (not the dev dry run): every result slide and backup, the
   registered answer, the final variants, the ★3 model choice and ★3, BERT-D (D) and the real-dev-shot finding, seeds
   and sensitivity.
2. `results/final/latency.json` (`eval.latency`, real_dev notes): the cost slide and its backup.
3. `data/real/panel/test/final/stats.json` (`panel.stats --phase test`): the test-phase panel numbers.

Then `final_deck --final --render` builds the talk (it also refreshes the two README figures, the visual abstract now with
the headline result) and `final_readme` the README blocks.
