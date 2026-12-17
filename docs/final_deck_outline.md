# Final presentation — outline and data sources

Design document of the final talk deck `slides/final/ConsultTrace_Final.pptx` (+ `.pdf`, hidden backup slides included),
built by `src/consulttrace/report/final_deck.py` with the figures of `src/consulttrace/report/final_figures.py`
(→ `visuals/result_figures/`, also for the README). Every number on a slide is read from a result file at build time; a
missing input renders as an amber **PENDING: &lt;what&gt;** box or run, so the deck builds at every stage, and `--final` refuses
to build while any placeholder remains (also for mock inputs and for a dev dry run of the final analysis). Titles are
result-driven once the results exist: the formula is given below as *title rule*, the fallback title as *pending title*.

## Build

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PATH=/opt/homebrew/bin:$PATH
.venv/bin/python -m consulttrace.report.final_deck --render                # slides/final/ConsultTrace_Final.{pptx,pdf}
.venv/bin/python -m consulttrace.report.final_deck --with-notes             # presenter copy → build/slides/ (speaker notes)
.venv/bin/python -m consulttrace.report.final_deck --final --render        # the talk: fails while any PENDING remains
.venv/bin/python -m consulttrace.report.final_figures                      # figures only → visuals/result_figures/
# layout development on FAKE numbers (every slide and figure watermarked MOCK; never written to slides/):
.venv/bin/python -m consulttrace.report.final_figures --write-mock build/mock_final
.venv/bin/python -m consulttrace.report.final_deck --root build/mock_final --with-notes --render
.venv/bin/python -m pytest -q --basetemp=build/pytest_tmp tests/test_final_deck.py
```

`--render` exports the PDF (hidden slides included) and one PNG per slide (`build/final_render/slide_NN.png`) with
LibreOffice + PyMuPDF, exactly like `scripts/render_slides.sh`, except that its LibreOffice profile, font cache and
temporary files live under `build/lo_final/` instead of `/tmp`. The builder prints a WARNING for text that does not fit
its box (wrapped with the real Aptos metrics), tables that reach the footer, subtitles longer than one line, text under
11 pt and main slides with more than 150 words.

## Inputs (paths relative to the repository root)

| Key | File | Written by |
|---|---|---|
| final | `results/final/final_analysis.json` (schema 1) | `consulttrace.eval.final_analysis` (final mode, after the freeze) |
| latency | `results/final/latency.json` | `consulttrace.eval.latency --notes real_dev` |
| showcase | `results/final/showcase/panel_deliberation_showcase.json` (schema below) | the orchestrator |
| panel_syn / panel_dev / panel_test | `data/synthetic/panel_validation/final/stats.json`, `data/real/panel/{dev,test}/final/stats.json` | `consulttrace.panel.stats` |
| v2 | `data/synthetic/v2/acceptance.json` | `consulttrace.gen.v2_acceptance` |
| stage2 | `results/stage2/stage2_results.json` | `consulttrace.stage2.run` |
| invariance logs | `results/experiment_logs/*.json` whose `what` starts "batch-invariance check" | `models.lora_qwen --invariance-check 200` |
| midterm | `results/metrics/*.json`, `results/experiment_logs/{bioclinicalbert,qwen2.5-1.5b_lora}.json`, `results/error_analysis/error_taxonomy.json`, `data/real/annotation/agreement.json`, `reports/eda/eda_stats.json` | midterm pipeline |
| counts | `data/processed/dataset_summary.json`, `data/real/mtsamples_stats.json`, `configs/kb/` | data pipeline |
| registration | `logs/preregistration.log`, `logs/registration/*.ots`, `logs/test_label_reads.jsonl` | the team / `eval.test_lock` |
| design | `configs/final_analysis.yaml` (baseline = `secondary.comparator`), `configs/generation_v2.yaml`, `docs/literature_review.md` | — |

## Main slides (18) — the course guide's seven parts

| # | Part | Title rule (pending title) | Message | Content | Data source |
|---|---|---|---|---|---|
| 1 | 1 | ConsultTrace | — | title, course, team, lecturer, month | — |
| 2 | 1 | The task: find the post-discharge actions, not look-alikes | input → model → output; who uses it; why it matters; metric; final scope | constructed example statements with label chips; 4 cards (users, motivation, objective/metric, scope) | Kripalani range from `docs/literature_review.md` |
| 3 | 1 | Pipeline: train on synthetic notes, test on real ones | labels fixed before the text; real notes only evaluated | synthetic, real and model rows of boxes; "new since the midterm" strip | `dataset_summary.json`, `mtsamples_stats.json`, KB loader |
| 4 | 2 | Six contributions, each backed by a result file | achievements, each with evidence (future work: slide 18) | 6 cards: corpus, AI-panel benchmark, registered answer, improvement cycles, Stage 2, reproducibility | dataset summary, panel syn stats, `final_analysis.json` primary + variant choice, `acceptance.json`, Stage 2, read ledger |
| 5 | 3 | Reference labels: five AI judges, validated on known labels | how the AI-panel labels are made and validated; limits | judges, round 0 / deliberation / fallback; `fig_panel` | panel stats (syn, dev, test) |
| 6 | 3 | One deliberation: a disputed statement, round by round | what deliberation looks like | excerpt (≤ 25 words), votes by role per round, the arguments that changed minds, outcome, why this one; MTSamples source line for real notes | showcase file |
| 7 | 3 | Systems: two trained models, matched controls, prompted LLMs | what is compared and why | system table (training data, key settings, role) | experiment logs, `final_analysis.yaml` |
| 8 | 3 | Evaluation: registered first, test notes opened once | registration, primaries, decision rule, leakage controls | 3 primaries; bootstrap rule; splits, dev-only choices, test lock, disclosed reuse | `preregistration.log` (amendment with the "no panel label / no v2 note / no tuned model" state), `.ots` count, `final_analysis.json` settings + freeze manifest, read ledger |
| 9 | 7 | Five improvement cycles: evidence → fix → re-measure | multiple implementation → evaluation → error analysis → improvement → re-evaluation cycles | table: labels (silver → panel), data (v1 → v2), tuning, scoring bug, ablation design | silver agreement, panel syn stats, `acceptance.json`, error taxonomy, variant choice, invariance logs, primary P3 |
| 10 | 7 | "Data v2 met all six pre-set acceptance criteria" / "met k of 6: rejected" (Data v2: an EDA-driven fix, judged by six pre-set criteria) | the EDA-driven cycle and its pre-registered verdict | `fig_v2_cues` (C1–C4: v1, v2, real, thresholds); C1–C6 table; verdict and effect on dev PR-AUC | `acceptance.json`, variant choice |
| 11 | 4 | "&lt;best&gt; has the highest F2 (x) on the N test notes" (Main results: every system on the real test notes) | ranking, best and baseline marked | `fig_main_results` (F2, recall, precision, 95% CIs; ★ best, baseline line); reading line | `final_analysis.json` systems |
| 12 | 4 | "&lt;P1 phrase&gt;; &lt;P2 phrase&gt;" (Registered answers: the three primary comparisons) | the registered answers | 3 cards (F2 pair, ΔF2 [98.33% CI], decision, synthetic-dev threshold and ΔPR-AUC next to it); `fig_primary_forest` | `final_analysis.json` primary, primary_3_model_choice |
| 13 | 4 | "&lt;type&gt; draw the most false alarms in every system" (False alarms by look-alike type) | per-class analysis | `fig_fp_by_type`, `fig_confusion_best`, best system's hardest subtype | fp_by_type, confusion, recall_by_subtype |
| 14 | 4 | "Cost: &lt;fastest&gt; needs x s per note, &lt;slowest&gt; y s" (Quality vs cost) | latency/cost next to quality | `fig_latency_vs_f2`; table s/note, peak GiB, disk GiB | `latency.json` + F2 |
| 15 | 4 | "Robustness: the decisions hold in k of n label-source checks" (Robustness: seeds and label sources) | variation across seeds; label-source sensitivity | `fig_seed_variation`; ΔF2 per primary under panel / silver / round-0 majority / unanimous; panel–silver κ | per-seed systems, sensitivity, label_agreement |
| 16 | 5 | "Why &lt;best&gt; wins: &lt;reason&gt;" (Interpretation: why the best system wins, where all fail) | why the best won; hard classes; practical meaning; likely causes | 3 cards; `fig_recall_by_subtype`; top midterm error categories (dev only) | final analysis, error taxonomy |
| 17 | 5 | "k of 3 registered hypotheses supported; m assumptions failed" (Hypotheses and assumptions: what held, what did not) | hypotheses supported or not; wrong assumptions; negative results | table: ★1–★3, synthetic → real, v2, T2 targeting, S | primary, secondary S pairs, variant choice, `acceptance.json`, midterm synthetic F2 |
| 18 | 6 | research-question answer, e.g. "Answer: training helps, but prompted LLMs stay ahead" (Conclusion and specific future work) | conclusion, limits, specific future work | what we found / limitations / future work; reproduce line | primary decisions, best system |

## Hidden backup slides (15–18; paginated tables add slides)

| Title | Content | Source |
|---|---|---|
| Every system on the real test notes | F2 [95% CI], recall, precision, FP/note, PR-AUC, all-found share, threshold of every system (13 per page) | `final_analysis.json` systems |
| Every paired comparison | primaries (98.33%) + every secondary (95%): ΔF2, Δrecall, Δprecision, result | primary, secondary |
| Sensitivity analyses of the three primaries | silver and round-0-majority labels (thresholds re-chosen and fixed), unanimous statements, D25 subsets | sensitivity |
| Recall per action type and false-alarm rate per look-alike | `fig_recall_by_subtype` + FP-rate table | recall_by_subtype, fp_by_type |
| AI panel statistics per phase | κ, unanimity, resolution, deliberation changes, agreement with the reference | panel stats |
| The five judges | each judge's recall/precision vs known labels, κ vs final per phase, changes of mind | panel stats |
| Ablations: L, R, S | matched look-alike arms (★3), relabelling R1/R2/R0, cross-fit S; ★3 model choice | primary P3, secondary, primary_3_model_choice |
| Tuning grid and the final variant | candidates' real-dev PR-AUC, test F2 (information only), choice; final variant vs v1 and vs Llama | variant_choice, secondary |
| Data v2 acceptance check, in full | C1–C6 with thresholds, v1, v2, real reference, pass; overall; status | `acceptance.json` |
| Stage 2 (exploratory) | `fig_stage2` (recall, false alarms per letter; gold vs Stage-1 lists; lexical, embedding, LLM judge) + data/limits | `stage2_results.json` |
| Synthetic test splits | midterm models on the three synthetic test splits | `results/metrics/*.json` |
| The batch-invariance bug fix | max \|Δp\| batch 16 vs 1 for bf16 / float32 TF32 / float32 TF32-off; speed | invariance logs |
| Latency, memory and weights | every measured system incl. single seeds, load and setup times | `latency.json` |
| Limitations, in full | labels, validation, test reuse, data, synthetic labels, Stage 2 | protocol, panel protocol |
| Previous work | the slide-version table of the literature review | `docs/literature_review.md` §6 |

## Figures (`visuals/result_figures/`, `final_figures.py`)

`fig_main_results`, `fig_primary_forest`, `fig_confusion_best`, `fig_fp_by_type`, `fig_recall_by_subtype`, `fig_panel`,
`fig_seed_variation`, `fig_latency_vs_f2`, `fig_v2_cues`, `fig_stage2`. Each takes the loaded inputs, draws at its slide size
(text ≥ 10.5 pt), carries a source/caption line, and returns None (deleting a stale PNG of the same name) when its inputs
are missing. Per-seed points (`fig_seed_variation`) come from `scored` per-seed systems in `final_analysis.json` whose single
prediction folder is a member of the `lora` / `bert` ensemble — `configs/final_analysis.yaml` must list them (see below).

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
  "key_arguments": [{"round": 1, "judge": "consultant"}]
}
```

* `phase` ∈ `syn | dev | test` (default real); judges are the panel ids (`hospitalist, pcp, consultant, pharmacist,
  toc_nurse`) or their role titles; a vote is `LABEL` or `CRITICAL/SUBTYPE` (as in `final/votes.jsonl`); `outcome` may also
  be the plain final label; `arguments` may hold only the judges whose argument is worth quoting; `key_arguments`
  (optional) picks the arguments to show (default: the judges who changed their label, then the round-0 reasons of the
  judges whose first label was not the final one; at most two, ≤ 22 words each).
* Prefer a real_dev or synthetic statement (D35 withholds real-test statement text and ids from public versions); a real
  note gets the MTSamples source line automatically. The excerpt must be ≤ 25 words (checked).
* Candidates: `<phase dir>/transcripts/showcase_candidates.md` (`consulttrace.panel.transcripts`).

## What makes `--final` pass (open items for the orchestrator, 2026-12-17)

1. `results/final/final_analysis.json` from the final run (not the dev dry run).
2. Per-seed systems for the seed-variation panel: add to `configs/final_analysis.yaml` six `scored` systems (exploratory,
   no comparison uses them), e.g. `lora_s13: {scored: qwen2.5-1.5b_lora_fp32_s13@realdev}` (… `_s14`, `_s15`) and
   `bert_s13: {scored: bioclinicalbert@realdev}`, `bert_s14: {scored: bioclinicalbert_s14@realdev}`,
   `bert_s15: {scored: bioclinicalbert_s15@realdev}` — before the freeze, so they are in the freeze manifest.
3. `results/final/latency.json` (`eval.latency`, real_dev notes).
4. The batch-invariance logs in `results/experiment_logs/`: `models.lora_qwen --name invariance_bf16 --adapter-from
   qwen2.5-1.5b_lora --invariance-check 200 --seed 13 --score-dtype bfloat16` and the same with `--name invariance_fp32
   --score-dtype float32` (real_dev statements only).
5. The final data-v2 acceptance (`overall` PASS or FAIL) and the panel statistics of phases dev and test.
6. The showcase file above.
