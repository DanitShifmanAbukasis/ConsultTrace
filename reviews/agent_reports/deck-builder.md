# deck-builder — the final presentation, its figures and the build/render chain (final milestone)

Agent report, 2026-12-17. Scope (owned): new `src/consulttrace/report/final_deck.py`, new
`src/consulttrace/report/final_figures.py`, `slides/final/` (deck + PDF), `visuals/result_figures/`,
`docs/final_deck_outline.md`, new `tests/test_final_deck.py`, scratch under `build/`, this report. No existing file was
modified (deck_lib.py unchanged: no new helper was needed; the midterm builders untouched). No git commit, no GPU, no
sub-agent.

**Test firewall.** `consulttrace.eval.final_analysis` was never run in final mode and nothing was computed on real_test.
The deck reads `results/final/final_analysis.json` only (absent today → PENDING). The midterm metric files are loaded with
their `real_*` splits dropped at load time (`final_figures.Inputs`), so no silver real-test number can reach a slide; the
deck shows real-test numbers only from the final analysis. To learn the real output schema, the runner's **dev dry run**
was executed once on the toy project of `tests/test_final_analysis.py` in `build/schema_probe/` (toy data only, deleted
afterwards). Layout work used fake inputs (`build/mock_final/`, every slide watermarked "MOCK DATA — FAKE NUMBERS").

## 1. What was built

| Path | Content |
|---|---|
| `src/consulttrace/report/final_figures.py` | `Inputs` (every input loaded once from a root; missing file = None), display names, 10 figure functions, `write_mock` (a complete fake input tree following the documented schemas: final_analysis schema 1, latency.json, panel stats, v2 acceptance, Stage 2, invariance logs, showcase) and a CLI |
| `src/consulttrace/report/final_deck.py` | `FinalDeck` (deck_lib.Deck + PENDING placeholders, notes, layout checks), 18 main + 15 backup slide builders (backup tables paginate), `--final`, `--with-notes`, `--render`, MOCK watermark, metadata |
| `slides/final/ConsultTrace_Final.{pptx,pdf}` | the deck built now: 18 main + 15 hidden backups, 43 PENDING placeholders (list in §4); PDF includes the backups |
| `visuals/result_figures/` | the figures whose inputs exist today: `fig_panel.png` (synthetic validation), `fig_v2_cues.png` (v1 vs real; v2 pending), `fig_stage2.png` |
| `docs/final_deck_outline.md` | slide-by-slide title rule, message, content and data source; inputs; showcase schema; what `--final` needs |
| `tests/test_final_deck.py` | 9 tests (toy roots in pytest temp folders) |

## 2. Design decisions

1. **Course guide → slides.** Part 1: slides 2–3; part 2: 4; part 3: 5–8; part 7 (effort): 9–10 (placed before the results
   so that the final numbers read as the outcome of the cycles); part 4: 11–15; part 5: 16–17; part 6: 18. Backups: full
   system table, every comparison, sensitivity, per-subtype/per-type rates, panel per phase, judges, ablations L/R/S,
   tuning grid, v2 acceptance in full, Stage 2, synthetic splits, bug fix, latency, limitations, prior work.
2. **Result-driven titles** are generated from the decisions (e.g. P1/P2 phrases, best system, k of n checks); each has a
   neutral fallback while its input is missing. The research-question answer on slide 18 follows a fixed rule
   (`rq_answer`) from P1, P2 and the best system's family.
3. **Every number from a file**, including the counts in subtitles (notes, statements, level 98.33% from
   `settings.primary_level`, bootstrap resamples, registration time from `logs/preregistration.log`, Kripalani 2–43%
   from `docs/literature_review.md`). Hard-coded: only design facts (judge roles, the registered primaries' wording,
   method names).
4. **Placeholders.** `FinalDeck.pend()` / `pending_box()` record every placeholder; a post-pass colours every inline
   "PENDING: …" run bold amber and fills table cells amber, so a placeholder is visible wherever it sits. `--final` fails
   on any placeholder, on a MOCK root and on a `dev_dry_run` final_analysis.json; a MOCK deck is never written to
   `slides/`.
5. **Rendering without /tmp.** `scripts/render_slides.sh` puts the LibreOffice profile in `/tmp/lo_profile_ct` and its
   fontconfig cache in `/tmp` (forbidden in this environment), so `final_deck --render` does the same conversion
   (ExportHiddenSlides, PyMuPDF PNGs at 110 dpi) with profile, font cache and TMPDIR under `build/lo_final/`.
6. **Layout checker** (`layout_warnings`): wraps every text box and table cell with the real Aptos metrics (PIL) and warns
   when text overflows its box or a table reaches the footer; also > 150 words per main slide (deck_lib already warns for
   < 11 pt and long subtitles). Final state: no warning on either deck.
7. **Seed variation** needs per-seed systems in the final analysis (it reports ensembles only). The figure takes them from
   `scored` systems whose single folder is an ensemble member — see open point 2.
8. **Hypotheses slide** includes negative results by construction: the three primaries (verdict supported / not supported
   / contradicted), the synthetic → real assumption (fails when every real 95% interval lies below the model's synthetic
   F2), v2, T2 targeting and S.
9. **Showcase slide** schema (documented in the outline and in `final_deck.SHOWCASE_SCHEMA`): votes as `LABEL` or
   `CRITICAL/SUBTYPE` like `votes.jsonl`, judges by panel id or role title, optional `key_arguments`; the excerpt must be
   ≤ 25 words (checked); a real note gets the MTSamples source line. Verified with a synthetic transcript
   (`syn-hematology_oncology-00024#7`, built in a scratch copy only).

## 3. Layout issues found and fixed (visual inspection of every rendered slide, mock and real)

* Figures: overlapping point labels in the latency scatter (now an obstacle-aware placer with leader lines); captions
  colliding with x tick labels (main results, forest, panel); legends overlapping the caption in the panel figure;
  clipped long bold y labels (adaptive left margin); value labels inside error bars (forest); "0%" for tiny shares
  (now "<1%").
* Slides: 11 subtitles longer than one line (shortened); 8 main slides above 150 words (trimmed); a decision run that
  wrapped mid-phrase in the primary cards (own line now); tables tightened to fit above the footer; amber inline
  placeholders that were invisible black text before.
* Content: registration subtitle now names the amendment whose logged state is "no panel label, no v2 note, no tuned
  model" (amendment 2, 10:59), not the latest line; invariance logs distinguished by dtype and TF32 setting.

## 4. Pending (43 placeholders today, grouped by input)

| Input | Slides |
|---|---|
| `results/final/final_analysis.json` (final run) | 4, 9, 11–13, 15–18, backups 19–22, 25–26 |
| showcase file | 6 |
| final v2 acceptance (PASS / FAIL, not provisional) | 4, 9, 10, 17, backup 27 |
| `results/final/latency.json` | 14, backup 31 |
| batch-invariance logs (bf16 and float32) | 9, backup 30 |
| per-seed systems in the final analysis | 15 |

Already filled from existing files: task, pipeline, contributions 1/2/5, panel slide (synthetic validation finalized at
12:16: 952 statements, CRITICAL recall 0.99, precision 0.92), systems, protocol, cycles rows 1 and evidence columns,
v1 and real values of the v2 criteria, panel and judge backups (synthetic column), Stage 2, synthetic splits,
limitations, prior work.

## 5. Commands

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PATH=/opt/homebrew/bin:$PATH
.venv/bin/python -m consulttrace.report.final_deck --render            # deck + PDF + build/final_render/slide_NN.png
.venv/bin/python -m consulttrace.report.final_deck --with-notes         # presenter copy → build/slides/
.venv/bin/python -m consulttrace.report.final_deck --final --render     # the talk version (fails while PENDING remains)
.venv/bin/python -m consulttrace.report.final_figures --write-mock build/mock_final
.venv/bin/python -m consulttrace.report.final_deck --root build/mock_final --with-notes --render   # full layout, fake numbers
.venv/bin/python -m pytest -q --basetemp=build/pytest_tmp tests/test_final_deck.py
```

## 6. Verification

* `tests/test_final_deck.py`: 9 passed (complete mock → 0 placeholders, backups hidden, every figure drawn, every slide
  watermarked; notes only with `--with-notes`, 2–5 sentences each; empty root → amber placeholders, no figure, `--final`
  and the CLI fail and write nothing; complete unmarked inputs pass `--final`, MOCK and dry-run inputs fail; no MOCK deck
  in `slides/`; stale figures removed; schema-derived quantities; showcase schema; layout checker and inline highlight).
  With `tests/test_core.py`: 30 passed.
* Builds: real deck 6 s (+ ~15 s render); mock deck with notes 0 placeholders, 0 warnings.

## 7. Open points for the orchestrator

1. Fill `results/final/showcase/panel_deliberation_showcase.json` (schema in the outline; candidates in
   `<phase>/transcripts/showcase_candidates.md`). Prefer a real_dev statement (D35 withholds real-test text).
2. Add six exploratory per-seed `scored` systems to `configs/final_analysis.yaml` **before the freeze** (they then enter
   the freeze manifest): `lora_s13/14/15` = `qwen2.5-1.5b_lora_fp32_s1{3,4,5}@realdev`, `bert_s13/14/15` =
   `bioclinicalbert{,_s14,_s15}@realdev`. Without them slide 15 keeps a placeholder.
3. Write the invariance logs into `results/experiment_logs/` (`models.lora_qwen --invariance-check 200`, bf16 and
   float32; real_dev only) — the code-train smoke logs went to a session folder outside the repository.
4. The README can embed `visuals/result_figures/*.png` (rebuilt by `final_figures` or by every deck build).
5. `scripts/render_slides.sh` writes to `/tmp`; if that matters elsewhere, point its profile and font cache to `build/` as
   `final_deck.render` does.
