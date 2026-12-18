# `consulttrace.report` — decks, figures, README blocks and notebook helpers

Every module here *reads* result files and writes a presentation artifact (slides, figures, README blocks); none computes a
metric of its own: numbers come from the pipeline's outputs (`results/`, `data/`, `reports/eda/eda_stats.json`), and a
missing input is shown as missing ("—", an amber PENDING box, or a "pending" line), never filled by hand. Run any module
from the repository root as `PYTHONPATH=src .venv/bin/python -m consulttrace.report.<module>`. Nothing in this folder was
moved or renamed for the final milestone: the midterm builders stay where they are, so the midterm deck stays reproducible.

## Final milestone

| Module | Builds | Inputs | Notes |
|---|---|---|---|
| `final_deck.py` | the final talk `slides/final/ConsultTrace_Final.pptx` (+ `.pdf` with `--render`): 17 main slides (slide 2: the visual abstract) plus hidden backup slides; the repository deck has **no speaker notes** (the midterm convention, D33) | `final_figures.Inputs` (below) | `--final` refuses to build while any PENDING box, real_test id, mock input or dev dry run remains; the builder warns on any breach of the talk's type rules (body ≥ 18 pt, tables, captions and subtitles ≥ 14 pt in `#4A5568`, ≤ 70 words per main slide) and on overflow; `--with-notes` writes the presenter copy with the talk script and the exploratory details to `build/slides/ConsultTrace_Final_with_notes.pptx` (git-ignored); design document: `docs/final_deck_outline.md` |
| `final_figures.py` | the figures of the final talk and the README → `visuals/result_figures/fig_*.png` | `results/final/final_analysis.json`, `results/final/latency.json`, the AI-panel statistics, `data/synthetic/v2/acceptance.json`, `results/stage2/stage2_results.json`, midterm metrics and logs (`Inputs`, paths in `REL`) | a figure whose inputs are missing is skipped and its stale PNG deleted; `--write-mock DIR` writes a fake, watermarked input tree for layout tests (never into `results/`) |
| `final_readme.py` | the generated result blocks of `README.md` (between `<!-- results:<block>:start -->` and `<!-- results:<block>:end -->`) | the same result files, read only (never a real_test label or prediction file) | `--analysis` chooses the final-analysis JSON (the dev dry run is labelled DEV DRY RUN in every block); `--check` exits 1 when a block is stale; `--print <block>` prints one block |
| `final_visuals.py` | the README's overview figures `visuals/visual_abstract.png` and `visuals/pipeline.png`, in the final deck's design | `results/final/final_analysis.json` (the result sentence) | `--final` refuses mock or missing inputs |
| `final_examples.py` | the concrete examples of the final talk and README §6.11: one synthetic note in → out, three paraphrased real_dev failure cases → `results/final/examples/*.json` | synthetic statements and predictions; real_dev predictions and panel labels (never real_test) | real_dev excerpts paraphrased or < 6 words (D35/D36) |
| `example_figures.py` | the README's concrete-example figures `visuals/example_synthetic_note.png`, `visuals/example_input_output.png` and `visuals/example_real_note_before_after.png` (matplotlib, the final figures' design, no slide footer) | `data/synthetic/v1/{scenarios,notes_final}.jsonl`, `data/processed/synthetic_statements.jsonl`, `results/final/examples/*.json`, `results/final/tables/thresholds.csv`; for the real note the git-ignored MTSamples text (real_dev lines only, through `gen.prompts.load_real_dev_notes`) and `data/real/labels/real80_panel_dev.jsonl` | replaces the midterm-slide screenshots that `export_visuals` used to copy; real text only as paraphrases or real_dev excerpts of at most five words, checked across neighbouring excerpts (D35/D36); fails if a figure names a real_test note; without the MTSamples text the real-note figure is skipped and its PNG kept |
| `paper_figures.py` | the paper's six figures as vector PDFs at its text width → `paper/figures/` (built by `scripts/build_paper.sh`) | `results/final/final_analysis.json` and the other result files |
| `paper_numbers.py` | every number of the written report as LaTeX macros → `paper/numbers.tex` (built by `scripts/build_paper.sh`) | `results/final/final_analysis.json` (fallback: the dev dry run, with a DRAFT banner), latency, panel statistics, Stage 2, data-v2 acceptance | `--check` exits 1 if `numbers.tex` is stale |
| `nb_helpers.py` | loaders and metric glue of `notebooks/01_data_exploration.ipynb` and `notebooks/02_baseline.ipynb` | committed, text-free files only | reuses `consulttrace.eval.final_analysis` (as its `--dev-dry-run`) and `consulttrace.eval.evaluate`; refuses real_test |
| `deck_lib.py` | the shared slide design (geometry, typography, colours of the approved proposal; label and split names) | — | used by every deck builder, the final deck included, and by the EDA's naming table |

## Midterm (kept unchanged; the midterm deck stays reproducible)

The submitted midterm talk is `slides/midterm/ConsultTrace_Midterm_short_v4.pptx` (+ PDF), built by
**`build_short_deck_v4`**. Each version builds on the previous one, which stays unchanged:

| Module | Builds | Builds on |
|---|---|---|
| `build_short_deck_v4.py` | **the submitted midterm talk** (v4): v3 plus a source line on the three slides that quote real MTSamples notes (D35) | `build_short_deck_v3` |
| `build_short_deck_v3.py` | v3: the v2 talk without speaker notes (`--with-notes` writes a presenter copy to `build/`), closing slide pointing to the README (D33) | `build_short_deck_v2` |
| `build_short_deck_v2.py` | v2: the short talk with the midterm revision's corrections (D31) | slides and helpers of `build_midterm_deck_v2`, `deck_results_v2`, `talk_notes_v2` |
| `build_midterm_deck_v2.py`, `deck_results_v2.py`, `talk_notes_v2.py` | the revised full midterm deck (v2), its data/EDA/results slides and its talk script | `deck_lib` |
| `results_figures_v2.py` | the v2 forest plots of the paired comparisons (`reports/results/figures/*_v2.png`) | `results/metrics/` |
| `visual_abstract_v2.py` | the midterm visual abstract (`build/visual_abstract_v2.pptx`; exported to `visuals/visual_abstract_v2.png`) | `deck_lib` |
| `build_midterm_deck.py`, `build_short_deck.py`, `deck_results.py`, `talk_notes.py`, `visual_abstract.py` | the first (v1) midterm decks and visual abstract (their decks are git-ignored, not part of the submission) | `deck_lib` |
| `results_figures.py` | the midterm result figures (`reports/results/figures/`, `reports/results/results_tables.md`) | `results/metrics/` |
| `readme_tables.py` | the generated blocks of the *midterm* README (markers `GLANCE`, `DATASET_TABLE`, `RESULTS_TABLE`, `FINDINGS`); the final README has none of these markers, so it changes nothing there | `results/metrics/`, the v2 deck helpers |
| `export_visuals.py` | the midterm README figures in `visuals/` (pipeline, the v1 visual abstract) rendered from the v1 decks; the example figures moved to `example_figures` | `scripts/render_slides.sh` |

The v1 builders are still imported by `scripts/post_experiments.sh` (which runs `results_figures`, `readme_tables`,
`build_midterm_deck`, `build_short_deck` and `export_visuals`), by `export_visuals`, by the EDA's naming table
(`consulttrace.eda.style`) and by `tests/test_core.py`; that is why they stay (decision D34).
