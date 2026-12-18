# The written report (arXiv-style paper)

`ConsultTrace_paper.pdf` is the project's written report: an arXiv-style paper (abstract; introduction, related work, task,
data, systems and design, results, discussion, limitations, ethics and AI use, conclusion in 10 pages; references;
appendices with the data, training, AI-panel (with the open-weight check), registration, sensitivity, secondary, post-hoc
real_dev, error, latency and Stage-2 details) by
Danit Shifman Abukasis and David Levin. It is the concise, argued version of the repository [README](../README.md) and
agrees with it in every number: both are generated from the same result files with the same formatting helpers.

| File | What it is |
|---|---|
| `ConsultTrace_paper.tex` | the paper's source; it types no measured number |
| `numbers.tex` | **generated**: every measured or computed number as a LaTeX macro (do not edit by hand) |
| `figures/*.pdf` | **generated**: the paper's figures, vector PDFs drawn at the text width (6.3 in) with no text under 8 pt |
| `references.bib` | the bibliography: the works listed and verified in [docs/literature_review.md](../docs/literature_review.md) §7, the model and dataset sources the README credits, and four LLM-as-a-judge papers verified on their arXiv and proceedings pages (the URLs are in the file) |
| `ConsultTrace_paper.pdf` | the built paper |

## Build

```bash
bash scripts/build_paper.sh                 # numbers.tex + figures/, compile, report LaTeX problems and the checks below
bash scripts/build_paper.sh --source PATH   # read another final-analysis JSON
```

The script needs the project's `.venv` (or `PYTHON=...`) and [tectonic](https://tectonic-typesetting.github.io) on the
`PATH` (or `TECTONIC=/path/to/tectonic`); tectonic fetches missing LaTeX packages, runs BibTeX itself and leaves only the
PDF in `paper/`. After compiling it reports undefined references or citations, overfull boxes, any `TODO(final)`
placeholder, the abstract's length (arXiv's abstract field takes at most 1,920 characters; `paper_numbers
--abstract-length` expands the number macros) and the number of main-text pages (with `pdftotext`/`pdfinfo` from poppler).
A missing figure is drawn as a grey placeholder box instead of failing the build.

## Where the numbers come from

`python -m consulttrace.report.paper_numbers` ([source](../src/consulttrace/report/paper_numbers.py)) writes
`numbers.tex`: macros such as `\BestFtwo`, `\PoneDeltaFtwo`, `\PanelKappaDev`, `\LatencyBertNote` and whole table rows
such as `\MainRowsPrompted`. It formats every value with the helpers of the README's generated blocks
(`consulttrace.report.final_readme`); it recomputes no metric, and its only arithmetic is on reported values (a recall
from its counts, false alarms per note, speed-ups from the latency table, counts over the sensitivity analyses, the
half-widths of the primary intervals, the median gain of the real_dev over the synthetic-dev threshold over the scored
systems of `tables/systems.csv`, the in-sample real_dev minus real_test F2 gap over the distinct systems, and counts read
off confusion matrices: the deliberated statements and the open-weight disagreements). Results are read from

1. `--source PATH`, if given; else
2. `results/final/final_analysis.json`, the registered final analysis on the 60 real_test notes, when it exists; else
3. `results/final/dev_dry_run/final_analysis.json`, its dry run on the 20 real_dev notes (same schema, in-sample).

The other inputs are the public, text-free summaries the README cites (data and panel statistics, the deliberation
showcase, the data-v2 acceptance files, latency, Stage 2, the silver-label scores of the earlier analysis, the post-hoc
real_dev checks `results/final/posthoc_dev_checks.json` and the open-weight panel check
`results/final/panel_open_weight_check.json`, ...). The AI-panel statistics of the real_test notes are read only for a
final-mode analysis. The header of `numbers.tex` lists the
SHA-256 of every input, so

```bash
PYTHONPATH=src .venv/bin/python -m consulttrace.report.paper_numbers --check   # exit 1 if numbers.tex is missing or stale
PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_paper_numbers.py tests/test_paper_figures.py
```

fail as soon as a result file changes or the registered final analysis appears. A missing input gives `---` or a
"pending" table row, never an undefined macro.

## Where the figures come from

`python -m consulttrace.report.paper_figures` ([source](../src/consulttrace/report/paper_figures.py)) draws the paper's
figures from the same result files, reusing the input loading and drawing helpers of the slide figures
(`consulttrace.report.final_figures`, which draws them at slide size for the deck and the README): the overview (Figure 1:
the task, the study design and, for the registered final analysis only, its result), the main systems, the primary
comparisons P1–P3, the false alarms by look-alike type, the AI panel and latency against F2. Every figure is a vector PDF
at the paper's text width with text of at least 8 pt and no title inside the image (the caption carries it); an unchanged
input gives a byte-identical file. `tests/test_paper_figures.py` checks the size, the font sizes, that no text is clipped,
that there is no title and that the primaries are labelled P1–P3.

## Draft and final

The paper is built from the registered final analysis (`results/final/final_analysis.json`, 60 real_test notes, AI-panel
labels); its interpretation follows the key messages shared with the README and the slides. Without that file the
generator falls back to the dev dry run and sets `\draftnumberstrue`: the PDF then shows a red **DRAFT** banner on page 1
and a red notice in the Results section, draws the result figures as placeholders (their numbers would not match the
dry-run text), and the overview figure shows no result. The registration timeline of Appendix D comes from
`logs/preregistration.log` and `logs/test_label_reads.jsonl`. `scripts/build_paper.sh` reports any `TODO(final)`
placeholder left in the source (there is none).

## Publication rules

The paper follows the repository's rules for MTSamples and the sealed test set: no real_test statement text or identifier
appears; real_dev statements are only paraphrased (no span of six or more words; credited to MTSamples.com); synthetic
examples are quoted verbatim.
