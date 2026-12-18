# The written report (mini-paper)

`ConsultTrace_paper.pdf` is the project's written report: an arXiv-style mini-paper (abstract, introduction, related work,
task, data, systems, experimental design, results, discussion, limitations, ethics and AI use, conclusion, appendices) by
Danit Shifman Abukasis and David Levin. It is the concise, argued version of the repository [README](../README.md) and
agrees with it in every number: both are generated from the same result files with the same formatting helpers.

| File | What it is |
|---|---|
| `ConsultTrace_paper.tex` | the paper's source; it types no measured number |
| `numbers.tex` | **generated**: every measured or computed number as a LaTeX macro (do not edit by hand) |
| `references.bib` | the bibliography: only works listed and verified in [docs/literature_review.md](../docs/literature_review.md) §7, plus the model and dataset sources the README credits |
| `ConsultTrace_paper.pdf` | the built paper |

## Build

```bash
bash scripts/build_paper.sh                 # regenerate numbers.tex, compile, report LaTeX problems
bash scripts/build_paper.sh --source PATH   # read another final-analysis JSON
```

The script needs the project's `.venv` (or `PYTHON=...`) and [tectonic](https://tectonic-typesetting.github.io) on the
`PATH` (or `TECTONIC=/path/to/tectonic`); tectonic fetches missing LaTeX packages, runs BibTeX itself and leaves only the
PDF in `paper/`. Figures come from `visuals/` and `visuals/result_figures/`; a missing figure is drawn as a grey
placeholder box instead of failing the build.

## Where the numbers come from

`python -m consulttrace.report.paper_numbers` ([source](../src/consulttrace/report/paper_numbers.py)) writes
`numbers.tex`: macros such as `\BestFtwo`, `\PoneDeltaFtwo`, `\PanelKappaDev`, `\LatencyBertNote` and whole table rows
such as `\MainRowsPrompted`. It formats every value with the helpers of the README's generated blocks
(`consulttrace.report.final_readme`); it recomputes no metric, and its only arithmetic is on reported values (a recall
from its counts, false alarms per note, speed-ups from the latency table, counts over the sensitivity analyses). Results
are read from

1. `--source PATH`, if given; else
2. `results/final/final_analysis.json`, the registered final analysis on the 60 real_test notes, when it exists; else
3. `results/final/dev_dry_run/final_analysis.json`, its dry run on the 20 real_dev notes (same schema, in-sample).

The other inputs are the public, text-free summaries the README cites (data and panel statistics, the deliberation
showcase, the data-v2 acceptance files, latency, Stage 2, ...). The AI-panel statistics of the real_test notes are read only
for a final-mode analysis. The header of `numbers.tex` lists the SHA-256 of every input, so

```bash
PYTHONPATH=src .venv/bin/python -m consulttrace.report.paper_numbers --check   # exit 1 if numbers.tex is missing or stale
PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_paper_numbers.py
```

fail as soon as a result file changes or the registered final analysis appears. A missing input gives `---` or a
"pending" table row, never an undefined macro.

## Draft and final

The paper is built from the registered final analysis (`results/final/final_analysis.json`, 60 real_test notes, AI-panel
labels); its interpretation follows the key messages shared with the README and the slides. Without that file the
generator falls back to the dev dry run and sets `\draftnumberstrue`: the PDF then shows a red **DRAFT** banner on page 1
and a red notice in the Results section, and draws the figures of the final analysis as placeholders, because their
numbers would not match the dry-run text. The figures come from

```bash
PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_figures   # writes visuals/result_figures/
```

and the registration timeline of Appendix D from `logs/preregistration.log` and `logs/test_label_reads.jsonl`.
`scripts/build_paper.sh` reports any `TODO(final)` placeholder left in the source (there is none).

## Publication rules

The paper follows the repository's rules for MTSamples and the sealed test set: no real_test statement text or identifier
appears; real_dev statements are only paraphrased (credited to MTSamples.com); synthetic examples are quoted verbatim.
