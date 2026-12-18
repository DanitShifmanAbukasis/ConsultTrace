#!/usr/bin/env bash
# Build the written report (paper/ConsultTrace_paper.pdf):
#   1. regenerate paper/numbers.tex from the result files (python -m consulttrace.report.paper_numbers): the registered
#      final analysis results/final/final_analysis.json when it exists, else its dev dry run (the PDF then carries a red
#      DRAFT banner);
#   2. regenerate the paper-sized figures paper/figures/*.pdf from the same files (python -m
#      consulttrace.report.paper_figures; vector PDFs at the text width, no text under 8 pt);
#   3. compile paper/ConsultTrace_paper.tex with tectonic (it fetches missing LaTeX packages and runs BibTeX itself and
#      writes only the PDF: no .aux/.log/.bbl files are left in paper/);
#   4. report LaTeX problems (undefined references or citations, overfull boxes), any TODO(final) placeholder left, the
#      abstract's length in characters (arXiv's abstract field takes at most 1,920) and the number of main-text pages
#      (the pages before the references; needs pdftotext and pdfinfo from poppler, else skipped).
#
# Usage (from anywhere):  bash scripts/build_paper.sh [--source PATH]
#   --source PATH   final-analysis JSON to read instead of the default (passed to paper_numbers and paper_figures)
# Environment: PYTHON (default .venv/bin/python), TECTONIC (default: tectonic on PATH).
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
TECTONIC="${TECTONIC:-$(command -v tectonic || true)}"
if [ -z "$TECTONIC" ]; then
  echo "tectonic not found: install it (https://tectonic-typesetting.github.io) or set TECTONIC=/path/to/tectonic" >&2
  exit 2
fi
FIG_ARGS=()
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  if [ "${ARGS[$i]}" = "--source" ] && [ $((i + 1)) -lt ${#ARGS[@]} ]; then
    FIG_ARGS=(--analysis "${ARGS[$((i + 1))]}")
  fi
done
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg

echo "== 1/4 numbers: paper/numbers.tex"
"$PY" -m consulttrace.report.paper_numbers "$@"

echo "== 2/4 figures: paper/figures/"
"$PY" -m consulttrace.report.paper_figures ${FIG_ARGS[@]+"${FIG_ARGS[@]}"}

echo "== 3/4 compile: paper/ConsultTrace_paper.pdf"
LOG="$(cd paper && "$TECTONIC" --chatter minimal ConsultTrace_paper.tex 2>&1)" || { echo "$LOG"; echo "LaTeX build FAILED" >&2; exit 1; }

echo "== 4/4 checks"
PROBLEMS="$(printf '%s\n' "$LOG" | grep -E "undefined|Overfull|Citation|multiply defined|Missing character" || true)"
if [ -n "$PROBLEMS" ]; then
  printf '%s\n' "$PROBLEMS"
else
  echo "no undefined reference or citation, no overfull box, no missing character"
fi
TODOS="$(grep -cE "TODO\(final\)|\\\\finaltodo" paper/ConsultTrace_paper.tex || true)"
echo "TODO(final) placeholders left in paper/ConsultTrace_paper.tex: ${TODOS}"
"$PY" -m consulttrace.report.paper_numbers --abstract-length "$@"
if command -v pdftotext > /dev/null && command -v pdfinfo > /dev/null; then
  PAGES="$(pdfinfo paper/ConsultTrace_paper.pdf | awk '/^Pages:/ {print $2}')"
  REF=""
  for ((p = 1; p <= PAGES; p++)); do
    if pdftotext -f "$p" -l "$p" -layout paper/ConsultTrace_paper.pdf - | grep -qE '^ *References *$'; then REF="$p"; break; fi
  done
  if [ -n "$REF" ]; then
    FIRST="$(pdftotext -f "$REF" -l "$REF" -layout paper/ConsultTrace_paper.pdf - | grep -m1 -E '[^[:space:]]' | sed 's/^ *//; s/ *$//')"
    MAIN=$([ "$FIRST" = "References" ] && echo $((REF - 1)) || echo "$REF")
    echo "pages: ${PAGES}; main text: ${MAIN} pages (the references start on page ${REF})"
  else
    echo "pages: ${PAGES}; no References heading found"
  fi
else
  echo "pdftotext/pdfinfo not found: page count skipped"
fi
echo "written: paper/ConsultTrace_paper.pdf ($(grep -q '\\draftnumberstrue' paper/numbers.tex && echo 'DRAFT: dev dry-run numbers' || echo 'registered final analysis'))"
