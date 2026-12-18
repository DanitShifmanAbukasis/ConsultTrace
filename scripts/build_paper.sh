#!/usr/bin/env bash
# Build the written report (paper/ConsultTrace_paper.pdf):
#   1. regenerate paper/numbers.tex from the result files (python -m consulttrace.report.paper_numbers): the registered
#      final analysis results/final/final_analysis.json when it exists, else its dev dry run (the PDF then carries a red
#      DRAFT banner);
#   2. compile paper/ConsultTrace_paper.tex with tectonic (it fetches missing LaTeX packages and runs BibTeX itself and
#      writes only the PDF: no .aux/.log/.bbl files are left in paper/);
#   3. report LaTeX problems (undefined references or citations, overfull boxes) and any TODO(final) placeholder left.
#
# Usage (from anywhere):  bash scripts/build_paper.sh [--source PATH]
#   --source PATH   final-analysis JSON to read instead of the default (passed to paper_numbers)
# Environment: PYTHON (default .venv/bin/python), TECTONIC (default: tectonic on PATH).
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
TECTONIC="${TECTONIC:-$(command -v tectonic || true)}"
if [ -z "$TECTONIC" ]; then
  echo "tectonic not found: install it (https://tectonic-typesetting.github.io) or set TECTONIC=/path/to/tectonic" >&2
  exit 2
fi

echo "== 1/3 numbers: paper/numbers.tex"
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 "$PY" -m consulttrace.report.paper_numbers "$@"

echo "== 2/3 compile: paper/ConsultTrace_paper.pdf"
LOG="$(cd paper && "$TECTONIC" --chatter minimal ConsultTrace_paper.tex 2>&1)" || { echo "$LOG"; echo "LaTeX build FAILED" >&2; exit 1; }

echo "== 3/3 checks"
PROBLEMS="$(printf '%s\n' "$LOG" | grep -E "undefined|Overfull|Citation|multiply defined|Missing character" || true)"
if [ -n "$PROBLEMS" ]; then
  printf '%s\n' "$PROBLEMS"
else
  echo "no undefined reference or citation, no overfull box, no missing character"
fi
TODOS="$(grep -cE "TODO\(final\)|\\\\finaltodo" paper/ConsultTrace_paper.tex || true)"
echo "TODO(final) placeholders left in paper/ConsultTrace_paper.tex: ${TODOS}"
echo "written: paper/ConsultTrace_paper.pdf ($(grep -q '\\draftnumberstrue' paper/numbers.tex && echo 'DRAFT: dev dry-run numbers' || echo 'registered final analysis'))"
