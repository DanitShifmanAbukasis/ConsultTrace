#!/usr/bin/env bash
# Render a .pptx to PDF (LibreOffice, headless) and to one PNG per slide (PyMuPDF), for visual QA.
# Hidden slides (the backup slides) are exported too, so PDF page n = slide n and the PDF carries the backups as an appendix.
# Usage: bash scripts/render_slides.sh slides/midterm/ConsultTrace_Midterm_short_v4.pptx [out_dir]
#   default out_dir: build/render/<deck name>/ (git-ignored); paths are resolved against the CALLER's directory.
# PYTHON overrides the interpreter.
set -euo pipefail
abs() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PPTX="$(abs "$1")"; STEM="$(basename "${PPTX%.*}")"
OUT="$(abs "${2:-$ROOT/build/render/$STEM}")"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
cd "$ROOT"
mkdir -p "$OUT"
rm -f "$OUT"/slide_*.png "$OUT/$STEM.pdf"
FONTCONFIG_FILE="$ROOT/configs/fontconfig/fonts.conf" soffice --headless --norestore -env:UserInstallation=file:///tmp/lo_profile_ct \
  --convert-to 'pdf:impress_pdf_Export:{"ExportHiddenSlides":{"type":"boolean","value":"true"}}' --outdir "$OUT" "$PPTX" >/dev/null 2>&1
PDF="$OUT/$STEM.pdf"
"$PY" - "$PDF" "$OUT" <<'PY'
import sys, pymupdf as fitz
pdf, out = sys.argv[1], sys.argv[2]
doc = fitz.open(pdf)
for i, page in enumerate(doc, 1):
    page.get_pixmap(dpi=110).save(f"{out}/slide_{i:02d}.png")
print(f"{len(doc)} slides -> {out}")
PY
