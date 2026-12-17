"""Text-free copies of the real-note files, so that the reported metrics can be recomputed without MTSamples text
(decision D36).

The real-note statement file and the note file hold the MTSamples text, so they are git-ignored (README §4.3). Recomputing
the metrics needs only their ids, splits, labels and metadata. This module writes two projections of them, with every
text field removed and every row, id, label and value otherwise unchanged:
  data/processed/real_statements_silver_notext.jsonl   real_statements_silver.jsonl without text / prev_text / next_text
  data/processed/real80_notes_meta.jsonl                real80.jsonl without text / raw_text / sample_name / description
  data/processed/real_statements_<panel set>_notext.jsonl   the same projection of the final-phase panel label sets
                                                        (panel_dev, panel_dev_r0maj, panel, panel_r0maj), when built
The evaluation code reads the full files when they are present and falls back to these copies otherwise
(real_statements_path, real_notes_path). Steps that need the text itself (the real-dev error lists of the error analysis,
the EDA, the decks, the annotation tools) still need the full files.

Usage:  PYTHONPATH=src python -m consulttrace.real.text_free           # write both copies from the full files
        PYTHONPATH=src python -m consulttrace.real.text_free --check   # exit 1 if a copy differs from the full file
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"
REAL = ROOT / "data" / "real"
STATEMENT_TEXT = ("text", "prev_text", "next_text")
NOTE_TEXT = ("text", "raw_text", "sample_name", "description")
OPTIONAL_LABEL_SETS = ("panel_dev", "panel_dev_r0maj", "panel", "panel_r0maj")  # copied only when their full file exists


def real_statements_path(labels: str = "silver") -> Path:
    """The real-note statement file: the full one if present, else its text-free copy."""
    full = PROCESSED / f"real_statements_{labels}.jsonl"
    return full if full.exists() else PROCESSED / f"real_statements_{labels}_notext.jsonl"


def real_notes_path() -> Path:
    """The real-note file: data/real/real80.jsonl if present, else its text-free copy."""
    full = REAL / "real80.jsonl"
    return full if full.exists() else PROCESSED / "real80_notes_meta.jsonl"


def _project(src: Path, drop: tuple[str, ...]) -> str:
    out = []
    for line in open(src, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out.append(json.dumps({k: v for k, v in r.items() if k not in drop}, ensure_ascii=False) + "\n")
    return "".join(out)


def build() -> dict[Path, str]:
    out = {PROCESSED / "real_statements_silver_notext.jsonl": _project(PROCESSED / "real_statements_silver.jsonl", STATEMENT_TEXT),
           PROCESSED / "real80_notes_meta.jsonl": _project(REAL / "real80.jsonl", NOTE_TEXT)}
    for labels in OPTIONAL_LABEL_SETS:
        full = PROCESSED / f"real_statements_{labels}.jsonl"
        if full.exists():
            out[PROCESSED / f"real_statements_{labels}_notext.jsonl"] = _project(full, STATEMENT_TEXT)
    return out


def main(argv: list[str]) -> int:
    files = build()
    if "--check" in argv:
        stale = [p for p, t in files.items() if not p.exists() or p.read_text(encoding="utf-8") != t]
        print("out of date: " + ", ".join(map(str, stale)) if stale else "text-free copies are up to date")
        return 1 if stale else 0
    for p, t in files.items():
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(t)
        print(f"wrote {p.relative_to(ROOT).as_posix()} ({t.count(chr(10))} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
