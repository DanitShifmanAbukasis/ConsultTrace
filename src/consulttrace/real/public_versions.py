"""Public versions of the reports that quote the real (MTSamples) notes (decision D35).

MTSamples' terms let users share the sample reports for educational purposes, with credit and a link; republishing them in
a public repository is not addressed. The reports below quote the real notes at length, and some show the labels of
statements from the real test notes or from the notes of the pending blind human check. They are published as public
versions, written by this module from the originals:
  * every span of 6+ words that occurs in a real note, every quotation found in a real note and every table cell that
    equals a real statement is replaced by "[MTSamples text withheld]";
  * ids of statements and notes of the 60 real test notes and of the 10 blind-check notes are replaced by
    "[id withheld]", and table rows about one of those statements are emptied, so that a reader cannot attach a label to
    an identifiable statement of a set that humans still have to label blind.
Counts, categories and conclusions are unchanged. The originals stay where the code expects them (git-ignored; SHA-256
in data/real/SHA256SUMS_withheld). Needs the real notes (data/real/real80.jsonl, real80_statements.jsonl).

Usage:  PYTHONPATH=src python -m consulttrace.real.public_versions          # (re)write every public version
        PYTHONPATH=src python -m consulttrace.real.public_versions --check  # exit 1 if a public version is out of date
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "data" / "real"
ANN = REAL / "annotation"
PLACEHOLDER = "[MTSamples text withheld]"
ID_PLACEHOLDER = "[id withheld]"
ROW_PLACEHOLDER = "[row withheld: a statement of a real test note or of the pending blind check]"
NGRAM = 6
# (output, inputs, kind): several inputs are concatenated into one public file (one section each)
JOBS = [
    ("reports/eda/EDA_report_public.html", ["reports/eda/EDA_report.html"], "html"),
    ("results/error_analysis/error_analysis_public.md", ["results/error_analysis/error_analysis.md"], "md"),
    ("results/error_analysis/error_taxonomy_public.json", ["results/error_analysis/error_taxonomy.json"], "json"),
    ("data/real/annotation/adjudicated/adjudication_report_public.md", ["data/real/annotation/adjudicated/adjudication_report.md"], "md"),
    ("data/real/annotation/guideline_issues_public.md",
     [f"data/real/annotation/{w}/batch_{b}_guideline_issues.md" for w in "AB" for b in (1, 2, 3, 4)], "md"),
]
WITHHELD_LIST = REAL / "SHA256SUMS_withheld"
_TOKEN = re.compile(r"[A-Za-z0-9]+")
_ID = re.compile(r"\bmts-(\d+)(#\d+)?\b")


def _tokens(s: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group().lower()) for m in _TOKEN.finditer(s)]


def _norm(s: str) -> str:
    return " ".join(t for _, _, t in _tokens(s))


class Redactor:
    def __init__(self):
        notes = [json.loads(l) for l in open(REAL / "real80.jsonl", encoding="utf-8") if l.strip()]
        stmts = [json.loads(l) for l in open(REAL / "real80_statements.jsonl", encoding="utf-8") if l.strip()]
        blind = json.loads((ROOT / "annotation_tool" / "blind_check_exposed_statements.json").read_text(encoding="utf-8"))
        self.withheld_notes = {n["id"] for n in notes if n["split"] == "real_test"} | set(blind["blind_check_notes"])
        self.note_strings = []
        self.grams = set()
        for n in notes:
            for field in ("text", "raw_text"):
                toks = [t for _, _, t in _tokens(n.get(field) or "")]
                self.note_strings.append(" " + " ".join(toks) + " ")
                self.grams.update(tuple(toks[i:i + NGRAM]) for i in range(len(toks) - NGRAM + 1))
        self.statements = {_norm(s["text"]) for s in stmts if len(_tokens(s["text"])) >= 2}
        self.counts = {"spans": 0, "quotes": 0, "cells": 0, "ids": 0, "rows": 0}

    def _in_notes(self, normed: str) -> bool:
        return bool(normed) and any(" " + normed + " " in s for s in self.note_strings)

    def withheld(self, s: str) -> bool:
        return any(f"mts-{m.group(1)}" in self.withheld_notes for m in _ID.finditer(s))

    def ids(self, s: str) -> str:
        def sub(m):
            if f"mts-{m.group(1)}" in self.withheld_notes:
                self.counts["ids"] += 1
                return ID_PLACEHOLDER
            return m.group(0)
        return _ID.sub(sub, s)

    def quotes(self, s: str) -> str:
        def sub(m, min_tokens):
            inner = m.group(2)
            if len(_tokens(inner)) >= min_tokens and self._in_notes(_norm(inner)):
                self.counts["quotes"] += 1
                return m.group(1) + PLACEHOLDER + m.group(3)
            return m.group(0)
        s = re.sub(r"(“)([^”]{1,600})(”)", lambda m: sub(m, 1), s)
        return re.sub(r'((?<![\w=])")([^"\n]{1,600})("(?![\w:]))', lambda m: sub(m, 3), s)

    def spans(self, s: str) -> str:
        toks = _tokens(s)
        covered = [False] * len(toks)
        for i in range(len(toks) - NGRAM + 1):
            if tuple(t for _, _, t in toks[i:i + NGRAM]) in self.grams:
                for j in range(i, i + NGRAM):
                    covered[j] = True
        out, pos, i = [], 0, 0
        while i < len(toks):
            if covered[i]:
                j = i
                while j + 1 < len(toks) and covered[j + 1]:
                    j += 1
                out.append(s[pos:toks[i][0]] + PLACEHOLDER)
                pos = toks[j][1]
                self.counts["spans"] += 1
                i = j + 1
            else:
                i += 1
        out.append(s[pos:])
        return re.sub(r"(\[MTSamples text withheld\][\s.,;:…]*){2,}", PLACEHOLDER + " ", "".join(out))

    def cell(self, s: str) -> str:
        core = s.strip().strip("`*")
        if _norm(core) in self.statements:
            self.counts["cells"] += 1
            return s.replace(core, PLACEHOLDER) if core else s
        return s

    def text(self, s: str) -> str:
        s = re.sub(r"\breview L\d[A-Z]?-\d+\b", "an internal review", s)  # cited internal review findings: plain wording
        return self.spans(self.quotes(self.ids(s)))

    # ---------------------------------------------------------------- formats
    def markdown(self, src: str) -> str:
        out = []
        for line in src.split("\n"):
            if re.match(r"^\s*\|.*\|\s*$", line) and not re.match(r"^\s*\|[\s:|-]+\|\s*$", line):
                cells = re.split(r"(?<!\\)\|", line)
                inner = cells[1:-1]
                if self.withheld(line):
                    self.counts["rows"] += 1
                    inner = [f" {ROW_PLACEHOLDER} "] + [" "] * (len(inner) - 1)
                else:
                    inner = [self.text(self.cell(c)) for c in inner]
                line = cells[0] + "|" + "|".join(inner) + "|" + cells[-1]
            else:
                line = self.text(line)
            out.append(line)
        return "\n".join(out)

    def html_doc(self, src: str) -> str:
        def row(m):
            r = m.group(0)
            if not self.withheld(re.sub(r"<[^>]+>", " ", r)):
                return r
            self.counts["rows"] += 1
            n = [0]

            def td(c):
                n[0] += 1
                return c.group(1) + (html.escape(ROW_PLACEHOLDER) if n[0] == 1 else "") + c.group(3)
            return re.sub(r"(<t[dh][^>]*>)(.*?)(</t[dh]>)", td, r, flags=re.S)
        src = re.sub(r"<tr[^>]*>.*?</tr>", row, src, flags=re.S)
        parts = re.split(r"(<[^>]+>)", src)
        in_raw = False
        for i, p in enumerate(parts):
            if p.startswith("<"):
                low = p.lower()
                in_raw = low.startswith(("<script", "<style")) or (in_raw and not low.startswith(("</script", "</style")))
                continue
            if not in_raw and p.strip():
                parts[i] = html.escape(self.text(self.cell(html.unescape(p))), quote=False)
        return "".join(parts)

    def json_doc(self, obj):
        if isinstance(obj, dict):
            if any(isinstance(v, str) and _ID.fullmatch(v) and self.withheld(v) for v in obj.values()) and "statement_id" in obj:
                self.counts["rows"] += 1
                keep = {k: v for k, v in obj.items() if k in ("kind", "category", "split", "disputed")}
                return {"statement_id": ID_PLACEHOLDER, **keep, "withheld": "statement of a blind-check or real test note"}
            return {k: self.json_doc(v) for k, v in obj.items() if k != "text"}
        if isinstance(obj, list):
            return [self.json_doc(v) for v in obj]
        if isinstance(obj, str):
            return self.text(self.cell(obj))
        return obj


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def notice(inputs: list[str]) -> str:
    srcs = "; ".join(f"`{i}` (SHA-256 `{_sha(ROOT / i)[:16]}…`)" for i in inputs)
    return ("Public version, written by `python -m consulttrace.real.public_versions` from " + srcs + ". Quotations of "
            "the real MTSamples notes are replaced by \"[MTSamples text withheld]\"; ids of statements from the real test notes "
            "and from the notes of the pending blind human check are replaced by \"[id withheld]\" (table rows about them are "
            "emptied). Counts, categories and conclusions are unchanged. The original is kept by the team and is not in this "
            "repository; see docs/publication_notes.md.")


def build() -> dict[str, str]:
    r = Redactor()
    out = {}
    for dst, inputs, kind in JOBS:
        if kind == "html":
            src = (ROOT / inputs[0]).read_text(encoding="utf-8")
            body = r.html_doc(src)
            banner = ('<div style="border:2px solid #B45B52;padding:10px 14px;margin:12px 0;font-family:sans-serif">'
                      + re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(notice(inputs))) + "</div>")
            out[dst] = re.sub(r"(<body[^>]*>)", lambda m: m.group(1) + banner, body, count=1)
        elif kind == "json":
            obj = json.loads((ROOT / inputs[0]).read_text(encoding="utf-8"))
            out[dst] = json.dumps({"public_version": notice(inputs), **r.json_doc(obj)}, indent=2, ensure_ascii=False) + "\n"
        else:
            parts = ["> " + notice(inputs), ""]
            for i in inputs:
                if len(inputs) > 1:
                    parts += [f"## `{i}`", ""]
                parts += [r.markdown((ROOT / i).read_text(encoding="utf-8")).rstrip("\n"), ""]
            out[dst] = "\n".join(parts)
    out[str(WITHHELD_LIST.relative_to(ROOT).as_posix())] = (
        "# SHA-256 of the originals behind the public versions (python -m consulttrace.real.public_versions); kept by the team\n"
        + "".join(f"{_sha(ROOT / i)}  {i}\n" for _, inputs, _ in JOBS for i in inputs))
    print("redactions:", r.counts)
    return out


def main(argv: list[str]) -> int:
    files = build()
    stale = [p for p, t in files.items() if not (ROOT / p).exists() or (ROOT / p).read_text(encoding="utf-8") != t]
    if "--check" in argv:
        print("out of date:" if stale else "all public versions are up to date", *stale)
        return 1 if stale else 0
    for p, t in files.items():
        (ROOT / p).parent.mkdir(parents=True, exist_ok=True)
        with open(ROOT / p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(t)
        print("wrote", p)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
