"""MTSamples real-data pipeline: de-duplicate, restore structure, segment, and build the candidate pool of
inpatient specialist consultation notes with a plan/recommendation section.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.real.mtsamples build                # first build (refuses when frozen)
    PYTHONPATH=src .venv/bin/python -m consulttrace.real.mtsamples build --corpus-only  # rebuild only the two uncommitted
                                                                                         # corpus files from the CSV
Outputs (data/real/; the first two are not committed, README 4.3):
    mtsamples_unique.jsonl   every unique transcription with features
    candidates.jsonl         consult-like notes with a plan section (input to screening)
    screening_view.md        compact human/agent-readable view of the candidates
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

from consulttrace.segment import restore_mtsamples_structure, segment_note

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "mtsamples" / "mtsamples.csv"
OUT = ROOT / "data" / "real"

GENERIC_CATS = {"Consult - History and Phy.", "Discharge Summary", "SOAP / Chart / Progress Notes", "General Medicine",
                "Office Notes", "Emergency Room Reports", "Letters", "IME-QME-Work Comp etc.", "Surgery", "Radiology"}
PLAN_SECTION = re.compile(r"RECOMMENDATION|PLAN|IMPRESSION/PLAN|DISPOSITION", re.I)
INPATIENT = re.compile(r"\b(admitted|admission|hospital(?:ized|ization)?|emergency (?:room|department)|ICU|intensive care|"
                       r"telemetry|inpatient|on the floor|floor|hospital day|ward)\b", re.I)
OUTPATIENT = re.compile(r"\b(seen in (?:the|my) office|office visit|clinic visit|presents to the office|in clinic today|"
                        r"referred to (?:the|our|my) office)\b", re.I)


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


def is_consult(name: str, desc: str, text: str) -> bool:
    n = f"{name} {desc}".lower()
    t = text.lower()
    return ("consult" in n) or ("reason for consultation" in t) or ("consultation" in t[:400]) or \
        ("thank you for" in t and "consult" in t)


def build(corpus_only: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW)
    n_rows = len(df)
    df = df.dropna(subset=["transcription"]).copy()
    n_missing = n_rows - len(df)
    df["cat"] = df["medical_specialty"].str.strip()
    df["norm"] = df["transcription"].map(_norm)
    recs = []
    for norm, grp in df.groupby("norm", sort=False):
        first = grp.iloc[0]
        cats = sorted(set(grp["cat"]))
        raw = first["transcription"]
        text = restore_mtsamples_structure(raw)
        sts = segment_note(text)
        sections = [s.section for s in sts if s.is_header]
        plan_sts = [s for s in sts if not s.is_header and PLAN_SECTION.search(s.section or "")]
        recs.append({
            "id": f"mts-{int(first['Unnamed: 0'])}",
            "row_indices": [int(i) for i in grp["Unnamed: 0"]],
            "categories": cats,
            "specific_categories": [c for c in cats if c not in GENERIC_CATS],
            "sample_name": str(first["sample_name"]).strip(),
            "description": str(first["description"]).strip(),
            "raw_text": raw,
            "text": text,
            "n_words": len(text.split()),
            "n_statements": sum(1 for s in sts if not s.is_header),
            "sections": sections,
            "n_plan_statements": len(plan_sts),
            "consult_like": is_consult(str(first["sample_name"]), str(first["description"]), raw),
            "inpatient_cue": bool(INPATIENT.search(raw)),
            "outpatient_cue": bool(OUTPATIENT.search(raw)),
        })
    with open(OUT / "mtsamples_unique.jsonl", "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    cands = [r for r in recs if r["consult_like"] and r["n_plan_statements"] >= 2 and 150 <= r["n_words"] <= 2000]
    with open(OUT / "candidates.jsonl", "w", encoding="utf-8") as fh:
        for r in cands:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    if corpus_only:  # the two uncommitted corpus files only; the committed screening view and stats stay untouched
        print(f"rebuilt mtsamples_unique.jsonl ({len(recs)} notes) and candidates.jsonl ({len(cands)}); "
              "check them against data/real/SHA256SUMS_corpus (ids and texts match; statement counts follow today's segmenter)")
        return
    with open(OUT / "screening_view.md", "w", encoding="utf-8") as fh:
        fh.write("# MTSamples candidate pool — compact screening view\n\n")
        for r in cands:
            sts = segment_note(r["text"])
            plan = " | ".join(s.text for s in sts if not s.is_header and PLAN_SECTION.search(s.section or ""))
            fh.write(f"## {r['id']} — {r['sample_name']}\n")
            fh.write(f"- categories: {', '.join(r['categories'])}\n- words: {r['n_words']}; inpatient cue: {r['inpatient_cue']}; outpatient cue: {r['outpatient_cue']}\n")
            fh.write(f"- description: {r['description'][:300]}\n")
            fh.write(f"- opening: {r['text'][:700].replace(chr(10), ' / ')}\n")
            fh.write(f"- plan/recommendations: {plan[:1200]}\n\n")
    stats = {
        "csv_rows": n_rows, "missing_transcription": n_missing, "rows_with_text": len(df),
        "unique_transcriptions": len(recs), "duplicate_rows": len(df) - len(recs),
        "consult_like": sum(r["consult_like"] for r in recs),
        "consult_like_with_plan": sum(r["consult_like"] and r["n_plan_statements"] >= 2 for r in recs),
        "candidates": len(cands),
        "candidates_inpatient_cue": sum(r["inpatient_cue"] for r in cands),
        "discharge_summaries_unique": sum("Discharge Summary" in r["categories"] for r in recs),
    }
    (OUT / "mtsamples_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build" and "--corpus-only" in sys.argv:
        # the full corpus is not committed (README 4.3): rebuild it from the downloaded CSV without touching frozen files
        if (OUT / "candidates.jsonl").exists() and "--force" not in sys.argv:
            raise SystemExit("candidates.jsonl exists; pass --force to rebuild the two corpus files")
        build(corpus_only=True)
    elif len(sys.argv) > 1 and sys.argv[1] == "build":
        if (OUT / "candidates.jsonl").exists() and "--force" not in sys.argv:
            raise SystemExit("data/real is frozen: 'build' would overwrite mtsamples_unique/candidates/screening_view. "
                             "Pass --force only to rebuild from scratch in a copy.")
        build()
    else:
        print(__doc__)
