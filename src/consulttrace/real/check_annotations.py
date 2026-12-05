"""Validate an annotation file against its batch.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.real.check_annotations <annotator_dir_or_file> <batch_k>
    e.g.  ... check_annotations data/real/annotation/A/batch_1.jsonl 1
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LABELS = {"CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER"}
SUBTYPES = {"MED_START", "MED_CHANGE", "FOLLOW_UP_TEST", "FOLLOW_UP_VISIT", "MONITORING", "RESTRICTION"}


def check(path: str, batch: int) -> int:
    ids = json.loads((ROOT / "data" / "real" / "annotation" / f"batch_{batch}_ids.json").read_text())["statements"]
    rows, errs = {}, []
    for ln, line in enumerate(open(path), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            errs.append(f"line {ln}: bad JSON ({e})"); continue
        sid = r.get("statement_id")
        if sid in rows:
            errs.append(f"line {ln}: duplicate {sid}")
        rows[sid] = r
        if r.get("label") not in LABELS:
            errs.append(f"{sid}: bad label {r.get('label')}")
        if r.get("label") == "CRITICAL" and r.get("subtype") not in SUBTYPES:
            errs.append(f"{sid}: CRITICAL needs subtype in {sorted(SUBTYPES)}")
        if r.get("label") != "CRITICAL" and r.get("subtype") not in (None, "", "null"):
            errs.append(f"{sid}: subtype only allowed for CRITICAL")
        if not isinstance(r.get("uncertain", False), bool):
            errs.append(f"{sid}: uncertain must be true/false")
    missing = [s for s in ids if s not in rows]
    extra = [s for s in rows if s not in set(ids)]
    if missing:
        errs.append(f"{len(missing)} statements missing, e.g. {missing[:5]}")
    if extra:
        errs.append(f"{len(extra)} unknown statement ids, e.g. {extra[:5]}")
    for e in errs[:50]:
        print("ERROR", e)
    c = collections.Counter(r.get("label") for r in rows.values())
    print(f"{path}: {len(rows)}/{len(ids)} labelled, {len(errs)} errors; label counts {dict(c)}; "
          f"uncertain={sum(bool(r.get('uncertain')) for r in rows.values())}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(check(sys.argv[1], int(sys.argv[2])))
