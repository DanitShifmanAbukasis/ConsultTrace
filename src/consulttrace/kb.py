"""Specialty knowledge base (KB) loader and validator.

The KB holds the *controlled attribute values* from which scenarios are sampled: for every specialty a
set of clinical archetypes (consult reasons), each with candidate critical recommendations and candidate
look-alike distractors. Labels are attached to the structured content *before* any text is generated.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.kb validate configs/kb/cardiology.yaml [...]
    PYTHONPATH=src .venv/bin/python -m consulttrace.kb stats
"""
from __future__ import annotations

import collections
import os
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
KB_DIR = Path(os.environ.get("CONSULTTRACE_KB_DIR", ROOT / "configs" / "kb"))

CRITICAL_TYPES = ["MED_START", "MED_CHANGE", "FOLLOW_UP_TEST", "FOLLOW_UP_VISIT", "MONITORING", "RESTRICTION"]
DISTRACTOR_TYPES = ["HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN"]
CORE_SPECIALTIES = ["cardiology", "pulmonology", "neurology", "gastroenterology", "nephrology", "hematology_oncology"]
HELDOUT_SPECIALTIES = ["infectious_disease", "psychiatry"]
MIN_ARCHETYPES = {**{s: 16 for s in CORE_SPECIALTIES}, **{s: 10 for s in HELDOUT_SPECIALTIES}}

# Lexical cues that would make an item trivially classifiable if they appeared in *every* item of a type.
SHORTCUT_CUES = {
    "INPATIENT_PLAN": re.compile(r"\b(while inpatient|during (this |the )?admission|in[- ]house|inpatient)\b", re.I),
    "HISTORY": re.compile(r"\b(history of|known|long-?standing|chronic)\b", re.I),
    "RULED_OUT": re.compile(r"\b(ruled out|excluded|negative)\b", re.I),
    "DONE_INPATIENT": re.compile(r"\b(received|was given|underwent|s/p|status post)\b", re.I),
}


def load(path: Path | str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_all() -> dict[str, dict]:
    out = {}
    for p in sorted(KB_DIR.glob("*.yaml")):
        if p.name.startswith("_"):
            continue
        kb = load(p)
        out[kb["specialty"]] = kb
    return out


def validate(kb: dict, path: str = "") -> tuple[list[str], list[str]]:
    """Return (errors, warnings)."""
    errs: list[str] = []
    warns: list[str] = []
    spec = kb.get("specialty")
    if spec not in CORE_SPECIALTIES + HELDOUT_SPECIALTIES:
        errs.append(f"{path}: unknown specialty {spec!r}")
    for key in ["display_name", "consultant_service", "note_titles", "typical_sections", "abbreviations", "archetypes"]:
        if key not in kb:
            errs.append(f"{path}: missing top-level key {key!r}")
    archs = kb.get("archetypes") or []
    need = MIN_ARCHETYPES.get(spec, 10)
    if len(archs) < need:
        errs.append(f"{path}: {len(archs)} archetypes < required {need}")
    ids = collections.Counter(a.get("id") for a in archs)
    for i, c in ids.items():
        if c > 1:
            errs.append(f"{path}: duplicate archetype id {i}")
    cue_hits = collections.Counter()
    type_totals = collections.Counter()
    for a in archs:
        aid = a.get("id", "?")
        if not str(aid).startswith(f"{spec}."):
            errs.append(f"{aid}: id must start with '{spec}.'")
        for key in ["title", "consult_question", "admission_contexts", "age_range", "key_findings", "critical", "distractors"]:
            if key not in a:
                errs.append(f"{aid}: missing key {key!r}")
        ar = a.get("age_range") or [0, 0]
        if not (isinstance(ar, list) and len(ar) == 2 and 0 < ar[0] <= ar[1] <= 100):
            errs.append(f"{aid}: bad age_range {ar}")
        if len(a.get("admission_contexts") or []) < 2:
            errs.append(f"{aid}: need >=2 admission_contexts")
        if len(a.get("key_findings") or []) < 4:
            errs.append(f"{aid}: need >=4 key_findings")
        crit = a.get("critical") or []
        dist = a.get("distractors") or []
        if len(crit) < 7:
            errs.append(f"{aid}: need >=7 critical candidates (has {len(crit)})")
        if len({c.get('type') for c in crit}) < 4:
            errs.append(f"{aid}: critical candidates must cover >=4 subtypes")
        if len(dist) < 10:
            errs.append(f"{aid}: need >=10 distractor candidates (has {len(dist)})")
        dcount = collections.Counter(d.get("type") for d in dist)
        for t in DISTRACTOR_TYPES:
            if dcount[t] < 2:
                errs.append(f"{aid}: need >=2 {t} distractors (has {dcount[t]})")
        for item in crit:
            if item.get("type") not in CRITICAL_TYPES:
                errs.append(f"{aid}: bad critical type {item.get('type')}")
            if not item.get("content") or not item.get("entity"):
                errs.append(f"{aid}: critical item missing content/entity: {item}")
        for item in dist:
            t = item.get("type")
            if t not in DISTRACTOR_TYPES:
                errs.append(f"{aid}: bad distractor type {t}")
            if not item.get("content") or not item.get("entity"):
                errs.append(f"{aid}: distractor missing content/entity: {item}")
            type_totals[t] += 1
            if t in SHORTCUT_CUES and SHORTCUT_CUES[t].search(item.get("content", "")):
                cue_hits[t] += 1
        crit_entities = {str(c.get("entity", "")).lower() for c in crit}
        for item in crit + dist:
            req = item.get("requires")
            if req and str(req).lower() not in crit_entities:
                errs.append(f"{aid}: item requires {req!r} but no critical item has that entity")
            if req and item in crit and str(req).lower() == str(item.get("entity", "")).lower():
                errs.append(f"{aid}: critical item cannot require its own entity: {item.get('content')}")
        matched = [d for d in dist if str(d.get("entity", "")).lower() in crit_entities]
        if len(matched) < 3:
            errs.append(f"{aid}: need >=3 distractors whose entity matches a critical entity (look-alike pairs); has {len(matched)}")
    for t, n in type_totals.items():
        if n and t in cue_hits and cue_hits[t] / n > 0.6:
            warns.append(f"{path}: {cue_hits[t]}/{n} {t} distractors contain the obvious cue {SHORTCUT_CUES[t].pattern} — vary wording (shortcut risk)")
    return errs, warns


def stats() -> None:
    kbs = load_all()
    for spec, kb in kbs.items():
        archs = kb["archetypes"]
        nc = sum(len(a["critical"]) for a in archs)
        nd = sum(len(a["distractors"]) for a in archs)
        print(f"{spec:22s} archetypes={len(archs):3d} critical={nc:4d} distractors={nd:4d}")


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in {"validate", "stats"}:
        print(__doc__)
        return 2
    if argv[0] == "stats":
        stats()
        return 0
    paths = argv[1:] or [str(p) for p in sorted(KB_DIR.glob("*.yaml")) if not p.name.startswith("_")]
    bad = 0
    for p in paths:
        errs, warns = validate(load(p), p)
        for w in warns:
            print("WARN ", w)
        for e in errs:
            print("ERROR", e)
        print(f"{p}: {'OK' if not errs else f'{len(errs)} errors'} ({len(warns)} warnings)")
        bad += bool(errs)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
