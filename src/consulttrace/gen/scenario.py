"""Controlled scenario sampler (synthetic-data step 1: decide labels and variety *before* generating text).

A scenario fixes everything the generator must express: specialty, archetype, patient, admission context,
2-4 critical recommendations, 3-6 look-alike distractors (about half sharing an entity with a critical item),
where each item goes in the note, how it is phrased, and the note's style. Labels are attached here, before
any text exists.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.gen.scenario --config configs/generation.yaml --out data/synthetic/v1/scenarios.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from consulttrace import kb as kbmod

CRITICAL_PHRASINGS = {
    "imperative": "a direct imperative order (e.g. 'Start ...', 'Repeat ...', 'Follow up ...')",
    "recommend": "a 'Recommend ...' / 'We recommend ...' sentence",
    "we_will": "a first-person plan ('We will ...', 'I will ...') that clearly continues after discharge",
    "patient_should": "a sentence about what the patient should do ('The patient should ...', 'She will need ...')",
    "telegraphic": "a terse telegraphic fragment typical of dictated notes (no subject, abbreviations allowed)",
    "hedged": "a softly hedged recommendation ('Would consider ...', 'Suggest ...') that is still clearly intended",
}
CRITICAL_PHRASING_P = [0.30, 0.22, 0.12, 0.10, 0.18, 0.08]

DISTRACTOR_PHRASINGS = {
    "HISTORY": ["background fact", "medication-list style entry", "'continue home <drug> unchanged' line (only if it is a home medication)"],
    "RULED_OUT": ["result-style statement", "negated diagnosis statement", "assessment-style exclusion"],
    "DONE_INPATIENT": ["past-tense event", "status-post style fragment", "hospital-course statement"],
    "INPATIENT_PLAN": ["direct imperative order for the current stay", "recommend-style sentence for the current stay", "terse telegraphic order"],
}

NOTE_FORMATS = {
    "dictated_caps": "classic dictated consultation with ALL-CAPS section headers followed by colons (like MTSamples transcriptions); the plan is a numbered RECOMMENDATIONS list",
    "problem_based": "problem-oriented note: an 'ASSESSMENT AND PLAN' section organized as numbered problems ('1. <problem>: ...') each followed by its own plan lines",
    "soap_brief": "brief consult progress-style note with short headers (e.g. 'Subjective:', 'Objective:', 'Assessment/Plan:') and compact sentences",
    "narrative_letter": "narrative consult letter to the requesting team ('Thank you for asking us to see ...'), mostly paragraphs, with an 'Impression' paragraph and a 'Recommendations' list at the end",
}
NOTE_FORMAT_P = [0.35, 0.25, 0.15, 0.25]
LENGTHS = {"short": (250, 400), "medium": (400, 600), "long": (600, 850)}
LENGTH_P = [0.3, 0.45, 0.25]
ABBREV = {"low": "spell most terms out", "medium": "use common clinical abbreviations", "high": "use abbreviations heavily (telegraphic, e.g. 'pt', 'w/', 'f/u', 'BID', 'PO', 'h/o')"}
ABBREV_P = [0.3, 0.45, 0.25]
AUTHORS = ["attending physician", "fellow", "nurse practitioner", "senior resident"]
AUTHOR_P = [0.45, 0.25, 0.15, 0.15]


def _distractor_phrasing(t: str, matched: bool, rng: np.random.Generator) -> str:
    options = list(DISTRACTOR_PHRASINGS[t])
    if t == "HISTORY" and matched:
        # a home drug that a critical item stops/changes must not be written as "continue unchanged" (contradiction)
        options = [o for o in options if not o.startswith("'continue")]
    return str(rng.choice(options))


def _plan_section(fmt: str) -> str:
    return {"dictated_caps": "RECOMMENDATIONS", "problem_based": "ASSESSMENT AND PLAN", "soap_brief": "Assessment/Plan",
            "narrative_letter": "Recommendations"}[fmt]


def _assessment_section(fmt: str) -> str:
    return {"dictated_caps": "IMPRESSION", "problem_based": "ASSESSMENT AND PLAN", "soap_brief": "Assessment/Plan",
            "narrative_letter": "Impression"}[fmt]


def _natural_section(t: str, fmt: str, rng: np.random.Generator) -> str:
    if t == "HISTORY":
        return str(rng.choice(["HISTORY OF PRESENT ILLNESS", "PAST MEDICAL HISTORY", "MEDICATIONS"] if fmt != "soap_brief" else ["Subjective"]))
    if t == "RULED_OUT":
        return str(rng.choice(["HISTORY OF PRESENT ILLNESS", "LABORATORY/IMAGING DATA", _assessment_section(fmt)] if fmt != "soap_brief" else ["Objective", "Assessment/Plan"]))
    if t == "DONE_INPATIENT":
        return str(rng.choice(["HISTORY OF PRESENT ILLNESS", "HOSPITAL COURSE (within HPI)", _assessment_section(fmt)] if fmt != "soap_brief" else ["Subjective", "Objective"]))
    return _plan_section(fmt)  # INPATIENT_PLAN lives in the plan section by nature


def _pick_critical(arch: dict, n: int, rng: np.random.Generator) -> list[dict]:
    """Pick n critical items, preferring distinct subtypes and honouring optional `requires: <entity>`."""
    items = list(arch["critical"])
    by_entity = {}
    for it in items:
        by_entity.setdefault(str(it["entity"]).lower(), it)
    order = [items[i] for i in rng.permutation(len(items))]
    chosen: list[dict] = []

    def try_add(it: dict) -> bool:
        if it in chosen:
            return False
        req = str(it.get("requires", "") or "").lower()
        need = [] if not req or any(str(c["entity"]).lower() == req for c in chosen) else [by_entity.get(req)]
        if None in need:
            return False
        if len(chosen) + 1 + len(need) > n:
            return False
        chosen.extend([x for x in need if x not in chosen] + [it])
        return True

    used_types: set[str] = set()
    for it in order:  # first pass: distinct subtypes
        if len(chosen) >= n:
            break
        if it["type"] not in used_types and try_add(it):
            used_types.update(c["type"] for c in chosen)
    for it in order:  # second pass: fill
        if len(chosen) >= n:
            break
        try_add(it)
    return chosen


def _pick_distractors(arch: dict, n: int, crit: list[dict], rng: np.random.Generator, p_matched: float) -> list[dict]:
    ents = {c["entity"].lower() for c in crit}
    # distractors that presuppose a critical item (optional `requires: <entity>`) are only eligible with it
    pool = [d for d in arch["distractors"] if not d.get("requires") or str(d["requires"]).lower() in ents]
    matched = [d for d in pool if d["entity"].lower() in ents]
    unmatched = [d for d in pool if d["entity"].lower() not in ents]
    # at least one look-alike (entity-matched) distractor whenever the archetype offers one
    n_m = min(len(matched), max(1, int(rng.binomial(n, p_matched))))
    chosen = [matched[i] for i in rng.permutation(len(matched))[:n_m]]
    # fill the rest trying to cover distractor types evenly
    rest = [d for d in pool if d not in chosen]
    types_left = [t for t in kbmod.DISTRACTOR_TYPES if t not in {c["type"] for c in chosen}]
    rng.shuffle(rest)
    for t in types_left:
        if len(chosen) == n:
            break
        for d in rest:
            if d["type"] == t and d not in chosen:
                chosen.append(d); break
    for d in rest:
        if len(chosen) == n:
            break
        if d not in chosen:
            chosen.append(d)
    _ = unmatched
    return chosen


def sample_scenario(kb: dict, arch: dict, idx: int, rng: np.random.Generator, cfg: dict) -> dict:
    fmt = str(rng.choice(list(NOTE_FORMATS), p=NOTE_FORMAT_P))
    n_crit = int(rng.choice([2, 3, 4], p=cfg.get("p_n_critical", [0.3, 0.4, 0.3])))
    n_dist = int(rng.integers(3, 7))
    crit = _pick_critical(arch, n_crit, rng)
    dist = _pick_distractors(arch, n_dist, crit, rng, cfg.get("p_matched", 0.5))
    crit_entities = {c["entity"].lower() for c in crit}
    plan_sec = _plan_section(fmt)
    items = []
    for k, c in enumerate(crit, 1):
        in_narrative = rng.random() < cfg.get("p_critical_in_assessment", 0.25)
        items.append({
            "item_id": f"c{k}", "label": "CRITICAL", "type": c["type"], "entity": c["entity"], "content": c["content"],
            "section": _assessment_section(fmt) if in_narrative else plan_sec,
            "phrasing": str(rng.choice(list(CRITICAL_PHRASINGS), p=CRITICAL_PHRASING_P)),
            "explicit_post_discharge_cue": bool(rng.random() < cfg.get("p_explicit_discharge_cue", 0.35)),
        })
    for k, d in enumerate(dist, 1):
        t = d["type"]
        hard = t != "INPATIENT_PLAN" and rng.random() < cfg.get("p_distractor_in_plan", 0.35)
        sec = plan_sec if (t == "INPATIENT_PLAN" or hard) else _natural_section(t, fmt, rng)
        items.append({
            "item_id": f"d{k}", "label": t, "type": t, "entity": d["entity"], "content": d["content"],
            "section": sec, "phrasing": _distractor_phrasing(t, d["entity"].lower() in crit_entities, rng),
            "matched_entity": d["entity"].lower() in crit_entities,
            "placed_in_plan": sec == plan_sec,
            "explicit_inpatient_cue": bool(t == "INPATIENT_PLAN" and rng.random() < cfg.get("p_explicit_inpatient_cue", 0.45)),
        })
    lo, hi = LENGTHS[str(rng.choice(list(LENGTHS), p=LENGTH_P))], None
    length_key = [k for k, v in LENGTHS.items() if v == lo][0]
    age = int(rng.integers(arch["age_range"][0], arch["age_range"][1] + 1))
    sex = arch.get("sex") or str(rng.choice(["male", "female"]))
    scen = {
        "scenario_id": f"syn-{kb['specialty']}-{idx:05d}",
        "specialty": kb["specialty"], "specialty_display": kb["display_name"], "consultant_service": kb["consultant_service"],
        "archetype_id": arch["id"], "archetype_title": arch["title"], "consult_question": arch["consult_question"],
        "admission_context": str(rng.choice(arch["admission_contexts"])),
        "hospital_day": int(rng.integers(1, 7)), "age": age, "sex": sex,
        "key_findings": list(arch["key_findings"]),
        "note_title": str(rng.choice(kb["note_titles"])),
        "style": {
            "format": fmt, "format_desc": NOTE_FORMATS[fmt], "length": length_key, "length_words": list(lo),
            "abbreviation": str(rng.choice(list(ABBREV), p=ABBREV_P)),
            "author": str(rng.choice(AUTHORS, p=AUTHOR_P)),
            "plan_section": plan_sec, "assessment_section": _assessment_section(fmt),
        },
        "abbreviations": list(kb.get("abbreviations", [])),
        "items": items,
    }
    _ = hi
    scen["scenario_hash"] = hashlib.sha1(json.dumps(scen, sort_keys=True).encode()).hexdigest()[:12]
    return scen


def build_scenarios(cfg: dict) -> list[dict]:
    kbs = kbmod.load_all()
    out = []
    for spec_cfg in cfg["specialties"]:
        spec = spec_cfg["name"]
        kb = kbs[spec]
        archs = kb["archetypes"]
        n = spec_cfg["n_notes"]
        rng = np.random.default_rng([cfg["seed"], abs(hash(spec)) % (2**31)] if False else int(hashlib.md5(f"{cfg['seed']}-{spec}".encode()).hexdigest()[:8], 16))
        # balanced archetype assignment, then shuffled
        arch_idx = np.resize(np.arange(len(archs)), n)
        rng.shuffle(arch_idx)
        for i in range(n):
            scen = sample_scenario(kb, archs[int(arch_idx[i])], spec_cfg.get("start_index", 0) + i, rng, cfg)
            scen["generator"] = spec_cfg["generators"][i % len(spec_cfg["generators"])]
            out.append(scen)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    scens = build_scenarios(cfg)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for s in scens:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"wrote {len(scens)} scenarios -> {a.out}")


if __name__ == "__main__":
    main()
