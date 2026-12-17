"""Controlled scenario sampler (synthetic-data step 1: decide labels and variety *before* generating text).

A scenario fixes everything the generator must express: specialty, archetype, patient, admission context,
2-4 critical recommendations, 3-6 look-alike distractors (about half sharing an entity with a critical item),
where each item goes in the note, how it is phrased, and the note's style. Labels are attached here, before
any text exists.

Data v2 knobs (configs/generation_v2.yaml). Every knob is optional; a config without them (v1) draws exactly the same
random numbers as before, so configs/generation_v1.yaml still reproduces data/synthetic/v1/scenarios.jsonl byte for byte
(tests/test_v2.py):
  id_prefix                   scenario ids <prefix>-<specialty>-NNNNN (v2: "syn2", never colliding with v1 ids)
  prompt_version              stored in the scenario; prompts.render() picks the template from it (v2: note_v4)
  kb_corrections_at_sampling  apply configs/kb/corrections_v1.jsonl while sampling: items whose label the corrections
                              change (A1/A2/A3/A5/A7/rule 1 relabels) or that exclude the note (P8) are never planted, and
                              a P4 HISTORY drug is never given the "continue home <drug> unchanged" phrasing (D18)
  inpatient_plan_total        {values, p}: per note, top the planted INPATIENT_PLAN items up to a drawn total with the
                              archetype's own eligible KB INPATIENT_PLAN distractors (capped by what the KB offers)
  generic_inpatient_plan      {p_n, items}: 0..k consult-service in-hospital lines (guidelines §4 rule 9, §7, A7) that
                              fit any inpatient consult; at most one per entity, never an entity already in the note
  distractor_phrasings        per-type override of DISTRACTOR_PHRASINGS (v2: INPATIENT_PLAN without "for the current stay")
  lengths / p_length          length targets {key: [lo, hi]} and their probabilities (replace LENGTHS / LENGTH_P)
  style_exemplars             {p_n}: 1..k excerpts of unlabelled real notes per scenario, drawn with a separate random
                              stream from the pool passed in by plan.py (prompts.build_exemplar_pool)

Usage (a flat config with a seed and a specialties list, as for the generator pilot; the v1 and v2 plans are written by
consulttrace.gen.plan):
    PYTHONPATH=src .venv/bin/python -m consulttrace.gen.scenario --config configs/generation_pilot.yaml --out data/synthetic/pilot_v3/scenarios.jsonl
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import yaml

from consulttrace import kb as kbmod
from consulttrace.gen import kb_corrections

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


def _distractor_phrasing(t: str, matched: bool, rng: np.random.Generator, table: dict | None = None,
                         no_continue: bool = False) -> str:
    options = list((table or DISTRACTOR_PHRASINGS)[t])
    if t == "HISTORY" and (matched or no_continue):
        # a home drug that a critical item stops/changes must not be written as "continue unchanged" (contradiction);
        # no_continue (v2): the same guard for every drug the KB corrections list as stopped/changed (P4), sampled or not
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


@functools.lru_cache(maxsize=4)
def _corrections(path: str | None) -> dict:
    return kb_corrections.load(path or kb_corrections.DEFAULT)


def _sampling_pools(arch: dict, cfg: dict) -> tuple[dict, frozenset]:
    """v2 `kb_corrections_at_sampling`: the archetype with its sampling pools, and the HISTORY contents that must never
    get the 'continue unchanged' phrasing. An item is not planted when a correction would change its label (the generator
    would write it as one kind and the note would carry another) or would exclude the note."""
    if not cfg.get("kb_corrections_at_sampling"):
        return arch, frozenset()
    corr = _corrections(cfg.get("kb_corrections_file"))
    aid = arch["id"]

    def drop(it: dict, label: str) -> bool:
        c = corr.get((aid, it["content"]))
        if not c:
            return False
        return c["action"] == "exclude_note_if_present" or (c["action"] in kb_corrections.RELABEL and c.get("new_label") != label)

    no_continue = frozenset(it["content"] for it in arch["distractors"]
                            if (corr.get((aid, it["content"])) or {}).get("action") == "exclude_note_if_continue_phrasing")
    return ({**arch, "critical": [it for it in arch["critical"] if not drop(it, "CRITICAL")],
             "distractors": [d for d in arch["distractors"] if not drop(d, d["type"])]}, no_continue)


def _top_up_inpatient_plan(arch: dict, crit: list[dict], dist: list[dict], rng: np.random.Generator, spec: dict) -> list[dict]:
    """v2 `inpatient_plan_total`: extra INPATIENT_PLAN distractors of the same archetype (eligible as in
    _pick_distractors) until the note plants the drawn total, or the archetype has none left."""
    target = int(rng.choice(spec["values"], p=spec.get("p")))
    ents = {c["entity"].lower() for c in crit}
    pool = [d for d in arch["distractors"] if d["type"] == "INPATIENT_PLAN" and d not in dist
            and (not d.get("requires") or str(d["requires"]).lower() in ents)]
    k = min(len(pool), max(0, target - sum(d["type"] == "INPATIENT_PLAN" for d in dist)))
    return [pool[int(i)] for i in rng.permutation(len(pool))[:k]]


def _generic_inpatient_plan(spec: dict, entities: set[str], age: int, rng: np.random.Generator) -> list[dict]:
    """v2 `generic_inpatient_plan`: 0..k consult-service lines, at most one per entity; a line is skipped when the note
    already has an item with its entity or one matching its `skip_if_entity` pattern (e.g. the archetype's own
    'will follow along' or physical-therapy line), or when the patient is younger than its `min_age`."""
    n = int(rng.choice(len(spec["p_n"]), p=spec["p_n"]))
    out: list[dict] = []
    for i in rng.permutation(len(spec["items"])):
        if len(out) >= n:
            break
        g = spec["items"][int(i)]
        pat = g.get("skip_if_entity")
        if (age < g.get("min_age", 0) or g["entity"].lower() in entities
                or (pat and any(re.search(pat, e, re.I) for e in entities))):
            continue
        entities = entities | {g["entity"].lower()}
        out.append(g)
    return out


def _pick_exemplars(pool: list[dict], spec: dict, seed: int, scenario_id: str) -> list[dict]:
    """v2 `style_exemplars`: 1..k excerpts from distinct source notes, from a random stream of their own (keyed by the
    scenario id), so the choice of exemplars never changes the sampled items."""
    rng = np.random.default_rng(int(hashlib.md5(f"{seed}|exemplars|{scenario_id}".encode()).hexdigest()[:8], 16))
    n = int(rng.choice(len(spec["p_n"]), p=spec["p_n"])) + 1
    out: list[dict] = []
    for i in rng.permutation(len(pool)):
        e = pool[int(i)]
        if e["source_id"] not in {x["source_id"] for x in out}:
            out.append({k: e[k] for k in ("exemplar_id", "source_id", "section", "n_words", "sha1", "text")})
        if len(out) == n:
            break
    return out


def sample_scenario(kb: dict, arch: dict, idx: int, rng: np.random.Generator, cfg: dict,
                    exemplar_pool: list[dict] | None = None) -> dict:
    arch, no_continue = _sampling_pools(arch, cfg)
    phrasings = {**DISTRACTOR_PHRASINGS, **(cfg.get("distractor_phrasings") or {})}
    fmt = str(rng.choice(list(NOTE_FORMATS), p=NOTE_FORMAT_P))
    n_crit = int(rng.choice([2, 3, 4], p=cfg.get("p_n_critical", [0.3, 0.4, 0.3])))
    n_dist = int(rng.integers(3, 7))
    crit = _pick_critical(arch, n_crit, rng)
    dist = _pick_distractors(arch, n_dist, crit, rng, cfg.get("p_matched", 0.5))
    n_base = len(dist)
    if cfg.get("inpatient_plan_total"):
        dist = dist + _top_up_inpatient_plan(arch, crit, dist, rng, cfg["inpatient_plan_total"])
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
            "section": sec, "phrasing": _distractor_phrasing(t, d["entity"].lower() in crit_entities, rng, phrasings,
                                                             d["content"] in no_continue),
            "matched_entity": d["entity"].lower() in crit_entities,
            "placed_in_plan": sec == plan_sec,
            "explicit_inpatient_cue": bool(t == "INPATIENT_PLAN" and rng.random() < cfg.get("p_explicit_inpatient_cue", 0.45)),
        })
        if k > n_base:
            items[-1]["origin"] = "kb_top_up"
    if cfg.get("lengths"):
        lengths = {k: tuple(v) for k, v in cfg["lengths"].items()}
        length_key = str(rng.choice(list(lengths), p=cfg.get("p_length")))
        lo = lengths[length_key]
    else:
        lo = LENGTHS[str(rng.choice(list(LENGTHS), p=LENGTH_P))]
        length_key = [k for k, v in LENGTHS.items() if v == lo][0]
    age = int(rng.integers(arch["age_range"][0], arch["age_range"][1] + 1))
    sex = arch.get("sex") or str(rng.choice(["male", "female"]))
    if cfg.get("generic_inpatient_plan"):
        ents = {it["entity"].lower() for it in items}
        for g in _generic_inpatient_plan(cfg["generic_inpatient_plan"], ents, age, rng):
            items.append({
                "item_id": f"d{len(items) - len(crit) + 1}", "label": "INPATIENT_PLAN", "type": "INPATIENT_PLAN",
                "entity": g["entity"], "content": g["content"], "section": plan_sec, "phrasing": g["phrasing"],
                "matched_entity": False, "placed_in_plan": True,
                "explicit_inpatient_cue": bool(rng.random() < cfg.get("p_explicit_inpatient_cue", 0.45)),
                "origin": "generic",
            })
    scen = {
        "scenario_id": f"{cfg.get('id_prefix', 'syn')}-{kb['specialty']}-{idx:05d}",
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
    if cfg.get("prompt_version"):
        scen["prompt_version"] = cfg["prompt_version"]
    if cfg.get("style_exemplars"):
        if not exemplar_pool:
            raise ValueError("style_exemplars is set but no exemplar pool was passed (prompts.build_exemplar_pool)")
        scen["style_exemplars"] = _pick_exemplars(exemplar_pool, cfg["style_exemplars"], cfg["seed"], scen["scenario_id"])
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
