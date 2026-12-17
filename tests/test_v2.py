"""Data v2 (CPU only, no LLM): v1 backward compatibility, the v2 sampler knobs on a toy KB, the note_v4 prompt, the
real-note firewall of the style-exemplar pool, and the acceptance-check metrics on toy data.

Run:  PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_v2.py
"""
from __future__ import annotations

import collections
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from consulttrace.gen import plan, prompts, scenario
from consulttrace.gen import v2_acceptance as va

ROOT = Path(__file__).resolve().parents[1]
V1, V2CFG = ROOT / "configs" / "generation_v1.yaml", ROOT / "configs" / "generation_v2.yaml"
POOL_FILE = ROOT / "data" / "real" / "mtsamples_unique.jsonl"
REAL80_FILE = ROOT / "data" / "real" / "real80.jsonl"


def _v2_cfg_without_exemplars() -> dict:
    cfg = yaml.safe_load(open(V2CFG))
    cfg.pop("style_exemplars")
    return cfg


# ---- v1 is untouched -------------------------------------------------------------------------------------------------
def test_v1_config_regenerates_v1_scenarios_byte_for_byte():
    scens, _ = plan.build(yaml.safe_load(open(V1)))
    text = "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in scens).encode()
    assert hashlib.sha256(text).hexdigest() == hashlib.sha256((ROOT / "data/synthetic/v1/scenarios.jsonl").read_bytes()).hexdigest()


def test_v1_prompts_render_exactly_as_stored_in_v1_raw():
    scen = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(ROOT / "data/synthetic/v1/scenarios.jsonl")}
    n = 0
    for p in sorted((ROOT / "data/synthetic/v1/raw").glob("*.jsonl")):
        for line in itertools.islice(open(p), 40):
            r = json.loads(line)
            assert prompts.render(scen[r["scenario_id"]]) == (r["system"], r["user"])
            assert prompts.version_of(scen[r["scenario_id"]]) == r["prompt_version"] == "note_v3"
            n += 1
    assert n >= 80


# ---- v2 plan -----------------------------------------------------------------------------------------------------------
def test_v2_plan_keeps_v1_archetype_splits_and_plans_only_core_train_dev():
    cfg = _v2_cfg_without_exemplars()
    v1_split = json.loads((ROOT / "data/synthetic/v1/plan_summary.json").read_text())["archetype_split"]
    scens, summary = plan.build(cfg)
    core = {a: s for a, s in v1_split.items() if s in ("train", "dev", "test_id")}
    assert {a: summary["archetype_split"][a] for a in core} == core
    assert len(scens) == 1512 and collections.Counter(s["split"] for s in scens) == {"train": 1296, "dev": 216}
    assert {s["archetype_id"] for s in scens} == {a for a, s in core.items() if s in ("train", "dev")}
    assert collections.Counter(s["generator"] for s in scens) == {"gemma-4-26b-a4b": 756, "gpt-oss-120b": 756}
    assert all(s["scenario_id"].startswith("syn2-") and s["prompt_version"] == "note_v5" for s in scens)  # amendment 6
    v1_ids = {json.loads(l)["scenario_id"] for l in open(ROOT / "data/synthetic/v1/scenarios.jsonl")}
    assert not v1_ids & {s["scenario_id"] for s in scens}
    v2 = summary["v2"]
    assert v2["planned_inpatient_plan_per_critical"] >= 1.4          # design target ~1.5 (acceptance: >= 1.2 kept)
    assert 0.07 <= v2["planned_explicit_post_discharge_cue"] <= 0.13 and 0.07 <= v2["planned_explicit_inpatient_cue"] <= 0.13
    # same number of positives per note as v1 (p_n_critical unchanged)
    assert 2.9 <= summary["n_critical_items"] / len(scens) <= 3.1


def test_v2_sampler_never_plants_items_the_kb_corrections_relabel_or_exclude():
    from consulttrace.gen import kb_corrections

    corr = kb_corrections.load()
    scens, _ = plan.build(_v2_cfg_without_exemplars())
    for s in scens:
        for it in s["items"]:
            c = corr.get((s["archetype_id"], it["content"]))
            if c:
                assert c["action"] == "exclude_note_if_continue_phrasing", (s["scenario_id"], c["action"])
                assert not it["phrasing"].startswith("'continue")


# ---- v2 knobs on a toy KB ------------------------------------------------------------------------------------------------
KB = {"specialty": "cardiology", "display_name": "Cardiology", "consultant_service": "cardiology", "note_titles": ["CONSULT"],
      "abbreviations": ["AF"]}


def _arch() -> dict:
    crit = [{"type": t, "entity": e, "content": f"{e} critical"} for t, e in
            [("MED_START", "apixaban"), ("MED_CHANGE", "aspirin"), ("FOLLOW_UP_TEST", "echo"), ("FOLLOW_UP_VISIT", "clinic"),
             ("MONITORING", "cbc"), ("RESTRICTION", "nsaids"), ("MED_START", "unsafe")]]
    dist = [{"type": "HISTORY", "entity": "aspirin", "content": "aspirin 81 mg at home"},
            {"type": "HISTORY", "entity": "metformin", "content": "metformin at home"},
            {"type": "RULED_OUT", "entity": "pe", "content": "no pulmonary embolism"},
            {"type": "RULED_OUT", "entity": "acs", "content": "no acute coronary syndrome"},
            {"type": "DONE_INPATIENT", "entity": "echo", "content": "echo done yesterday"},
            {"type": "DONE_INPATIENT", "entity": "diltiazem", "content": "IV diltiazem given"},
            {"type": "INPATIENT_PLAN", "entity": "telemetry", "content": "telemetry overnight"},
            {"type": "INPATIENT_PLAN", "entity": "cbc", "content": "CBC tomorrow morning"},
            {"type": "INPATIENT_PLAN", "entity": "apixaban", "content": "first apixaban dose this evening", "requires": "apixaban"},
            {"type": "INPATIENT_PLAN", "entity": "ecg", "content": "repeat ECG"},
            {"type": "INPATIENT_PLAN", "entity": "electrolytes", "content": "keep potassium above 4"},
            {"type": "INPATIENT_PLAN", "entity": "clinic", "content": "cardiology clinic visit arranged before discharge",
             "requires": "clinic"}]
    return {"id": "toy.af", "title": "AF", "consult_question": "AF", "admission_contexts": ["a", "b"], "age_range": [70, 80],
            "key_findings": ["f1"], "critical": crit, "distractors": dist}


def _toy_corrections(tmp_path: Path) -> str:
    rows = [{"archetype_id": "toy.af", "content": "first apixaban dose this evening", "action": "relabel",
             "new_label": "CRITICAL", "new_type": "MED_START", "rule": "A1"},
            {"archetype_id": "toy.af", "content": "aspirin 81 mg at home", "action": "exclude_note_if_continue_phrasing", "rule": "P4"},
            {"archetype_id": "toy.af", "content": "unsafe critical", "action": "exclude_note_if_present", "rule": "P8"}]
    p = tmp_path / "corr.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def _v2_toy_cfg(tmp_path: Path, **over) -> dict:
    cfg = {"seed": 7, "p_matched": 0.55, "id_prefix": "syn2", "prompt_version": "note_v4",
           "p_explicit_discharge_cue": 0.10, "p_explicit_inpatient_cue": 0.10,
           "kb_corrections_at_sampling": True, "kb_corrections_file": _toy_corrections(tmp_path),
           "distractor_phrasings": {"INPATIENT_PLAN": ["a", "b", "c"]},
           "inpatient_plan_total": {"values": [4]},
           "generic_inpatient_plan": {"p_n": [0.0, 0.0, 1.0], "items": [
               {"entity": "consult team", "content": "consult team follows", "phrasing": "x", "skip_if_entity": "team$"},
               {"entity": "consult team", "content": "consult team re-examines", "phrasing": "x", "skip_if_entity": "team$"},
               {"entity": "fall precautions", "content": "fall precautions", "phrasing": "x", "min_age": 90},
               {"entity": "physical therapy", "content": "PT/OT evaluation", "phrasing": "x"}]},
           "lengths": {"v2_long": [600, 800]}, "p_length": [1.0]}
    cfg.update(over)
    return cfg


def test_v2_knobs_on_toy_kb(tmp_path):
    arch = _arch()
    cfg = _v2_toy_cfg(tmp_path)
    for seed in range(60):
        s = scenario.sample_scenario(KB, arch, seed, np.random.default_rng(seed), cfg)
        its = s["items"]
        contents = [it["content"] for it in its]
        assert s["scenario_id"] == f"syn2-cardiology-{seed:05d}" and s["prompt_version"] == "note_v4"
        assert s["style"]["length_words"] == [600, 800] and s["style"]["length"] == "v2_long"
        assert "first apixaban dose this evening" not in contents and "unsafe critical" not in contents  # relabel / P8
        assert all(not it["phrasing"].startswith("'continue") for it in its if it["content"] == "aspirin 81 mg at home")  # P4
        crit_ents = {it["entity"] for it in its if it["label"] == "CRITICAL"}
        kb_ip = [it for it in its if it["label"] == "INPATIENT_PLAN" and it.get("origin") != "generic"]
        eligible = 4 + ("clinic" in crit_ents)  # telemetry, cbc, ecg, electrolytes (+ the requires-gated clinic line)
        assert min(4, eligible) <= len(kb_ip) <= eligible                                     # topped up to the total
        assert all(it["content"] != "cardiology clinic visit arranged before discharge" or "clinic" in crit_ents for it in kb_ip)
        gen = [it for it in its if it.get("origin") == "generic"]
        assert len(gen) == 2 and len({g["entity"] for g in gen}) == 2                       # <= 1 per entity
        assert "fall precautions" not in {g["entity"] for g in gen}                         # min_age 90 > 70-80
        assert all(g["section"] == s["style"]["plan_section"] and g["label"] == "INPATIENT_PLAN" for g in gen)
        assert [it["item_id"] for it in its] == [f"c{k}" for k in range(1, len(crit_ents) + 1)] + \
            [f"d{k}" for k in range(1, len(its) - len(crit_ents) + 1)]
        assert all(it["phrasing"] in ("a", "b", "c") for it in kb_ip)
    # cue probabilities are honoured
    flags = lambda c: [(it.get("explicit_post_discharge_cue"), it.get("explicit_inpatient_cue")) for k in range(20)  # noqa: E731
                       for it in scenario.sample_scenario(KB, arch, k, np.random.default_rng(k), c)["items"]]
    assert all(not a and not b for a, b in flags(_v2_toy_cfg(tmp_path, p_explicit_discharge_cue=0.0, p_explicit_inpatient_cue=0.0)))
    on = flags(_v2_toy_cfg(tmp_path, p_explicit_discharge_cue=1.0, p_explicit_inpatient_cue=1.0))
    assert any(a for a, _ in on) and any(b for _, b in on)
    # an already-present follow-along line blocks the generic consult-team line (skip_if_entity)
    arch2 = _arch()
    arch2["distractors"].append({"type": "INPATIENT_PLAN", "entity": "cardiology team", "content": "we will follow along"})
    for k in range(20):
        s = scenario.sample_scenario(KB, arch2, k, np.random.default_rng(k), _v2_toy_cfg(tmp_path, inpatient_plan_total={"values": [9]}))
        assert not any(it.get("origin") == "generic" and it["entity"] == "consult team" for it in s["items"])


def test_v1_mode_ignores_unset_knobs():
    arch = _arch()
    a = scenario.sample_scenario(KB, arch, 3, np.random.default_rng(5), {"p_matched": 0.55})
    assert a["scenario_id"].startswith("syn-cardiology-") and "prompt_version" not in a and "style_exemplars" not in a
    assert not any("origin" in it for it in a["items"]) and a["style"]["length"] in scenario.LENGTHS
    with pytest.raises(ValueError):  # exemplars requested but no pool given
        scenario.sample_scenario(KB, arch, 3, np.random.default_rng(5), {"seed": 1, "style_exemplars": {"p_n": [1.0]}})


# ---- note_v4 -------------------------------------------------------------------------------------------------------------
def test_cue_free_content_only_when_the_flag_is_off():
    ip = {"label": "INPATIENT_PLAN", "explicit_inpatient_cue": False}
    cr = {"label": "CRITICAL", "explicit_post_discharge_cue": False}
    assert prompts.cue_free_content({**ip, "content": "repeat CBC tomorrow morning"}) == "repeat CBC"
    assert prompts.cue_free_content({**ip, "content": "PT/OT evaluation before discharge"}) == "PT/OT evaluation"
    assert prompts.cue_free_content({**ip, "content": "telemetry overnight"}) == "telemetry"
    assert prompts.cue_free_content({**ip, "content": "reassess volume on tomorrow's rounds"}) == "reassess volume on the next rounds"
    assert prompts.cue_free_content({**ip, "content": "overnight pulse oximetry tonight"}) == "overnight pulse oximetry"  # test name
    assert prompts.cue_free_content({**ip, "content": "repeat CBC tomorrow morning", "explicit_inpatient_cue": True}) == "repeat CBC tomorrow morning"
    assert prompts.cue_free_content({**cr, "content": "BMP 1 week after discharge to check potassium"}) == "BMP in 1 week to check potassium"
    assert prompts.cue_free_content({**cr, "content": "nephrology clinic within 1-2 weeks of discharge"}) == "nephrology clinic within 1-2 weeks"
    assert prompts.cue_free_content({**cr, "content": "outpatient colonoscopy in 6-8 weeks"}) == "outpatient colonoscopy in 6-8 weeks"
    for it in ({**ip, "content": "CBC tomorrow morning"}, {**cr, "content": "INR within 3 days of discharge"}):
        shown = prompts.cue_free_content(it)
        assert not (va.inpatient_cue(shown) if it["label"] == "INPATIENT_PLAN" else va.post_cue(shown))


def test_note_v4_renders_exemplars_items_and_cue_free_content(tmp_path):
    pool = [{"exemplar_id": f"mts-{k}:x1", "source_id": f"mts-{k}", "section": "PLAN", "n_words": 30, "sha1": str(k),
             "text": f"PLAN:\nExample plan line number {k}."} for k in range(5)]
    cfg = _v2_toy_cfg(tmp_path, style_exemplars={"p_n": [0.0, 1.0]})
    s = scenario.sample_scenario(KB, _arch(), 1, np.random.default_rng(1), cfg, exemplar_pool=pool)
    assert len(s["style_exemplars"]) == 2 and len({e["source_id"] for e in s["style_exemplars"]}) == 2
    system, user = prompts.render(s)
    assert system == prompts.SYSTEM_V4 and "STYLE EXAMPLES" in user and "[Example 2]" in user
    assert all(e["text"] in user for e in s["style_exemplars"])
    assert "Length: 600-800 words - at least 600 words" in user
    for it in s["items"]:
        line = next(l for l in user.splitlines() if l.startswith(f"{it['item_id']} | "))
        assert line.endswith(" | " + prompts.cue_free_content(it))
    # the exemplars come from their own random stream: changing the pool never changes the items
    s2 = scenario.sample_scenario(KB, _arch(), 1, np.random.default_rng(1), cfg, exemplar_pool=pool[::-1])
    assert s2["items"] == s["items"]


# ---- firewall: the exemplar pool never contains an annotated real note ---------------------------------------------
@pytest.mark.skipif(not (POOL_FILE.exists() and REAL80_FILE.exists()),
                    reason="the MTSamples corpus and real80.jsonl are not committed (README §7 rebuild)")
def test_exemplar_pool_never_contains_the_80_real_notes():
    real80 = {json.loads(l)["id"] for l in open(ROOT / "data/processed/real80_notes_meta.jsonl")}
    assert len(real80) == 80
    pool, info = prompts.build_exemplar_pool(yaml.safe_load(open(V2CFG))["style_exemplars"])
    assert pool and not {e["source_id"] for e in pool} & real80
    assert all(e["n_words"] <= 120 for e in pool) and info["excluded_real80_ids"] == 80
    consult = {r["id"] for r in prompts.unlabelled_pool()}
    assert {e["source_id"] for e in pool} <= consult and not consult & real80
    v2 = ROOT / "data/synthetic/v2/scenarios.jsonl"
    if v2.exists():
        assert not {e["source_id"] for l in open(v2) for e in json.loads(l).get("style_exemplars", [])} & real80


def test_firewall_skips_real_test_lines_before_parsing(tmp_path):
    meta = tmp_path / "meta.jsonl"
    meta.write_text(json.dumps({"id": "mts-1", "split": "real_dev"}) + "\n" + json.dumps({"id": "mts-2", "split": "real_test"}) + "\n")
    notes = tmp_path / "real80.jsonl"   # the real_test line is not even valid JSON: parsing it would raise
    notes.write_text(json.dumps({"id": "mts-1", "split": "real_dev", "text": "dev note text"}) + "\n"
                     + '{"id": "mts-2", <real_test line that must never be parsed>\n')
    dev = prompts.load_real_dev_notes(meta, notes)
    assert [n["id"] for n in dev] == ["mts-1"]
    assert prompts.real80_splits(meta, notes) == {"mts-1": "real_dev", "mts-2": "real_test"}
    pool = tmp_path / "pool.jsonl"
    text = "IMPRESSION:\n" + " ".join(f"Finding number {k} is stable." for k in range(8))
    pool.write_text('{"id": "mts-2", <the same real_test note inside the corpus file>\n'
                    + json.dumps({"id": "mts-3", "consult_like": True, "categories": ["Neurology"], "text": text}) + "\n"
                    + json.dumps({"id": "mts-4", "consult_like": False, "categories": [], "text": text}) + "\n")
    ex, info = prompts.build_exemplar_pool({"min_words": 10, "exclude_screened_settings": []}, pool, meta, notes)
    assert {e["source_id"] for e in ex} == {"mts-3"} and info["excluded_real80_ids"] == 2


# ---- acceptance metrics on toy data -----------------------------------------------------------------------------------
def _st(text, binary=0, typ="OTHER", item_id=None, idx=0, section="PLAN"):
    return {"idx": idx, "text": text, "binary": binary, "type": "CRITICAL" if binary else typ, "item_id": item_id,
            "section": section, "start": 0, "end": len(text)}


def test_label_metrics_and_decision():
    sts = [_st("Follow up in clinic 2 weeks after discharge.", 1, item_id="c1"),
           _st("Start apixaban 5 mg twice daily.", 1, item_id="c2"),
           _st("Repeat CBC tomorrow morning.", 0, "INPATIENT_PLAN", "d1"),
           _st("Continue telemetry.", 0, "INPATIENT_PLAN", "d2"),
           _st("Trend troponin.", 0, "INPATIENT_PLAN", "d3"),
           _st("Will follow while inpatient.", 0, "INPATIENT_PLAN", None),   # retyped by the audit, not planted
           _st("Outpatient sleep study.", 0, "OTHER")]
    m = va.label_metrics(sts)
    assert m["post_discharge_cue_on_critical"] == {"rate": 0.5, "k": 1, "n": 2}
    assert m["inpatient_cue_on_inpatient_plan"] == {"rate": 0.5, "k": 2, "n": 4}
    assert m["planted_inpatient_plan_per_critical"]["value"] == 1.5 and m["inpatient_plan_per_critical_all"]["value"] == 2.0
    assert va.length_stats([300, 500, 700])["median"] == 500.0
    v = lambda c1, c2, c3, c4, c5, c6: {"labels": {"post_discharge_cue_on_critical": {"rate": c1},  # noqa: E731
                                                  "inpatient_cue_on_inpatient_plan": {"rate": c2},
                                                  "planted_inpatient_plan_per_critical": {"value": c3}},
                                       "length": {"median": c4}, "c2st_plan_statements": {"auc": c5},
                                       "audit": {"critical": {"rate": c6}}}
    v1 = v(0.25, 0.33, 0.30, 359, 0.960, 0.074)
    ok = va.decide(v1, v(0.15, 0.20, 1.2, 450, 0.940, 0.077))      # every threshold exactly met
    assert all(c["pass"] for c in ok) and ok[4]["v1_minus_v2"] == pytest.approx(0.02)
    bad = {c["id"]: c["pass"] for c in va.decide(v1, v(0.151, 0.10, 1.19, 449, 0.9401, 0.078))}
    assert bad == {"C1": False, "C2": True, "C3": False, "C4": False, "C5": False, "C6": False}
    assert all(c["pass"] is None for c in va.decide(v1, None))


def test_audit_verdicts_follow_the_finalize_rule(tmp_path):
    d = tmp_path / "vX"
    (d / "audit").mkdir(parents=True)
    scen = [{"scenario_id": n, "split": sp, "items": [{"item_id": "c1", "explicit_post_discharge_cue": False}]}
            for n, sp in (("n1", "train"), ("n2", "dev"), ("n3", "train"), ("n4", "test_id"), ("n5", "dev"))]
    sts = lambda: [_st("A.", 1, item_id="c1", idx=0), _st("B.", 0, "INPATIENT_PLAN", "d1", idx=1), _st("C.", idx=2)]  # noqa: E731
    final = [{"note_id": "n1", "status": "pass", "generator": "g", "final_status": "keep", "statements": sts(), "items": []},
             {"note_id": "n2", "status": "pass", "generator": "g", "final_status": "keep", "items": [],
              "statements": [_st("A.", 1, item_id="c1", idx=0), _st("C.", idx=1)], "repaired_deleted_sentences": ["B."]},
             {"note_id": "n3", "status": "pass", "generator": "g", "final_status": "exclude", "items": [], "statements": sts(),
              "exclude_reasons": ["kb_correction:P4"]},
             {"note_id": "n4", "status": "pass", "generator": "g", "final_status": "keep", "items": [], "statements": sts()}]
    validated = [{"note_id": "n2", "status": "pass", "statements": [_st("A.", 1, item_id="c1", idx=0), _st("B.", idx=1), _st("C.", idx=2)]}]
    audit = [{"note_id": "n1", "auditor": "a", "parsed": {"A": {"0": "INPATIENT_PLAN", "1": "CRITICAL"}, "B": [], "C": []}},
             {"note_id": "n2", "auditor": "a", "parsed": {"A": {"0": "ok"}, "B": [1], "C": []}},
             {"note_id": "n3", "auditor": "a", "parsed": {"A": {"0": "HISTORY"}, "B": [], "C": []}},   # KB-excluded: ignored
             {"note_id": "n4", "auditor": "a", "parsed": {"A": {"0": "OTHER"}, "B": [], "C": []}}]
    for name, rows in (("scenarios.jsonl", scen), ("notes_final.jsonl", final), ("notes_validated.jsonl", validated),
                       ("audit/x.jsonl", audit)):
        (d / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    rows = va.audit_verdicts(d)
    m = va.audit_metrics(rows, {"train", "dev"})
    assert m["critical"] == {"rate": 0.5, "k": 1, "n": 2}                     # n1 disagrees, n2 ok, n3 ignored, n4 test
    assert m["noncritical"] == {"rate": 1.0, "k": 1, "n": 1}                  # n1's look-alike judged CRITICAL
    assert va.audit_metrics(rows, None)["critical"]["n"] == 3
    st = va.completeness(d, {"train", "dev"})                                 # n1, n3, n5 have no validation record
    assert st["planned"] == 4 and st["generated"] == 1 and not st["complete"] and not st["stale_final"]
    with open(d / "notes_validated.jsonl", "a") as fh:                         # a passing note finalize has not seen yet
        fh.write(json.dumps({"note_id": "n5", "status": "pass", "statements": []}) + "\n")
    assert va.completeness(d, {"train", "dev"})["stale_final"]


def test_c2st_balanced_separates_only_different_text():
    rng = np.random.default_rng(0)
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    real = [(f"r{k // 3}", " ".join(rng.choice(words, 6))) for k in range(150)]
    same = [(f"s{k // 3}", " ".join(rng.choice(words, 6))) for k in range(300)]
    other = [(f"o{k // 3}", " ".join(rng.choice(words, 6)) + " mg daily") for k in range(300)]
    a_same, a_other = va.c2st_balanced(real, same, repeats=2), va.c2st_balanced(real, other, repeats=2)
    assert a_same["n_per_class"] == 150 and abs(a_same["auc"] - 0.5) < 0.12 and a_other["auc"] > 0.95
    assert va.c2st_balanced(real, same, repeats=2) == a_same                   # seeded


def test_public_v2_strips_exemplar_text():
    import pytest
    from consulttrace.gen.public_v2 import ngrams, strip_prompt, strip_scenario
    ex = [{"exemplar_id": "mts-1:x1", "source_id": "mts-1", "section": "plan", "n_words": 6, "sha1": "abc",
           "text": "Alpha beta gamma delta epsilon zeta eta."},
          {"exemplar_id": "mts-2:x1", "source_id": "mts-2", "section": "plan", "n_words": 5, "sha1": "def",
           "text": "One two three four five six seven."}]
    user = ("CASE\n[Example 1]\nAlpha beta gamma delta epsilon zeta eta.\n[End of example 1]\n\n"
            "[Example 2]\nOne two three four five six seven.\n[End of example 2]\nWrite the note.")
    out, n = strip_prompt(user, ex)
    assert n == 2 and "Alpha" not in out and "One two" not in out
    assert "[Example 1: mts-1:x1, sha1 abc; MTSamples excerpt withheld]" in out and out.endswith("Write the note.")
    pub = strip_scenario({"scenario_id": "s", "style_exemplars": ex})
    assert all("text" not in e and e["text_withheld"] for e in pub["style_exemplars"]) and "text" in ex[0]
    with pytest.raises(ValueError):  # a prompt whose block differs from the plan's exemplar is refused
        strip_prompt(user.replace("Alpha", "Omega"), ex)
    assert ngrams("a b c d e f g") == {("a", "b", "c", "d", "e", "f"), ("b", "c", "d", "e", "f", "g")}


def test_note_v5_changes_only_the_voice_of_note_v4(tmp_path):
    """Amendment 6 (revision 1): note_v5 = note_v4 + dictated voice; same CASE, exemplars and items, telegraphic phrasings
    reworded; every timing and hard rule kept."""
    import difflib
    pool = [{"exemplar_id": f"mts-{k}:x1", "source_id": f"mts-{k}", "section": "PLAN", "n_words": 30, "sha1": str(k),
             "text": f"PLAN:\nExample plan line number {k}."} for k in range(5)]
    cfg = _v2_toy_cfg(tmp_path, style_exemplars={"p_n": [0.0, 1.0]})
    s = scenario.sample_scenario(KB, _arch(), 1, np.random.default_rng(1), cfg, exemplar_pool=pool)
    s4, u4 = prompts.render({**s, "prompt_version": "note_v4"})
    s5, u5 = prompts.render({**s, "prompt_version": "note_v5"})
    assert s5 == prompts.SYSTEM_V5 and "VOICE OF THE IMPRESSION AND PLAN" in s5 and "terse dictated phrasing" not in s5
    for kept in ("TIMING WORDS", "ITEM KINDS", "HARD RULES", "1. The ONLY recommendations", "copied EXACTLY"):
        assert kept in s5
    removed = [l for l in difflib.ndiff(s4.splitlines(), s5.splitlines()) if l.startswith("- ")]
    assert len(removed) == 3   # the two item-writing bullets and the style-examples bullet
    changed = [(a, b) for a, b in zip(u4.splitlines(), u5.splitlines()) if a != b]
    assert len(u4.splitlines()) == len(u5.splitlines())
    for a, b in changed:  # only item lines, and only their phrasing field
        pa, pb = a.split(" | "), b.split(" | ")
        assert pa[0] == pb[0] and pa[-1] == pb[-1] and ("telegraphic" in pa[3] or "telegraphic" in pa[2])


def test_record_pilot_rejection(tmp_path):
    real = ROOT / "data/synthetic/v2_pilot1/acceptance_pilot.json"     # pilot 1 (failed C5), committed
    acc = json.loads(real.read_text())
    p1, p2 = tmp_path / "p1.json", tmp_path / "p2.json"
    p1.write_text(json.dumps(acc)); p2.write_text(json.dumps(acc))
    out = tmp_path / "v2"; out.mkdir()
    (out / "acceptance.json").write_text('{"overall": "PENDING (no v2 notes yet)"}'); (out / "acceptance.md").write_text("v1")
    import consulttrace.gen.v2_acceptance as va
    rec = va.record_pilot_rejection([p1, p2], out, "amendment 3 pilot rule")
    assert rec["overall"] == "FAIL" and rec["decision"]["failed"] == ["C5"] and rec["decision"]["met"] == 5
    assert len(rec["pilot_history"]) == 2 and (out / "acceptance_v1_baseline.json").exists()
    assert "REJECTED" in (out / "acceptance.md").read_text()
    passing = {**acc, "criteria": [{**c, "pass": True} for c in acc["criteria"]]}
    p2.write_text(json.dumps(passing))
    with pytest.raises(SystemExit):   # a passing pilot is never recorded as a rejection
        va.record_pilot_rejection([p1, p2], out, "rule")
