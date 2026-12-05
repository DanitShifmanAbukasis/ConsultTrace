"""Fast unit tests for the core, deterministic parts of the pipeline (no LLM, no GPU).

Run:  cd ConsultTrace && PYTHONPATH=src .venv/bin/python -m pytest -q tests
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from consulttrace import kb as kbmod
from consulttrace.eval import metrics
from consulttrace.gen import parse_validate as pv
from consulttrace.gen.scenario import sample_scenario
from consulttrace.segment import align_span, restore_mtsamples_structure, segment_note

NOTE = """CARDIOLOGY CONSULTATION

HISTORY OF PRESENT ILLNESS:
The patient is a 77-year-old woman admitted with pneumonia. She received IV metoprolol 5 mg overnight.

RECOMMENDATIONS:
1. Start apixaban 5 mg p.o. b.i.d. for stroke prevention.
2. Repeat transthoracic echocardiogram in 3 months.
3. Continue telemetry while inpatient.
"""


def test_segment_headers_list_items_and_abbreviations():
    sts = segment_note(NOTE)
    texts = [s.text for s in sts if not s.is_header]
    assert "Start apixaban 5 mg p.o. b.i.d. for stroke prevention." in texts  # abbreviations do not split
    assert "Repeat transthoracic echocardiogram in 3 months." in texts
    rec = [s for s in sts if s.text.startswith("Start apixaban")][0]
    assert rec.section == "RECOMMENDATIONS" and rec.is_list_item
    # every statement is an exact span of the note
    assert all(NOTE[s.start:s.end] == s.text for s in sts)


def test_restore_mtsamples_structure_and_inline_lists():
    raw = "REASON FOR CONSULTATION:,  Chest pain.,RECOMMENDATIONS:,  1.  Start aspirin 81 mg daily.  2.  Follow up in clinic in 2 weeks."
    txt = restore_mtsamples_structure(raw)
    sts = [s for s in segment_note(txt) if not s.is_header]
    assert [s.section for s in sts][-2:] == ["RECOMMENDATIONS", "RECOMMENDATIONS"]
    assert sts[-1].text.startswith("Follow up in clinic")


def test_align_span_single_statement():
    sts = segment_note(NOTE)
    i = NOTE.index("Repeat transthoracic")
    al = align_span(NOTE, sts, i, i + len("Repeat transthoracic echocardiogram in 3 months."))
    assert al["n_statements"] == 1 and al["item_coverage"] == pytest.approx(1.0)


def _scen():
    return {"scenario_id": "syn-test-00000", "specialty": "cardiology", "archetype_id": "cardiology.x",
            "style": {"length_words": [20, 400]},
            "items": [{"item_id": "c1", "label": "CRITICAL", "type": "MED_START", "entity": "apixaban",
                       "content": "apixaban 5 mg twice daily"},
                      {"item_id": "d1", "label": "INPATIENT_PLAN", "type": "INPATIENT_PLAN", "entity": "telemetry",
                       "content": "telemetry for the stay"}]}


def test_parse_validate_exact_and_labels():
    out = ("<items>\nc1 | Start apixaban 5 mg p.o. b.i.d. for stroke prevention.\n"
           "d1 | Continue telemetry while inpatient.\n</items>\n<note>\n" + NOTE + "\n</note>")
    rec = pv.validate_one(_scen(), {"output": out, "generator": "g", "model_repo": "m", "prompt_version": "note_v3"})
    assert set(rec["fail_reasons"]) <= {"length_ok"}, rec["fail_reasons"]  # fixture note is shorter than 100 words
    lab = {s["text"]: s for s in rec["statements"]}
    assert lab["Start apixaban 5 mg p.o. b.i.d. for stroke prevention."]["binary"] == 1
    assert lab["Continue telemetry while inpatient."]["type"] == "INPATIENT_PLAN"
    # unplanted statements are not critical
    assert lab["Repeat transthoracic echocardiogram in 3 months."]["binary"] == 0


def test_parse_validate_missing_item_fails():
    out = "<items>\nc1 | Start dabigatran 150 mg twice daily.\nd1 | Continue telemetry while inpatient.\n</items>\n<note>\n" + NOTE + "</note>"
    rec = pv.validate_one(_scen(), {"output": out, "generator": "g", "model_repo": "m", "prompt_version": "note_v3"})
    assert rec["status"] == "fail" and "found" in rec["fail_reasons"]


def test_fact_check_numbers():
    assert pv.fact_check("apixaban 5 mg twice daily for 3 months", "Start apixaban 5 mg BID for 3 months.") == []
    assert pv.fact_check("apixaban 5 mg", "Start apixaban 2.5 mg.") == ["5"]


def test_metrics_recall_precision_and_fp_by_type():
    rows = [{"note_id": "a", "gold": 1, "pred": 1, "type": "CRITICAL"},
            {"note_id": "a", "gold": 1, "pred": 0, "type": "CRITICAL"},
            {"note_id": "a", "gold": 0, "pred": 1, "type": "INPATIENT_PLAN"},
            {"note_id": "b", "gold": 0, "pred": 0, "type": "HISTORY"}]
    m = metrics.compute(rows, n_boot=0)
    assert m["recall"] == 0.5 and m["precision"] == 0.5
    assert m["fp_by_type"]["INPATIENT_PLAN"]["rate"] == 1.0
    assert m["note_complete_capture"] == 0.0


def test_kb_files_validate_and_sampler_is_deterministic():
    kbs = kbmod.load_all()
    assert set(kbmod.CORE_SPECIALTIES) <= set(kbs)
    for spec, kb in kbs.items():
        errs, _ = kbmod.validate(kb, spec)
        assert not errs, errs[:3]
    kb = kbs["cardiology"]
    arch = kb["archetypes"][0]
    cfg = {"p_matched": 0.55}
    a = sample_scenario(kb, arch, 0, np.random.default_rng(1), cfg)
    b = sample_scenario(kb, arch, 0, np.random.default_rng(1), cfg)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    labels = [it["label"] for it in a["items"]]
    assert 2 <= labels.count("CRITICAL") <= 4 and 3 <= len(labels) - labels.count("CRITICAL") <= 6
    # any 'requires' dependency is satisfied
    ents = {it["entity"].lower() for it in a["items"] if it["label"] == "CRITICAL"}
    for it in a["items"]:
        src = [x for x in arch["critical"] + arch["distractors"] if x["content"] == it["content"]][0]
        if src.get("requires"):
            assert src["requires"].lower() in ents


def test_kb_corrections_relabel_idempotent_and_exclusions():
    from consulttrace.gen import kb_corrections as kc
    corr = {("a.x", "doxy started on admission"): {"archetype_id": "a.x", "content": "doxy started on admission",
                                                   "action": "relabel", "new_label": "CRITICAL", "new_type": "MED_START", "rule": "A1"},
            ("a.x", "repeat cultures if fever"): {"archetype_id": "a.x", "content": "repeat cultures if fever",
                                                  "action": "relabel_if_no_explicit_cue", "new_label": "CRITICAL",
                                                  "new_type": "FOLLOW_UP_TEST", "rule": "P3"},
            ("a.x", "ibuprofen for knee pain"): {"archetype_id": "a.x", "content": "ibuprofen for knee pain",
                                                 "action": "exclude_note_if_continue_phrasing", "rule": "P4"}}

    def note(cue: bool, phrasing: str) -> dict:
        return {"items": [{"item_id": "d1", "label": "DONE_INPATIENT", "type": "DONE_INPATIENT", "content": "doxy started on admission"},
                          {"item_id": "d2", "label": "INPATIENT_PLAN", "type": "INPATIENT_PLAN", "content": "repeat cultures if fever",
                           "explicit_inpatient_cue": cue},
                          {"item_id": "d3", "label": "HISTORY", "type": "HISTORY", "content": "ibuprofen for knee pain", "phrasing": phrasing}],
                "statements": [{"idx": 0, "binary": 0, "type": "DONE_INPATIENT", "item_id": "d1", "label_source": "planted"},
                               {"idx": 1, "binary": 0, "type": "INPATIENT_PLAN", "item_id": "d2", "label_source": "planted"},
                               {"idx": 2, "binary": 0, "type": "OTHER", "item_id": None, "label_source": "default"}]}

    n = note(cue=False, phrasing="background fact")
    assert kc.apply(n, "a.x", corr) == (None, 2)
    assert [s["binary"] for s in n["statements"]] == [1, 1, 0] and n["items"][0]["type"] == "MED_START"
    assert kc.apply(n, "a.x", corr) == (None, 2)                       # idempotent
    assert n["statements"][0]["type_v1"] == "DONE_INPATIENT"
    n = note(cue=True, phrasing="background fact")                     # explicit in-hospital cue -> label kept
    assert kc.apply(n, "a.x", corr) == (None, 1) and n["statements"][1]["binary"] == 0
    excl, _ = kc.apply(note(cue=False, phrasing="'continue home <drug> unchanged' line (only if it is a home medication)"), "a.x", corr)
    assert excl == "kb_correction:P4"
    assert kc.apply(note(cue=False, phrasing="x"), "other.arch", corr) == (None, 0)


def test_paired_bootstrap_difference():
    from consulttrace.eval.compare import paired
    gold = {f"n{k}#{i}": {"note_id": f"n{k}", "binary": int(i < 2)} for k in range(30) for i in range(6)}
    perfect = {s: g["binary"] for s, g in gold.items()}
    misses_one = {s: (g["binary"] if not s.endswith("#1") else 0) for s, g in gold.items()}
    same = paired(gold, perfect, perfect, n_boot=200)
    assert same["delta_recall"]["value"] == 0 and same["delta_recall"]["ci95"] == [0.0, 0.0]
    better = paired(gold, perfect, misses_one, n_boot=200)
    assert better["delta_recall"]["value"] == pytest.approx(0.5) and better["delta_recall"]["ci95"][0] > 0
    assert better["delta_recall"]["p_a_not_better"] == 0.0 and better["n_notes"] == 30


def _real_fixture():
    texts = {"n1#0": ("real_dev", "Start apixaban 5 mg twice daily."), "n1#1": ("real_dev", "Continue telemetry."),
             "n1#2": ("real_dev", "History of atrial fibrillation."), "n2#0": ("real_test", "Follow up in clinic in 2 weeks."),
             "n2#1": ("real_test", "CT negative for pulmonary embolism."), "n2#2": ("real_test", "Received IV metoprolol.")}
    stmts = {sid: {"note_id": sid.split("#")[0], "split": sp, "section": "PLAN", "text": t} for sid, (sp, t) in texts.items()}
    silver = {"n1#0": ("CRITICAL", "MED_START"), "n1#1": ("INPATIENT_PLAN", None), "n1#2": ("HISTORY", None),
              "n2#0": ("CRITICAL", "FOLLOW_UP_VISIT"), "n2#1": ("RULED_OUT", None), "n2#2": ("DONE_INPATIENT", None)}
    return stmts, silver


def _export(name, mode, labels, at="2026-12-01T10:00:00Z"):
    rows = {sid: {"label": lab, "subtype": sub, "uncertain": False, "verified": ver, "changed_from_silver": False}
            for sid, (lab, sub, ver) in labels.items()}
    return {"annotator": name, "mode": mode, "exported_at": at, "tool": {"segmenter": "seg_v3"}, "labels": rows}


def test_human_agreement_vs_silver_pairwise_and_splits():
    from consulttrace.real import human_agreement as ha
    stmts, silver = _real_fixture()
    ann = _export("Ann", "blind", {"n1#0": ("CRITICAL", "MED_START", True), "n1#1": ("CRITICAL", "MONITORING", True),
                                   "n1#2": ("HISTORY", None, True), "n2#0": ("CRITICAL", "FOLLOW_UP_VISIT", True),
                                   "n2#1": ("RULED_OUT", None, True), "n2#2": ("DONE_INPATIENT", None, True),
                                   "n9#9": ("OTHER", None, True)})            # unknown statement id
    bob = _export("Bob", "blind", {"n1#0": ("CRITICAL", "MED_CHANGE", True), "n1#1": ("INPATIENT_PLAN", None, True),
                                   "n2#0": ("OTHER", None, True), "n2#1": ("RULED_OUT", None, True),
                                   "n1#2": ("CRITICAL", None, False)})        # unverified -> ignored
    res = ha.run([ann, bob], stmts, silver)
    a = res["vs_silver"]["Ann (blind)"]
    assert a["all"]["n"] == 6 and a["all"]["kappa_binary"] == pytest.approx(2 / 3)
    assert a["all"]["critical_positive_agreement"] == pytest.approx(0.8)
    assert a["all"]["confusion"]["matrix"][4][0] == 1                       # silver INPATIENT_PLAN -> human CRITICAL
    assert [(d["statement_id"], d["binary"], d["text"]) for d in a["all"]["disagreements"]] == \
        [("n1#1", True, "Continue telemetry.")]
    assert a["real_dev"]["n"] == 3 and a["real_test"]["n"] == 3 and a["real_test"]["kappa_6way"] == 1.0
    assert any("not in the current segmentation" in w for w in res["raters"][0]["warnings"])
    assert res["vs_silver"]["Bob (blind)"]["all"]["n"] == 4
    p = res["pairwise"][0]["subsets"]["all"]                                 # Ann vs Bob on the 4 shared statements
    assert p["n"] == 4 and p["kappa_binary"] == pytest.approx(0.2) and p["critical_positive_agreement"] == 0.5
    assert p["subtype_agreement_both_critical"] == {"n": 1, "same": 0, "rate": 0.0}
    assert "## Human vs human" in ha.to_markdown(res)


def test_human_agreement_merges_exports_and_rejects_synthetic_read():
    from consulttrace.real import human_agreement as ha
    stmts, silver = _real_fixture()
    early = _export("Ann", "review", {"n1#1": ("CRITICAL", "MONITORING", True), "n2#2": ("OTHER", None, True)}, "2026-12-01T09:00:00Z")
    late = _export("ann ", "review", {"n1#1": ("INPATIENT_PLAN", None, True)}, "2026-12-02T09:00:00Z")
    res = ha.run([late, early], stmts, silver)                               # file order does not matter
    assert len(res["raters"]) == 1 and res["raters"][0]["n_verified"] == 2
    m = res["vs_silver"][res["raters"][0]["rater"]]["all"]
    assert m["n_disagreements"] == 1 and m["disagreements"][0]["statement_id"] == "n2#2"  # the later label won
    assert ha.kappa(["OTHER"] * 3, ["OTHER"] * 3, ha.LABELS) is None        # undefined, not 1.0 or 0.0
    with pytest.raises(ValueError):
        ha.run([{"annotator": "x", "mode": "synthetic_read", "labels": {}}], stmts, silver)


def test_synthetic_human_read_error_rates_and_agent_verdicts():
    from consulttrace.eval import synthetic_human_read as shr
    lab = {"s1#0": "CRITICAL", "s1#1": "OTHER", "s1#2": "OTHER", "s1#3": "HISTORY", "s2#0": "OTHER", "s2#1": "RULED_OUT"}
    stmts = {sid: {"note_id": sid.split("#")[0], "idx": int(sid[-1]), "text": f"statement {sid}", "section": "",
                   "label": l, "subtype": None, "src": "planted" if l == "CRITICAL" else "default", "item_id": None}
             for sid, l in lab.items()}
    notes = {"s1": {"generator": "gemma", "split": "dev", "n": 4}, "s2": {"generator": "gpt-oss", "split": "test_id", "n": 2}}
    human = dict(lab, **{"s1#2": "CRITICAL"})                               # one missed CRITICAL in the dataset
    exp = {"annotator": "Ann", "mode": "synthetic_read", "exported_at": "2026-12-01T10:00:00Z", "share": 1,
           "labels": {sid: {"label": human[sid], "verified": sid != "s2#1", "changed_from_dataset": human[sid] != l,
                            "dataset_label": l} for sid, l in lab.items()},
           "notes": {"s1": {"realism": 2, "comment": "too tidy"}, "s2": {"realism": None, "comment": ""}}}
    agent = shr.parse_agent_rows([{"statement_id": "s1#2", "verdict": "dataset_error", "adjudicated_label": "critical/med_start"},
                                  {"statement_id": "s1#1", "who_is_right": "dataset label wrong", "correct_label": "History"},
                                  {"statement_id": "s2#0", "verdict": "genuinely ambiguous"},
                                  {"statement_id": "zz#1", "verdict": "dataset_error"}], stmts)
    assert agent["unparsed"] == ["zz#1"] and agent["rows"]["s1#1"]["label"] == "HISTORY"
    res = shr.run([exp], stmts, notes, agent=agent)
    st, nb = res["pooled"]["statements"], res["pooled"]["notes"]
    assert st["n"] == 5 and st["errors_6way"]["k"] == 1 and st["errors_binary"]["rate"] == pytest.approx(0.2)
    assert st["errors_6way"]["ci95"] == pytest.approx([0.0362, 0.6245], abs=1e-3)   # Wilson 95% for 1/5
    assert (nb["n_finished"], nb["n_partial"], nb["with_error_6way"]["k"]) == (1, 1, 1)
    assert res["pooled"]["by_generator"]["gpt-oss"]["statements"]["errors_6way"]["k"] == 0
    assert res["pooled"]["direction"]["dataset_not_human_critical"] == 1
    assert res["pooled"]["critical"]["dataset_recall"]["rate"] == 0.5
    assert res["realism"]["pooled"]["mean"] == 2 and res["comments"][0]["comment"] == "too tidy"
    ef = res["agent"]["error_flags"]
    assert (ef["both"], ef["human_only"], ef["agent_only"], res["agent"]["n_ambiguous_skipped"]) == (1, 0, 1, 1)


def test_evaluate_coverage_and_common_subset(tmp_path, monkeypatch):
    from consulttrace.eval import evaluate as ev
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    monkeypatch.setattr(ev, "COVERAGE_PROBLEMS", [])
    gold = {f"n{k}#{i}": {"note_id": f"n{k}", "split": "test_id", "binary": int(i == 0), "type": "CRITICAL" if i == 0 else "OTHER",
                          "specialty": "cardiology", "generator": "g", "planted": False} for k in range(4) for i in range(3)}

    def write(model, ids, max_notes=None):
        d = tmp_path / "results" / "predictions" / model
        d.mkdir(parents=True)
        (d / "test_id.jsonl").write_text("".join(json.dumps({"statement_id": s, "note_id": gold[s]["note_id"], "pred": gold[s]["binary"]}) + "\n"
                                                 for s in ids))
        if max_notes is not None:
            (d / "config.json").write_text(json.dumps({"max_notes_per_split": max_notes}))
    write("full", list(gold))
    write("sampled_ok", [s for s in gold if s.startswith(("n0#", "n1#"))], max_notes=2)
    write("broken", [s for s in gold if s.startswith("n0#")] + ["n1#0"], max_notes=2)  # note n1 only partly predicted
    write("skipped", [s for s in gold if s.startswith(("n0#", "n1#"))])  # full-split system that silently lost two notes
    subsets = {"test_id": {"n0", "n1"}}
    full = ev.evaluate_model("full", gold, n_boot=0, subsets=subsets)["splits"]
    assert full["test_id"]["coverage"]["sampled"] is False and full["test_id@llm60"]["n_notes"] == 2
    ok = ev.evaluate_model("sampled_ok", gold, n_boot=0, subsets=subsets)["splits"]["test_id"]["coverage"]
    assert ok["sampled"] and ok["n_missing_in_predicted_notes"] == 0 and not ev.COVERAGE_PROBLEMS
    ev.evaluate_model("broken", gold, n_boot=0, subsets=subsets)
    assert ev.COVERAGE_PROBLEMS and "2 statements of predicted notes missing" in ev.COVERAGE_PROBLEMS[0]
    ev.evaluate_model("skipped", gold, n_boot=0, subsets=subsets)
    assert "2 whole notes missing" in ev.COVERAGE_PROBLEMS[-1]


def test_collect_errors_refuses_test_splits(monkeypatch):
    import sys
    from consulttrace.eval import collect_errors
    monkeypatch.setattr(sys, "argv", ["collect_errors", "--models", "x", "--split", "real_test"])
    with pytest.raises(SystemExit, match="dev data only"):
        collect_errors.main()


def test_qa_summary_wilson_and_kappa_reference_values():
    from consulttrace.eval.qa_synthetic_summary import kappa, wilson
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = wilson(5, 10)
    assert (lo, hi) == (pytest.approx(0.2366, abs=1e-3), pytest.approx(0.7634, abs=1e-3))
    # 2x2 table a=20, b=5, c=10, d=15 -> po = 0.7, pe = 0.5, kappa = 0.4
    a = [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert kappa(a, b) == pytest.approx(0.4)


def test_seed_hold_counts_intervals_in_the_registered_direction(monkeypatch):
    from consulttrace.report import deck_results as R
    b13, b14, b15 = R.SEED_KEYS
    sd = [(b13, -0.15, [-0.24, -0.06]), (b14, -0.12, [-0.22, -0.03]), (b15, -0.07, [-0.17, 0.03])]
    monkeypatch.setattr(R, "_seed_deltas", lambda c, keys=None, against=None: sd)
    h = R._seed_hold(None, "bert")
    assert (h["k"], h["n"], h["same_sign"]) == (2, 3, 3)
    assert R._seed_hold_text(None, "bert") == "clear in 2 of 3 seeds"
    assert R._seed_hold_text(None, "bert", short=True) == "2/3 seeds"
    l13, l14, l15 = R.LORA_SEED_KEYS
    sd[:] = [(l13, 0.13, [0.05, 0.22]), (l14, 0.09, [0.01, 0.18]), (l15, -0.02, [-0.10, 0.06])]
    assert R._seed_hold(None, "lora")["k"] == 2 and R._seed_hold(None, "lora")["same_sign"] == 2
    sd[:] = [(l13, 0.13, [0.05, 0.22]), (l14, 0.10, [0.02, 0.20])]
    assert R._seed_hold_text(None, "lora") == ""  # every seed holds: no qualifier
    sd[:] = [(l14, -0.05, [-0.10, -0.01]), (l15, 0.10, [0.02, 0.20])]
    assert R._seed_hold(None, "lora") is None  # no registered seed-13 comparison: no reference direction
    sd[:] = [(l13, 0.13, [0.05, 0.22])]
    assert R._seed_hold(None, "lora") is None  # one seed: nothing to report


def test_deck_names_every_slide_and_hides_only_backups(tmp_path):
    """export_visuals finds slides by the builder key stored as the slide name; backup slides are hidden in the show."""
    from pptx import Presentation
    from consulttrace.report.deck_lib import Deck
    d = Deck("footer")
    d.key = "s_main"
    d.content_slide("Main")
    d.content_slide("Main, second slide")
    d.backup, d.key = True, "s_extra"
    d.content_slide("Backup — extra")
    d.save(tmp_path / "deck.pptx")
    slides = list(Presentation(str(tmp_path / "deck.pptx")).slides)
    assert [s.name for s in slides] == ["s_main#1", "s_main#2", "s_extra#1"]
    assert [s._element.get("show") for s in slides] == [None, None, "0"]


def test_published_talk_deck_has_no_speaker_notes(tmp_path):
    """build_short_deck_v3 removes every notes slide before saving the published deck (the presenter copy keeps them)."""
    import zipfile
    from pptx import Presentation
    from consulttrace.report.build_short_deck_v3 import strip_notes
    from consulttrace.report.deck_lib import Deck
    d = Deck("footer")
    d.key = "s_main"
    for title in ("One", "Two"):
        d.notes(d.content_slide(title), "SAY: a talk script")
    assert strip_notes(d.prs) == 2
    d.save(tmp_path / "deck.pptx")
    assert not any(s.has_notes_slide for s in Presentation(str(tmp_path / "deck.pptx")).slides)
    assert not [n for n in zipfile.ZipFile(tmp_path / "deck.pptx").namelist() if n.startswith("ppt/notesSlides/")]


def test_mde_uses_each_pairs_interval_and_decision_level(monkeypatch):
    from consulttrace.report import deck_results as R
    cmp_ = {"p": {"delta_f2": {"ci95": [-0.10, 0.10]}}}
    monkeypatch.setattr(R, "_cmp", lambda k: cmp_.get(k, {}))
    se = 0.10 / 1.959964
    assert abs(R._mde(["p"], 0.95)[0] - (1.959964 + 0.841621) * se) < 1e-4
    assert abs(R._mde(["p"], 0.975)[0] - (2.241403 + 0.841621) * se) < 1e-4
    assert R._mde(["missing"], 0.95) == []


def test_no_machine_paths_staged_for_commit():
    """Files staged for commit carry no absolute home path (fix: write <PROJECT_ROOT> or ~ instead)."""
    import shutil
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists() or not shutil.which("git"):
        pytest.skip("not a git checkout")
    pat = str(Path.home()) + "/"
    r = subprocess.run(["git", "grep", "--cached", "-l", "-I", "-F", pat, "--", ".", ":!tests/test_eda.py", ":!tests/test_core.py"],
                       cwd=root, capture_output=True, text=True)
    assert r.returncode in (0, 1), r.stderr
    assert r.stdout.strip() == "", "machine paths staged:\n" + r.stdout
